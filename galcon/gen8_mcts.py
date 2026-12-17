"""Gen 8 search engines: ``GalconGen8MCTSAgent`` (batched PUCT) & ``GalconGen8BeamSearchAgent`` (reactive beam).

Both engines operate directly on native C++ ``FastGalconCppSim`` handles over Gen 8 multi-order
macro actions (zero Python ``GalconSim`` round-trips inside rollouts):

- ``GalconGen8MCTSAgent`` (Search v4/v5): board-size-aware batched PUCT with fused lazy interior
  expansion (reusing cached encoder states), configurable interior & opponent branching, KataGo-style
  interior FPU reduction, and exact planet+fleet state-matched subtree reuse.
- ``GalconGen8BeamSearchAgent`` (Matched-Horizon Progressive 4-Ply Reactive Beam Search):
  eliminates AFK-freeze rollout hallucinations and low-sim horizon-drift bias by screening all
  root candidates at 1-ply, rolling the top ``beam_k=4`` candidates symmetrically through dense
  2-tick reactive policy plies (``2-2-2-2`` + board-aware flight-resolution tail ``6/7/8`` ticks =
  ``14/15/16`` ticks total) against top-2 opponent counter-replies, and pruning ``4 -> 2`` finalists
  after ply 2.
"""

from __future__ import annotations

import ctypes
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from galcon.fast_sim_cpp import HAS_FAST_SIM_CPP, _LIB, FastGalconCppSim
from galcon.gen7_model import GEN7_GLOB_DIM, GEN7_TOKEN_DIM
from galcon.gen8_model import (
    GEN8_DEFAULT_GATE_THRESHOLD,
    GEN8_DEFAULT_REDIR_THRESHOLD,
    GEN8_DEFAULT_SEL_THRESHOLD,
    GEN8_MAX_FLEETS,
    GEN8_MAX_SUBORDERS,
    GEN8_OPENING_SWAP_T,
    EncodedGen7State,
    GalconGen8SearchAgent,
    GalconGen8Transformer,
    augment_gen8_batch,
    compute_dynamic_legal_targets,
    compute_gen8_sel_extra_batch,
    decode_gen8_suborders_to_orders,
    orders_to_gen8_suborders,
)
from galcon.sim import GalconSim, Order

# Fleet crossing time (map diagonal / fleet speed, in ticks) of the 16p eval board, and the
# extra crossing ticks that add one tick of step size. Gives 4 / 5 / 6 ticks on 16p / 20p / 26p.
_STEP_REF_CROSS_TICKS = 57.7
_STEP_TICKS_PER_EXTRA = 8.3


def board_step_ticks(width: float, height: float, fleet_speed: float, tick_dt: float) -> int:
    """Macro step size in ticks, scaled with the board's fleet crossing time."""
    cross = math.hypot(float(width), float(height)) / max(1e-6, float(fleet_speed) * float(tick_dt))
    return int(min(8, max(3, round(4.0 + (cross - _STEP_REF_CROSS_TICKS) / _STEP_TICKS_PER_EXTRA))))


def _sim_state_key(sim: GalconSim, player: int) -> Tuple[Any, ...]:
    """Exact lightweight state fingerprint (planets + fleets) for zero-hallucination subtree reuse."""
    pls = tuple(sorted((int(p.id), int(p.owner), int(round(p.ships * 10.0))) for p in sim.planets.values()))
    fls = tuple(sorted(
        (int(f.owner), int(f.target), int(round(f.ships * 10.0)), int(round(f.x)), int(round(f.y)))
        for f in sim.fleets.values()
    ))
    return (int(sim.tick), int(player), pls, fls)


def _cpp_state_key(h: FastGalconCppSim, player: int) -> Tuple[Any, ...]:
    """Matching C++ state fingerprint (must equal ``_sim_state_key(h.to_sim(), player)``)."""
    v = h.get_state_view()
    np_ = int(v.n_planets)
    nf = int(v.n_fleets)
    p_id = ctypes.cast(v.p_id, ctypes.POINTER(ctypes.c_int32))
    p_own = ctypes.cast(v.p_owner, ctypes.POINTER(ctypes.c_int32))
    p_sh = ctypes.cast(v.p_ships, ctypes.POINTER(ctypes.c_double))
    pid_by_idx = [int(p_id[i]) for i in range(np_)]
    pls = tuple(sorted((pid_by_idx[i], int(p_own[i]), int(round(p_sh[i] * 10.0))) for i in range(np_)))
    if nf > 0:
        fl_own = ctypes.cast(v.fl_owner, ctypes.POINTER(ctypes.c_int32))
        fl_tgt = ctypes.cast(v.fl_target_idx, ctypes.POINTER(ctypes.c_int32))
        fl_sh = ctypes.cast(v.fl_ships, ctypes.POINTER(ctypes.c_double))
        fl_cx = ctypes.cast(v.fl_cx, ctypes.POINTER(ctypes.c_double))
        fl_cy = ctypes.cast(v.fl_cy, ctypes.POINTER(ctypes.c_double))
        fls = tuple(sorted(
            (
                int(fl_own[i]),
                pid_by_idx[int(fl_tgt[i])] if 0 <= int(fl_tgt[i]) < np_ else -1,
                int(round(fl_sh[i] * 10.0)),
                int(round(fl_cx[i])),
                int(round(fl_cy[i])),
            )
            for i in range(nf)
        ))
    else:
        fls = ()
    return (int(v.tick), int(player), pls, fls)


class _Action:
    """One player's macro action in slot form: ``k_max`` sub-orders over ``mp + mf`` tokens."""

    __slots__ = ("tgt", "pct", "sel", "fids", "fcnt", "mp", "_key")

    def __init__(self, km: int, mp: int, mf: int) -> None:
        self.tgt = np.full(km, -1, dtype=np.int32)
        self.pct = np.full(km, 9, dtype=np.int32)
        self.sel = np.zeros((km, mp + mf), dtype=np.uint8)
        self.fids = np.zeros(mf, dtype=np.int32)
        self.fcnt = 0
        self.mp = int(mp)
        self._key: Optional[Tuple[Any, ...]] = None

    @property
    def is_hold(self) -> bool:
        return not bool((self.tgt >= 0).any())

    def sig(self) -> Tuple[Any, ...]:
        """Canonical deduplication key over active sub-orders (matches ``orders_to_gen8_suborders``)."""
        if self._key is None:
            parts = []
            mp = self.mp
            for k in range(self.tgt.shape[0]):
                ts = int(self.tgt[k])
                if ts < 0:
                    continue
                srcs = tuple(int(s) for s in np.flatnonzero(self.sel[k]).tolist())
                if not srcs:
                    continue
                has_planet = any(s < mp for s in srcs)
                pb = int(self.pct[k]) if has_planet else 9
                parts.append((ts, pb, srcs))
            self._key = tuple(parts)
        return self._key


class _Node:
    __slots__ = (
        "h", "depth", "t", "terminal", "expanded", "value", "_my_cache",
        "my_acts", "my_P", "my_N", "my_W", "my_pend",
        "op_acts", "op_P", "op_N", "op_W", "op_pend",
        "N", "children",
    )

    def __init__(self, h: Optional[FastGalconCppSim], depth: int, t: float) -> None:
        self.h = h
        self.depth = depth
        self.t = t
        self.terminal = False
        self.expanded = False
        self.value = 0.0
        self._my_cache: Optional[Dict[str, Any]] = None
        self.my_acts: List[_Action] = []
        self.op_acts: List[_Action] = []
        self.my_P = np.zeros(0)
        self.op_P = np.zeros(0)
        self.my_N = np.zeros(0)
        self.my_W = np.zeros(0)
        self.my_pend = np.zeros(0)
        self.op_N = np.zeros(0)
        self.op_W = np.zeros(0)
        self.op_pend = np.zeros(0)
        self.N = 0
        self.children: Dict[Tuple[int, int], "_Node"] = {}

    def set_actions(self, my_acts: List[_Action], my_P: np.ndarray, op_acts: List[_Action], op_P: np.ndarray) -> None:
        self.my_acts, self.op_acts = my_acts, op_acts
        self.my_P = np.asarray(my_P, dtype=np.float64)
        self.op_P = np.asarray(op_P, dtype=np.float64)
        a, b = len(my_acts), len(op_acts)
        self.my_N, self.my_W, self.my_pend = np.zeros(a), np.zeros(a), np.zeros(a)
        self.op_N, self.op_W, self.op_pend = np.zeros(b), np.zeros(b), np.zeros(b)
        self.expanded = True

    @property
    def expandable(self) -> bool:
        return not self.terminal and self.expanded and len(self.my_acts) > 0

    def clear_encoder_caches(self) -> None:
        stack = [self]
        while stack:
            n = stack.pop()
            n._my_cache = None
            stack.extend(n.children.values())

    def rebase_depth(self, new_depth: int) -> None:
        stack = [(self, new_depth)]
        while stack:
            n, d = stack.pop()
            n.depth = d
            for ch in n.children.values():
                stack.append((ch, d + 1))

    def close(self) -> None:
        stack = [self]
        while stack:
            n = stack.pop()
            n._my_cache = None
            if n.h is not None:
                n.h.close()
                n.h = None
            stack.extend(n.children.values())
            n.children.clear()


def _dedup_actions_with_priors(
    acts: List[_Action], weights: List[float], prior_temp: float
) -> Tuple[List[_Action], np.ndarray]:
    """Deduplicate identical macro actions, summing probabilities and applying temperature."""
    by_sig: Dict[Tuple[Any, ...], int] = {}
    out_acts: List[_Action] = []
    out_w: List[float] = []
    for act, w in zip(acts, weights):
        key = act.sig()
        idx = by_sig.get(key)
        w_f = max(1e-6, float(w))
        if idx is None:
            by_sig[key] = len(out_acts)
            out_acts.append(act)
            out_w.append(w_f)
        else:
            out_w[idx] += w_f
    arr = np.asarray(out_w, dtype=np.float64)
    if prior_temp != 1.0:
        lp = np.log(np.maximum(arr, 1e-12)) / prior_temp
        arr = np.exp(lp - lp.max())
    s = float(arr.sum())
    if s > 0.0:
        arr /= s
    else:
        arr = np.full(len(out_acts), 1.0 / max(1, len(out_acts)), dtype=np.float64)
    return out_acts, arr


class GalconGen8MCTSAgent(GalconGen8SearchAgent):
    """Search v4/v5: batched branching PUCT / decoupled SM-MCTS over Gen 8 macro actions."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        *,
        sims: int = 24,
        c_puct: float = 1.25,
        leaf_batch: int = 8,
        max_depth: int = 3,
        step_ticks: Optional[int] = None,
        opp_mode: str = "argmax",
        override_margin: float = 0.03,
        early_stop_margin: float = 0.30,
        decided_value: float = 0.92,
        virtual_loss: float = 0.5,
        fpu_reduction: float = 0.0,
        prior_temp: float = 1.0,
        interior_hold: bool = False,
        interior_my_k: int = 1,
        interior_op_k: int = 1,
        min_branch_prob: float = 0.08,
        min_opp_branch_prob: float = 0.15,
        interior_hold_min_prob: float = 1.0,
        pick_mode: str = "visits",
        min_pick_visits: int = 3,
        root_pct_variants: bool = False,
        reuse_subtree: bool = False,
        max_cached_trees: int = 24,
        v3_above_planets: int = 20,
        **kwargs: Any,
    ) -> None:
        super().__init__(checkpoint_path, **kwargs)
        if opp_mode not in ("argmax", "decoupled"):
            raise ValueError(f"opp_mode must be 'argmax' or 'decoupled', got {opp_mode!r}")
        if pick_mode not in ("visits", "q_prior"):
            raise ValueError(f"pick_mode must be 'visits' or 'q_prior', got {pick_mode!r}")
        self.sims = max(1, int(sims))
        self.c_puct = float(c_puct)
        self.leaf_batch = max(1, int(leaf_batch))
        self.max_depth = max(1, int(max_depth))
        self.step_ticks = None if step_ticks is None else max(1, int(step_ticks))
        self.opp_mode = opp_mode
        self.override_margin = float(override_margin)
        self.early_stop_margin = float(early_stop_margin)
        self.decided_value = float(decided_value)
        self.virtual_loss = float(virtual_loss)
        self.fpu_reduction = float(fpu_reduction)
        self.prior_temp = max(1e-3, float(prior_temp))
        self.interior_hold = bool(interior_hold)
        self.interior_my_k = max(1, int(interior_my_k))
        self.interior_op_k = max(1, int(interior_op_k))
        self.min_branch_prob = float(min_branch_prob)
        self.min_opp_branch_prob = float(min_opp_branch_prob)
        self.interior_hold_min_prob = float(interior_hold_min_prob)
        self.pick_mode = pick_mode
        self.min_pick_visits = max(1, int(min_pick_visits))
        self.root_pct_variants = bool(root_pct_variants)
        self.reuse_subtree = bool(reuse_subtree)
        self.max_cached_trees = max(0, int(max_cached_trees))
        self.v3_above_planets = int(v3_above_planets)
        self.last_stats: Dict[str, Any] = {}
        self._meta = (ctypes.c_int32 * 7)()
        self._tree_cache: "OrderedDict[Tuple[Any, ...], _Node]" = OrderedDict()

    def _clear_cache(self) -> None:
        while self._tree_cache:
            _, nd = self._tree_cache.popitem(last=False)
            nd.close()

    def reset(self) -> None:
        self._clear_cache()
        super().reset()

    def __del__(self) -> None:
        try:
            self._clear_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------ helpers

    def _orders_to_action(self, enc: EncodedGen7State, ords: Sequence[Order], mp: int) -> _Action:
        km, mf = GEN8_MAX_SUBORDERS, GEN8_MAX_FLEETS
        a = _Action(km, mp, mf)
        fc = min(mf, len(enc.fleet_ids))
        if fc > 0:
            a.fids[:fc] = np.asarray(enc.fleet_ids[:fc], dtype=np.int32)
        a.fcnt = fc
        for k, (ts, pb, sb) in enumerate(orders_to_gen8_suborders(enc, list(ords), k_max=km)[:km]):
            a.tgt[k] = int(ts)
            a.pct[k] = int(pb)
            a.sel[k, :mp] = sb[:mp].astype(np.uint8)
            if fc > 0:
                a.sel[k, mp : mp + fc] = sb[mp : mp + fc].astype(np.uint8)
        return a

    def _hold(self, mp: int) -> _Action:
        return _Action(GEN8_MAX_SUBORDERS, mp, GEN8_MAX_FLEETS)

    def _read_meta(self, h: FastGalconCppSim) -> Tuple[int, bool, int]:
        _LIB.sim_get_meta(h._require_handle(), ctypes.addressof(self._meta))
        return int(self._meta[0]), bool(self._meta[1]), int(self._meta[2])

    def _step_children(
        self, parents: List[_Node], pairs: List[Tuple[int, int]], mp: int, player: int, step: int
    ) -> List[FastGalconCppSim]:
        """Clone each parent, apply its joint action and advance ``step`` ticks in C++."""
        n = len(parents)
        km, mf = GEN8_MAX_SUBORDERS, GEN8_MAX_FLEETS
        mt = mp + mf
        hs = [p.h.clone() for p in parents]
        ptrs = (ctypes.c_void_p * n)(*[h._require_handle() for h in hs])
        arr = {s: (np.full((n, km), -1, np.int32), np.full((n, km), 9, np.int32), np.zeros((n, km, mt), np.uint8),
                   np.zeros((n, mf), np.int32), np.zeros(n, np.int32)) for s in (1, 2)}
        for i, (node, (a, b)) in enumerate(zip(parents, pairs)):
            for seat, act in ((player, node.my_acts[a]), (3 - player, node.op_acts[b])):
                t, p, s, f, c = arr[seat]
                t[i], p[i], s[i], f[i], c[i] = act.tgt, act.pct, act.sel, act.fids, act.fcnt
        outs = [np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.float64),
                np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)]
        (t1, p1, s1, f1, c1), (t2, p2, s2, f2, c2) = arr[1], arr[2]
        _LIB.sim_batch_step_gen8(
            0, n, ctypes.addressof(ptrs), mp, mf, km,
            t1.ctypes.data, p1.ctypes.data, s1.ctypes.data, f1.ctypes.data, c1.ctypes.data,
            t2.ctypes.data, p2.ctypes.data, s2.ctypes.data, f2.ctypes.data, c2.ctypes.data,
            *[o.ctypes.data for o in outs],
        )
        if step > 1:
            for h in hs:
                h.step_n_ticks(step - 1)
        return hs

    def _extract(
        self, hs: List[FastGalconCppSim], players: List[int], mirrors: List[Tuple[bool, bool]], mp: int,
        map_diag: float, fleet_speed: float,
    ) -> Dict[str, Any]:
        n = len(hs)
        mf = GEN8_MAX_FLEETS
        mt = mp + mf
        ptrs = (ctypes.c_void_p * n)(*[h._require_handle() for h in hs])
        pl = np.asarray(players, dtype=np.int32)
        mx = np.asarray([1 if m[0] else 0 for m in mirrors], dtype=np.int32)
        my = np.asarray([1 if m[1] else 0 for m in mirrors], dtype=np.int32)
        b = {
            "tok": np.zeros((n, mt, GEN7_TOKEN_DIM), np.float32), "coords": np.zeros((n, mt, 2), np.float32),
            "ftgt": np.full((n, mt), -1, np.int32), "sel_mask": np.zeros((n, mt), np.uint8),
            "tok_mask": np.zeros((n, mt), np.uint8), "planet_mask": np.zeros((n, mp), np.uint8),
            "legal_tgt": np.zeros((n, mp), np.uint8), "glob": np.zeros((n, GEN7_GLOB_DIM), np.float32),
            "raw_ships": np.zeros((n, mt), np.float32), "raw_x": np.zeros((n, mt), np.float32),
            "raw_y": np.zeros((n, mt), np.float32), "raw_p_rad": np.zeros((n, mp), np.float32),
            "raw_p_ships": np.zeros((n, mp), np.float32), "raw_p_own_sign": np.zeros((n, mp), np.float32),
            "f_ids": np.zeros((n, mf), np.int32), "p_cnts": np.zeros(n, np.int32), "f_cnts": np.zeros(n, np.int32),
        }
        _LIB.sim_extract_gen7_batch(
            0, n, ctypes.addressof(ptrs), pl.ctypes.data, mx.ctypes.data, my.ctypes.data, mp, mf,
            *[b[k].ctypes.data for k in ("tok", "coords", "ftgt", "sel_mask", "tok_mask", "planet_mask", "legal_tgt",
                                          "glob", "raw_ships", "raw_x", "raw_y", "raw_p_rad", "raw_p_ships",
                                          "raw_p_own_sign", "f_ids", "p_cnts", "f_cnts")],
        )
        cur_t = mp + int(b["f_cnts"].max(initial=0))
        obs: Dict[str, Any] = {}
        for k in ("tok", "coords", "ftgt", "raw_ships", "raw_x", "raw_y"):
            obs[k] = np.ascontiguousarray(b[k][:, :cur_t])
        obs["sel_mask"] = b["sel_mask"][:, :cur_t].astype(np.bool_)
        obs["tok_mask"] = b["tok_mask"][:, :cur_t].astype(np.bool_)
        obs["planet_mask"] = b["planet_mask"].astype(np.bool_)
        obs["legal_tgt"] = b["legal_tgt"].astype(np.bool_)
        for k in ("glob", "raw_p_rad", "raw_p_ships", "raw_p_own_sign", "f_ids", "p_cnts", "f_cnts"):
            obs[k] = b[k]
        obs["map_diag"] = np.full(n, map_diag, np.float32)
        obs["fleet_speed"] = np.full(n, fleet_speed, np.float32)
        obs["cur_t"] = np.int32(cur_t)
        return obs

    @torch.no_grad()
    def _leaf_values(self, obs: Dict[str, Any], rows: np.ndarray) -> np.ndarray:
        from galcon.gen8_train import _obs_slice_to_tensors

        bt = _obs_slice_to_tensors(obs, rows, self.device)
        tok8, glob8, pair = augment_gen8_batch(
            bt["tok"], bt["coords"], bt["ftgt"], bt["glob"], bt["tok_mask"], bt["planet_mask"],
            bt["raw_ships"], bt["raw_x"], bt["raw_y"], bt["raw_p_rad"], bt["raw_p_ships"],
            bt["raw_p_own_sign"], bt["map_diag"], bt["fleet_speed"],
        )
        h_cls, h_ent = self.main_model.encode(tok8, pair, glob8, bt["tok_mask"])
        return self.main_model.decode_value_only(
            h_cls, h_ent, bt["tok_mask"], wdl_temp=self.wdl_temp
        ).float().cpu().numpy()

    def _decode_batched_branches(
        self,
        net: GalconGen8Transformer,
        obs: Dict[str, Any],
        bt: Dict[str, torch.Tensor],
        tok8: torch.Tensor,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        h_own: torch.Tensor,
        h_cls0: torch.Tensor,
        branch_rows: List[int],
        forced_tgts: List[int],
        branch_ts: List[float],
        mp: int,
    ) -> List[_Action]:
        """Decode ``B = len(branch_rows)`` full multi-order AR actions reusing already-encoded features."""
        from galcon.gen8_train import _apply_sequential_deduction_batch, _make_ar_step_summary

        B = len(branch_rows)
        if B == 0:
            return []
        km, mf = GEN8_MAX_SUBORDERS, GEN8_MAX_FLEETS
        cur_t = int(obs["cur_t"])
        dev = self.device
        idx = torch.tensor(branch_rows, dtype=torch.long, device=dev)

        b_h_cls = h_cls[idx]
        b_h_ent = h_ent[idx]
        b_h_own = h_own[idx]
        b_h_cls0 = h_cls0[idx]
        b_tok8 = tok8[idx]
        b_pmask = bt["planet_mask"][idx]
        b_smask = bt["sel_mask"][idx]
        b_ftgt = bt["ftgt"][idx]
        b_raw_sh = bt["raw_ships"][idx]
        b_raw_x = bt["raw_x"][idx]
        b_raw_y = bt["raw_y"][idx]
        b_raw_rad = bt["raw_p_rad"][idx]
        b_raw_psh = bt["raw_p_ships"][idx]
        b_raw_own = bt["raw_p_own_sign"][idx]
        b_mdiag = bt["map_diag"][idx]
        b_fspd = bt["fleet_speed"][idx]
        b_glob = bt["glob"][idx]

        seat_k_max = torch.tensor(
            [int(self.opening_k_max if t < self.opening_swap_t else self.midgame_k_max) for t in branch_ts],
            dtype=torch.long,
            device=dev,
        )
        eff_km = max(1, min(km, int(seat_k_max.max().item())))
        rem_ships = b_raw_sh.clone()
        init_my_ships = (b_raw_sh[:, :mp] * (b_raw_own > 0.5).float()).sum(dim=1).clamp(min=1.0)
        used_tgt = torch.zeros((B, mp), dtype=torch.bool, device=dev)
        used_fleet = torch.zeros((B, cur_t), dtype=torch.bool, device=dev)
        committed = torch.zeros((B, mp), dtype=torch.float32, device=dev)
        open_smooth = torch.exp(-b_glob[:, 0] * 6.0)
        alive = torch.ones(B, dtype=torch.bool, device=dev)

        k_tgt = torch.full((B, eff_km), -1, dtype=torch.long, device=dev)
        k_pct = torch.full((B, eff_km), 9, dtype=torch.long, device=dev)
        k_sel = torch.zeros((B, eff_km, cur_t), dtype=torch.bool, device=dev)
        forced_t0 = torch.tensor(forced_tgts, dtype=torch.long, device=dev)

        for k in range(eff_km):
            if k == 0:
                a_pos = torch.arange(B, dtype=torch.long, device=dev)
                h_cls_a = b_h_cls0
                tslot_a = forced_t0
            else:
                alive_k = alive & (k < seat_k_max)
                if not bool(alive_k.any()):
                    break
                alive_idx = alive_k.nonzero(as_tuple=False).squeeze(-1)
                eff_ltgt = compute_dynamic_legal_targets(
                    b_pmask[alive_idx], b_smask[alive_idx], rem_ships[alive_idx],
                    used_tgt[alive_idx], used_fleet[alive_idx], b_ftgt[alive_idx], mp,
                )
                has_lt = eff_ltgt.any(dim=-1)
                if not bool(has_lt.any()):
                    break
                can_sub = has_lt.nonzero(as_tuple=False).squeeze(-1)
                can_idx = alive_idx[can_sub]
                lt_c = eff_ltgt[can_sub]
                step_sum = _make_ar_step_summary(
                    rem_ships[can_idx], b_raw_own[can_idx], init_my_ships[can_idx],
                    committed[can_idx], lt_c, open_smooth[can_idx], mp,
                )
                h_cls_c = net.make_step_cls(b_h_cls[can_idx], k, step_sum)
                g_logit, tgt_l_all = net.decode_gate_and_target(
                    h_cls_c, b_h_ent[can_idx], b_pmask[can_idx], lt_c, k,
                    committed_to_tgt=committed[can_idx], used_tgt=used_tgt[can_idx],
                )
                # Note: gate_bias applies ONLY at k == 0 (matching GalconGen8Agent._decode_ar_suborders)
                g_prob = torch.sigmoid(g_logit.float())
                act_sub = (g_prob >= self.gate_threshold).nonzero(as_tuple=False).squeeze(-1)
                alive.zero_()
                if act_sub.numel() == 0:
                    break
                a_pos = can_idx[act_sub]
                alive[a_pos] = True
                h_cls_a = h_cls_c[act_sub]
                tslot_a = tgt_l_all[act_sub].float().argmax(dim=-1)

            if a_pos.numel() == B:
                ex_a, leg_a = compute_gen8_sel_extra_batch(
                    tslot_a, rem_ships, b_raw_sh, b_raw_x, b_raw_y, b_raw_rad, b_raw_psh, b_raw_own,
                    b_ftgt, b_smask, used_fleet, b_tok8, committed, b_mdiag, b_fspd, mp,
                )
                h_ent_a, h_own_a = b_h_ent, b_h_own
            else:
                ex_a, leg_a = compute_gen8_sel_extra_batch(
                    tslot_a,
                    rem_ships[a_pos], b_raw_sh[a_pos], b_raw_x[a_pos], b_raw_y[a_pos],
                    b_raw_rad[a_pos], b_raw_psh[a_pos], b_raw_own[a_pos],
                    b_ftgt[a_pos], b_smask[a_pos], used_fleet[a_pos], b_tok8[a_pos],
                    committed[a_pos], b_mdiag[a_pos], b_fspd[a_pos], mp,
                )
                h_ent_a, h_own_a = b_h_ent[a_pos], b_h_own[a_pos]
            has_leg = leg_a.any(dim=-1)
            prim_l_a, sec_l_a = net.decode_sources(
                h_cls_a, h_ent_a, tslot_a, ex_a, leg_a, mp, h_own=h_own_a
            )
            prim_a = prim_l_a.float().argmax(dim=-1)
            row_a = torch.arange(a_pos.numel(), device=dev)
            sec_mask = leg_a.clone()
            sec_mask[row_a, prim_a] = False
            sec_p = torch.sigmoid(sec_l_a.float())
            sb_a = torch.zeros_like(leg_a)
            sb_a[:, :mp] = sec_mask[:, :mp] & (sec_p[:, :mp] >= self.sel_threshold)
            if cur_t > mp:
                sb_a[:, mp:] = sec_mask[:, mp:] & (sec_p[:, mp:] >= self.redir_threshold)
            sb_a[row_a, prim_a] = has_leg

            pct_l_a = net.decode_pct(h_cls_a, h_ent_a, tslot_a, prim_a, ex_a).float()
            pb_a = pct_l_a.argmax(dim=-1)

            k_tgt[a_pos, k] = torch.where(has_leg, tslot_a, torch.full_like(tslot_a, -1))
            k_pct[a_pos, k] = pb_a
            k_sel[a_pos, k] = sb_a

            _apply_sequential_deduction_batch(
                rem_ships, used_tgt, used_fleet, committed, a_pos, tslot_a, pb_a, sb_a, max_p=mp
            )

        k_tgt_np = k_tgt.cpu().numpy().astype(np.int32)
        k_pct_np = k_pct.cpu().numpy().astype(np.int32)
        k_sel_np = k_sel.cpu().numpy().astype(np.uint8)
        acts: List[_Action] = []
        for bi, r in enumerate(branch_rows):
            a = _Action(km, mp, mf)
            a.tgt[:eff_km] = k_tgt_np[bi]
            a.pct[:eff_km] = k_pct_np[bi]
            a.sel[:eff_km, :cur_t] = k_sel_np[bi]
            fc = int(obs["f_cnts"][r])
            if fc > 0:
                a.fids[:fc] = obs["f_ids"][r, :fc]
            a.fcnt = fc
            acts.append(a)
        return acts

    @staticmethod
    def _pad_t_dim(t: torch.Tensor, target_t: int, fill_value: float | int | bool = 0) -> torch.Tensor:
        cur = t.shape[1]
        if cur >= target_t:
            return t[:, :target_t]
        pad_shape = list(t.shape)
        pad_shape[1] = target_t - cur
        pad = torch.full(pad_shape, fill_value, dtype=t.dtype, device=t.device)
        return torch.cat([t, pad], dim=1)

    @torch.no_grad()
    def _eval_and_expand_batch(
        self,
        new_leaves: List[_Node],
        lazy_nodes: List[_Node],
        player: int,
        mirrors: Tuple[Tuple[bool, bool], Tuple[bool, bool]],
        mp: int,
        map_diag: float,
        fleet_speed: float,
        net: GalconGen8Transformer,
    ) -> None:
        """Fuse new-leaf scoring and lazy interior expansion into ONE ``_extract`` + ONE ``net.encode`` pass."""
        from galcon.gen8_train import _make_ar_step_summary, _obs_slice_to_tensors

        live_new: List[_Node] = []
        for nd in new_leaves:
            _tick, done, winner = self._read_meta(nd.h)
            if done:
                nd.terminal = True
                nd.value = 2.0 if winner == player else (0.0 if winner == 0 else -2.0)
            else:
                live_new.append(nd)

        todo = [nd for nd in lazy_nodes if not nd.terminal and not nd.expanded and nd.depth < self.max_depth]
        L = len(live_new)
        E = len(todo)
        if L == 0 and E == 0:
            return

        opp = 3 - player
        miss_idx = [i for i, nd in enumerate(todo) if nd._my_cache is None]
        n_miss = len(miss_idx)

        enc_hs = [nd.h for nd in live_new] + [todo[i].h for i in miss_idx] + [nd.h for nd in todo]
        enc_pl = [player] * (L + n_miss) + [opp] * E
        enc_mir = [mirrors[0]] * (L + n_miss) + [mirrors[1]] * E

        obs_enc = self._extract(enc_hs, enc_pl, enc_mir, mp, map_diag, fleet_speed)
        rows_enc = np.arange(len(enc_hs))
        bt_enc = _obs_slice_to_tensors(obs_enc, rows_enc, self.device)
        tok8_enc, glob8_enc, pair_enc = augment_gen8_batch(
            bt_enc["tok"], bt_enc["coords"], bt_enc["ftgt"], bt_enc["glob"], bt_enc["tok_mask"],
            bt_enc["planet_mask"], bt_enc["raw_ships"], bt_enc["raw_x"], bt_enc["raw_y"],
            bt_enc["raw_p_rad"], bt_enc["raw_p_ships"], bt_enc["raw_p_own_sign"],
            bt_enc["map_diag"], bt_enc["fleet_speed"],
        )
        h_cls_enc, h_ent_enc = net.encode(tok8_enc, pair_enc, glob8_enc, bt_enc["tok_mask"])
        enc_cur_t = int(obs_enc["cur_t"])

        # 1) Score newly created leaves & cache our-seat encodings for potential lazy expansion
        if L > 0:
            if net is self.main_model:
                v_my = self.main_model.decode_value_only(
                    h_cls_enc[:L], h_ent_enc[:L], bt_enc["tok_mask"][:L], wdl_temp=self.wdl_temp
                ).float().cpu().numpy()
            else:
                v_my = self._leaf_values(obs_enc, np.arange(L))
            for i, nd in enumerate(live_new):
                vw = self.val_weight_open if nd.t < GEN8_OPENING_SWAP_T else self.val_weight
                heur = nd.h.evaluate_heuristic(player, self.heur_horizon)
                nd.value = vw * float(v_my[i]) + (1.0 - vw) * float(heur)
                if nd.depth < self.max_depth:
                    nd._my_cache = {
                        "h_cls": h_cls_enc[i : i + 1],
                        "h_ent": h_ent_enc[i : i + 1],
                        "tok8": tok8_enc[i : i + 1],
                        "planet_mask": bt_enc["planet_mask"][i : i + 1],
                        "sel_mask": bt_enc["sel_mask"][i : i + 1],
                        "ftgt": bt_enc["ftgt"][i : i + 1],
                        "raw_ships": bt_enc["raw_ships"][i : i + 1],
                        "raw_x": bt_enc["raw_x"][i : i + 1],
                        "raw_y": bt_enc["raw_y"][i : i + 1],
                        "raw_p_rad": bt_enc["raw_p_rad"][i : i + 1],
                        "raw_p_ships": bt_enc["raw_p_ships"][i : i + 1],
                        "raw_p_own_sign": bt_enc["raw_p_own_sign"][i : i + 1],
                        "map_diag": bt_enc["map_diag"][i : i + 1],
                        "fleet_speed": bt_enc["fleet_speed"][i : i + 1],
                        "glob": bt_enc["glob"][i : i + 1],
                        "f_ids": obs_enc["f_ids"][i].copy(),
                        "f_cnt": int(obs_enc["f_cnts"][i]),
                        "cur_t": enc_cur_t,
                    }

        if E == 0:
            return

        # 2) Build branching interior actions for lazily-expanded nodes (reusing cached our-seat encodings)
        miss_pos = {orig_i: L + k for k, orig_i in enumerate(miss_idx)}
        opp_off = L + n_miss
        cur_t = enc_cur_t
        for nd in todo:
            if nd._my_cache is not None:
                cur_t = max(cur_t, int(nd._my_cache["cur_t"]))

        M = 2 * E
        mf = GEN8_MAX_FLEETS
        f_ids_all = np.zeros((M, mf), dtype=np.int32)
        f_cnts_all = np.zeros(M, dtype=np.int32)
        _BT_KEYS = (
            "planet_mask", "sel_mask", "ftgt", "raw_ships", "raw_x", "raw_y",
            "raw_p_rad", "raw_p_ships", "raw_p_own_sign", "map_diag", "fleet_speed", "glob",
        )

        rows_bt: List[Dict[str, torch.Tensor]] = []
        rows_tok8: List[torch.Tensor] = []
        rows_hcls: List[torch.Tensor] = []
        rows_hent: List[torch.Tensor] = []
        for is_opp in (False, True):
            for i in range(E):
                if is_opp:
                    r = opp_off + i
                    f_ids_all[E + i] = obs_enc["f_ids"][r]
                    f_cnts_all[E + i] = int(obs_enc["f_cnts"][r])
                    bd = {k: bt_enc[k][r : r + 1] for k in _BT_KEYS}
                    t8, hc, he = tok8_enc[r : r + 1], h_cls_enc[r : r + 1], h_ent_enc[r : r + 1]
                else:
                    c = todo[i]._my_cache
                    if c is not None:
                        f_ids_all[i] = c["f_ids"]
                        f_cnts_all[i] = int(c["f_cnt"])
                        bd = c
                        t8, hc, he = c["tok8"], c["h_cls"], c["h_ent"]
                    else:
                        r = miss_pos[i]
                        f_ids_all[i] = obs_enc["f_ids"][r]
                        f_cnts_all[i] = int(obs_enc["f_cnts"][r])
                        bd = {k: bt_enc[k][r : r + 1] for k in _BT_KEYS}
                        t8, hc, he = tok8_enc[r : r + 1], h_cls_enc[r : r + 1], h_ent_enc[r : r + 1]
                rows_bt.append(bd)
                rows_tok8.append(self._pad_t_dim(t8, cur_t, 0.0))
                rows_hcls.append(hc)
                rows_hent.append(self._pad_t_dim(he, cur_t, 0.0))

        bt: Dict[str, torch.Tensor] = {}
        for k in ("planet_mask", "raw_p_rad", "raw_p_ships", "raw_p_own_sign", "map_diag", "fleet_speed", "glob"):
            bt[k] = torch.cat([rb[k] for rb in rows_bt], dim=0)
        for k in ("sel_mask", "raw_ships", "raw_x", "raw_y"):
            fill = False if k == "sel_mask" else 0.0
            bt[k] = torch.cat([self._pad_t_dim(rb[k], cur_t, fill) for rb in rows_bt], dim=0)
        bt["ftgt"] = torch.cat([self._pad_t_dim(rb["ftgt"], cur_t, -1) for rb in rows_bt], dim=0)
        tok8 = torch.cat(rows_tok8, dim=0)
        h_cls = torch.cat(rows_hcls, dim=0)
        h_ent = torch.cat(rows_hent, dim=0)
        obs_cat = {"cur_t": np.int32(cur_t), "f_ids": f_ids_all, "f_cnts": f_cnts_all}

        dev = self.device
        used_tgt0 = torch.zeros((M, mp), dtype=torch.bool, device=dev)
        used_fl0 = torch.zeros((M, cur_t), dtype=torch.bool, device=dev)
        comm0 = torch.zeros((M, mp), dtype=torch.float32, device=dev)
        init_sh0 = (bt["raw_ships"][:, :mp] * (bt["raw_p_own_sign"] > 0.5).float()).sum(dim=1).clamp(min=1.0)
        open_sm0 = torch.exp(-bt["glob"][:, 0] * 6.0)
        eff_ltgt0 = compute_dynamic_legal_targets(
            bt["planet_mask"], bt["sel_mask"], bt["raw_ships"], used_tgt0, used_fl0, bt["ftgt"], mp
        )
        step_sum0 = _make_ar_step_summary(
            bt["raw_ships"], bt["raw_p_own_sign"], init_sh0, comm0, eff_ltgt0, open_sm0, mp
        )
        h_cls0 = net.make_step_cls(h_cls, 0, step_sum0)
        g_logit0, tgt_l0 = net.decode_gate_and_target(
            h_cls0, h_ent, bt["planet_mask"], eff_ltgt0, 0, committed_to_tgt=comm0, used_tgt=used_tgt0
        )
        gate_p0 = torch.sigmoid(g_logit0.float() + self.gate_bias).cpu().numpy()
        tgt_p0 = F.softmax(tgt_l0.float(), dim=-1).cpu().numpy()
        ltgt0_np = eff_ltgt0.cpu().numpy()

        branch_rows: List[int] = []
        forced_tgts: List[int] = []
        branch_ts: List[float] = []
        row_specs: List[List[Tuple[str, int, float]]] = [[] for _ in range(M)]

        for i, nd in enumerate(todo):
            for seat_off, k_lim, p_min, is_opp in (
                (0, self.interior_my_k, self.min_branch_prob, False),
                (E, self.interior_op_k, self.min_opp_branch_prob, True),
            ):
                r = i + seat_off
                g = float(gate_p0[r])
                leg_idxs = np.flatnonzero(ltgt0_np[r])
                if leg_idxs.size == 0:
                    row_specs[r].append(("hold", -1, 1.0))
                    continue

                probs = tgt_p0[r, leg_idxs]
                order = leg_idxs[np.argsort(-probs)]
                t_best = int(order[0])
                p_best = float(tgt_p0[r, t_best])
                want_act = g >= self.gate_threshold

                if want_act:
                    b_idx = len(branch_rows)
                    branch_rows.append(r)
                    forced_tgts.append(t_best)
                    branch_ts.append(nd.t)
                    row_specs[r].append(("branch", b_idx, max(1e-6, g * p_best)))
                    for t_alt in order[1:k_lim]:
                        p_alt = float(tgt_p0[r, int(t_alt)])
                        if p_alt >= p_min:
                            b_idx = len(branch_rows)
                            branch_rows.append(r)
                            forced_tgts.append(int(t_alt))
                            branch_ts.append(nd.t)
                            row_specs[r].append(("branch", b_idx, max(1e-6, g * p_alt)))
                    allow_hold = (
                        (self.opp_mode == "decoupled") if is_opp
                        else (self.interior_hold or (1.0 - g) >= self.interior_hold_min_prob)
                    )
                    if is_opp and not allow_hold and (1.0 - g) >= self.interior_hold_min_prob:
                        allow_hold = True
                    if allow_hold and (1.0 - g) > 1e-4:
                        row_specs[r].append(("hold", -1, 1.0 - g))
                else:
                    row_specs[r].append(("hold", -1, max(1e-6, 1.0 - g)))
                    if k_lim > 1 and g >= p_min:
                        for t_alt in order[: max(1, k_lim - 1)]:
                            p_alt = float(tgt_p0[r, int(t_alt)])
                            if g * p_alt >= p_min * 0.5:
                                b_idx = len(branch_rows)
                                branch_rows.append(r)
                                forced_tgts.append(int(t_alt))
                                branch_ts.append(nd.t)
                                row_specs[r].append(("branch", b_idx, max(1e-6, g * p_alt)))

        decoded_acts: List[_Action] = []
        if branch_rows:
            h_own = net.sel_own_proj(h_ent)
            decoded_acts = self._decode_batched_branches(
                net, obs_cat, bt, tok8, h_cls, h_ent, h_own, h_cls0, branch_rows, forced_tgts, branch_ts, mp
            )

        for i, nd in enumerate(todo):
            my_raw_a, my_raw_w = [], []
            for kind, b_idx, w in row_specs[i]:
                my_raw_a.append(self._hold(mp) if kind == "hold" else decoded_acts[b_idx])
                my_raw_w.append(w)
            my_acts, my_P = _dedup_actions_with_priors(my_raw_a, my_raw_w, self.prior_temp)

            op_raw_a, op_raw_w = [], []
            for kind, b_idx, w in row_specs[E + i]:
                op_raw_a.append(self._hold(mp) if kind == "hold" else decoded_acts[b_idx])
                op_raw_w.append(w)
            op_acts, op_P = _dedup_actions_with_priors(op_raw_a, op_raw_w, self.prior_temp)
            nd.set_actions(my_acts, my_P, op_acts, op_P)
            nd._my_cache = None

    @torch.no_grad()
    def _expand_leaves(
        self,
        leaves: List[_Node],
        player: int,
        mirrors: Tuple[Tuple[bool, bool], Tuple[bool, bool]],
        mp: int,
        map_diag: float,
        fleet_speed: float,
        net: GalconGen8Transformer,
    ) -> None:
        """Convenience helper: evaluate leaf values and eagerly expand interior actions."""
        self._eval_and_expand_batch(leaves, [], player, mirrors, mp, map_diag, fleet_speed, net)
        self._eval_and_expand_batch([], leaves, player, mirrors, mp, map_diag, fleet_speed, net)

    def _build_root_opp_actions(self, sim: GalconSim, ctx: Dict[str, Any], mp: int) -> Tuple[List[_Action], np.ndarray]:
        """Build 1 or more full multi-order opponent replies at the root."""
        opp_enc: Optional[EncodedGen7State] = ctx.get("opp_enc")
        if opp_enc is None or not ctx.get("use_opp", True):
            return [self._hold(mp)], np.ones(1, dtype=np.float64)

        opp_orders: List[Order] = ctx.get("opp_orders") or []
        op_ar = self._orders_to_action(opp_enc, opp_orders, mp) if opp_orders else self._hold(mp)
        g_t = ctx.get("opp_gate0_l")
        # Note: opp_gate0_l from _decode_ar_suborders already includes self.gate_bias
        g = float(torch.sigmoid(g_t[0]).item()) if g_t is not None else (0.75 if not op_ar.is_hold else 0.25)

        if self.interior_op_k <= 1 and self.opp_mode == "argmax":
            return [op_ar], np.ones(1, dtype=np.float64)

        raw_acts: List[_Action] = []
        raw_w: List[float] = []
        opp_tgt0_l: Optional[torch.Tensor] = ctx.get("opp_tgt0_l")
        tgt_p = F.softmax(opp_tgt0_l[0].float(), dim=-1).cpu().numpy() if opp_tgt0_l is not None else None

        if not op_ar.is_hold:
            p0 = float(tgt_p[int(op_ar.tgt[0])]) if (tgt_p is not None and int(op_ar.tgt[0]) >= 0) else 1.0
            raw_acts.append(op_ar)
            raw_w.append(max(1e-6, g * p0))
        else:
            raw_acts.append(op_ar)
            raw_w.append(max(1e-6, 1.0 - g))

        # Decode top-K alternative multi-order opponent replies reusing root's already-encoded opponent tensors!
        if self.interior_op_k > 1 and tgt_p is not None and ctx.get("opp_h_cls") is not None:
            leg = np.flatnonzero(opp_enc.legal_targets)
            if leg.size > 0:
                order = leg[np.argsort(-tgt_p[leg])]
                first_t = int(op_ar.tgt[0]) if not op_ar.is_hold else -1
                net = ctx["net"]
                k_max = int(ctx["k_max"])
                added = 0
                need_alts = self.interior_op_k - (0 if op_ar.is_hold else 1)
                for t_idx in order:
                    if added >= need_alts:
                        break
                    ti = int(t_idx)
                    if ti == first_t:
                        continue
                    pt = float(tgt_p[ti])
                    if pt < self.min_opp_branch_prob:
                        break
                    s_alt, _, _, _ = self._decode_ar_suborders(
                        opp_enc, ctx["opp_h_cls"], ctx["opp_h_ent"], ctx["opp_tok8"], ctx["opp_batch"],
                        k_max=k_max, force_first_target=ti, model=net,
                    )
                    o_alt = decode_gen8_suborders_to_orders(sim, opp_enc, s_alt)
                    if o_alt:
                        raw_acts.append(self._orders_to_action(opp_enc, o_alt, mp))
                        raw_w.append(max(1e-6, g * pt))
                        added += 1

        # Optional HOLD reply for opponent
        if not op_ar.is_hold and (self.opp_mode == "decoupled" or (1.0 - g) >= self.interior_hold_min_prob):
            if (1.0 - g) > 1e-4:
                raw_acts.append(self._hold(mp))
                raw_w.append(1.0 - g)

        return _dedup_actions_with_priors(raw_acts, raw_w, self.prior_temp)

    def _select(self, node: _Node) -> Tuple[int, int]:
        sq = math.sqrt(max(1, node.N))
        n_eff = node.my_N + node.my_pend
        fpu_my = node.value - (self.fpu_reduction if node.depth > 0 else 0.0)
        q = np.where(n_eff > 0, (node.my_W - self.virtual_loss * node.my_pend) / np.maximum(n_eff, 1), fpu_my)
        a = int(np.argmax(q + self.c_puct * node.my_P * sq / (1.0 + n_eff)))
        if len(node.op_acts) == 1:
            return a, 0
        o_eff = node.op_N + node.op_pend
        fpu_op = -node.value - (self.fpu_reduction if node.depth > 0 else 0.0)
        qo = np.where(o_eff > 0, (-node.op_W - self.virtual_loss * node.op_pend) / np.maximum(o_eff, 1), fpu_op)
        b = int(np.argmax(qo + self.c_puct * node.op_P * sq / (1.0 + o_eff)))
        return a, b

    @staticmethod
    def _mark(path: List[Tuple[_Node, int, int]], delta: int) -> None:
        for nd, a, b in path:
            nd.my_pend[a] += delta
            nd.op_pend[b] += delta

    @staticmethod
    def _backup(path: List[Tuple[_Node, int, int]], v: float) -> None:
        for nd, a, b in path:
            nd.N += 1
            nd.my_N[a] += 1
            nd.my_W[a] += v
            nd.op_N[b] += 1
            nd.op_W[b] += v

    def _transplant_cached(self, root: _Node, cached: _Node) -> int:
        """Transfer matching action-pair children & visit stats from an exact state-matched subtree."""
        my_map = {act.sig(): idx for idx, act in enumerate(root.my_acts)}
        op_map = {act.sig(): idx for idx, act in enumerate(root.op_acts)}
        reused_visits = 0
        for (old_a, old_b), child in list(cached.children.items()):
            if old_a >= len(cached.my_acts) or old_b >= len(cached.op_acts):
                continue
            na = my_map.get(cached.my_acts[old_a].sig())
            nb = op_map.get(cached.op_acts[old_b].sig())
            if na is None or nb is None or (na, nb) in root.children:
                continue
            # Detach child from cached tree so cached.close() won't free it
            del cached.children[(old_a, old_b)]
            child.rebase_depth(1)
            root.children[(na, nb)] = child
            # Transfer exact visit count & accumulated value for this edge (1 initial leaf eval + child.N backups)
            n_ch = 1 + int(child.N)
            w_ch = float(child.value) + (float(child.my_W.sum()) if len(child.my_W) > 0 else 0.0)
            root.N += n_ch
            root.my_N[na] += n_ch
            root.my_W[na] += w_ch
            root.op_N[nb] += n_ch
            root.op_W[nb] += w_ch
            reused_visits += n_ch
        if reused_visits > 0:
            root.value = float(root.my_W.sum() / max(1.0, float(root.my_N.sum())))
        cached.close()
        return reused_visits

    def _cache_chosen_children(self, root: _Node, pick: int, player: int) -> None:
        """Keep selected root children in bounded exact-state cache; close everything else."""
        if not self.reuse_subtree or self.max_cached_trees <= 0:
            return
        # Evict stale entries older than current tick
        cur_tick = int(root.h.tick) if root.h is not None else -1
        for k in list(self._tree_cache.keys()):
            if k[0] <= cur_tick:
                self._tree_cache.pop(k).close()
        for (a, b), child in list(root.children.items()):
            if a != pick or child.h is None or child.terminal:
                continue
            # Detach from root so root.close() does not free the cached child
            del root.children[(a, b)]
            child.clear_encoder_caches()
            key = _cpp_state_key(child.h, player)
            old = self._tree_cache.pop(key, None)
            if old is not None:
                old.close()
            self._tree_cache[key] = child
            while len(self._tree_cache) > self.max_cached_trees:
                _, ev = self._tree_cache.popitem(last=False)
                ev.close()

    def _augment_root_candidates(
        self,
        sim: GalconSim,
        enc: EncodedGen7State,
        ordered: List[Tuple[List[Order], float]],
        ar_subs: Optional[List[Tuple[int, int, np.ndarray]]],
        mp: int,
    ) -> Tuple[List[Tuple[List[Order], float]], List[_Action]]:
        """Optionally enrich root candidates with send-sizing (±20% pct) and trimmed-suborder variants."""
        out_ord = list(ordered)
        out_acts = [self._orders_to_action(enc, o, mp) for o, _ in out_ord]
        if not self.root_pct_variants or not ar_subs:
            return out_ord, out_acts

        seen = {a.sig() for a in out_acts}
        cap = max(int(self.max_candidates), int(getattr(self, "_aug_max_candidates", self.max_candidates)))

        def _try_add(subs: List[Tuple[int, int, np.ndarray]], rel_lp: float) -> None:
            if len(out_ord) >= cap:
                return
            ords = decode_gen8_suborders_to_orders(sim, enc, subs)
            if not ords:
                return
            act = self._orders_to_action(enc, ords, mp)
            sig = act.sig()
            if sig in seen:
                return
            seen.add(sig)
            out_ord.append((ords, rel_lp))
            out_acts.append(act)

        # 1) Trimmed primary sub-order (prevents multi-front over-extension when AR emits >= 2 sub-orders)
        if len(ar_subs) >= 2:
            _try_add([ar_subs[0]], -0.10)

        # 2) Send-percentage sizing variants (-20% defensive / +20% breakthrough) on sub-order 0
        t0, pb0, sb0 = ar_subs[0]
        if bool(sb0[:mp].any()):
            for delta in (-4, +4):
                pb_alt = max(2, min(19, int(pb0) + delta))
                if pb_alt == int(pb0):
                    continue
                subs_alt = [(t0, pb_alt, sb0)] + list(ar_subs[1:])
                _try_add(subs_alt, -0.14)

        return out_ord, out_acts

    # ------------------------------------------------------------------ act

    @torch.no_grad()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if self.v3_above_planets > 0 and len(sim.planets) > self.v3_above_planets:
            return GalconGen8SearchAgent.act(self, sim, player)
        early, ctx = self._search_root(sim, player)
        if ctx is None:
            return early if early is not None else []
        if not (HAS_FAST_SIM_CPP and _LIB is not None and FastGalconCppSim.can_represent(sim)):
            return GalconGen8SearchAgent.act(self, sim, player)

        enc: EncodedGen7State = ctx["enc"]
        ordered: List[Tuple[List[Order], float]] = ctx["ordered"]
        ar_orders: List[Order] = ctx["ar_orders"]
        mp = max(1, len(enc.planet_ids))
        opp = 3 - player
        step = self.step_ticks or board_step_ticks(sim.width, sim.height, sim.fleet_speed, sim.tick_dt)
        dt_step = step * float(sim.tick_dt)
        mirrors = ((bool(ctx["mx"]), bool(ctx["my"])), self._get_mirror(sim, opp))

        ordered, my_acts = self._augment_root_candidates(sim, enc, ordered, ctx.get("ar_subs"), mp)
        rel_raw = np.asarray([lp for _, lp in ordered], dtype=np.float64)
        rel = rel_raw / self.prior_temp
        my_P = np.exp(rel - rel.max())
        my_P /= my_P.sum()

        op_acts, op_P = self._build_root_opp_actions(sim, ctx, mp)

        root = _Node(FastGalconCppSim.from_sim(sim), 0, ctx["match_t"])
        root.set_actions(my_acts, my_P, op_acts, op_P)
        net = ctx["net"]
        reused = 0
        if self.reuse_subtree and self._tree_cache:
            skey = _sim_state_key(sim, player)
            cached = self._tree_cache.pop(skey, None)
            if cached is not None:
                reused = self._transplant_cached(root, cached)

        try:
            # Batch 1: evaluate any unvisited root candidates against opponent's primary reply (1-seat only!).
            pairs = [(a, 0) for a in range(len(my_acts)) if (a, 0) not in root.children]
            new_done = 0
            n_batches = 0
            n_lazy_exp = 0
            if pairs:
                kids = self._new_children_batch([root] * len(pairs), pairs, mp, player, step, dt_step)
                self._eval_and_expand_batch(kids, [], player, mirrors, mp, enc.map_diag, enc.fleet_speed, net)
                for (a, b), kid in zip(pairs, kids):
                    self._backup([(root, a, b)], kid.value)
                root.value = float(root.my_W.sum() / max(1.0, float(root.my_N.sum())))
                new_done += len(pairs)
                n_batches = 1

            while new_done < self.sims and not self._should_stop(root):
                paths: List[List[Tuple[_Node, int, int]]] = []
                step_parents: List[_Node] = []
                step_pairs: List[Tuple[int, int]] = []
                lazy_nodes: List[_Node] = []
                lazy_paths: List[List[Tuple[_Node, int, int]]] = []
                known: List[Tuple[List[Tuple[_Node, int, int]], float]] = []
                pending_edges: set = set()
                pending_lazy: set = set()
                for _ in range(min(self.leaf_batch, self.sims - new_done)):
                    path: List[Tuple[_Node, int, int]] = []
                    nd = root
                    collided = False
                    is_lazy = False
                    while True:
                        a, b = self._select(nd)
                        path.append((nd, a, b))
                        child = nd.children.get((a, b))
                        if child is None:
                            ekey = (id(nd), a, b)
                            if ekey in pending_edges:
                                collided = True
                                break
                            pending_edges.add(ekey)
                            step_parents.append(nd)
                            step_pairs.append((a, b))
                            paths.append(path)
                            break
                        if child.terminal or child.depth >= self.max_depth:
                            known.append((path, child.value))
                            break
                        if not child.expanded:
                            # First revisit to a promising interior node: lazily expand it without wasting a sim!
                            cid = id(child)
                            if cid in pending_lazy:
                                collided = True
                                break
                            pending_lazy.add(cid)
                            lazy_nodes.append(child)
                            lazy_paths.append(path)
                            is_lazy = True
                            break
                        nd = child
                    if collided:
                        break
                    self._mark(path, +1)
                    if not is_lazy:
                        new_done += 1

                if not step_parents and not lazy_nodes and not known:
                    break
                new_leaves: List[_Node] = []
                if step_parents:
                    new_leaves = self._new_children_batch(step_parents, step_pairs, mp, player, step, dt_step)
                if new_leaves or lazy_nodes:
                    self._eval_and_expand_batch(
                        new_leaves, lazy_nodes, player, mirrors, mp, enc.map_diag, enc.fleet_speed, net
                    )
                    n_lazy_exp += len(lazy_nodes)
                    for path in lazy_paths:
                        self._mark(path, -1)
                    for path, leaf in zip(paths, new_leaves):
                        self._mark(path, -1)
                        self._backup(path, leaf.value)
                for path, v in known:
                    self._mark(path, -1)
                    self._backup(path, v)
                n_batches += 1

            q = np.where(root.my_N > 0, root.my_W / np.maximum(root.my_N, 1), -np.inf)
            if self.pick_mode == "q_prior":
                # Low-sim Q+prior selection (avoids prior-visit bias throwing away higher-Q moves at 24-48 sims)
                score = q + self.prior_weight * rel_raw
                elig = root.my_N >= self.min_pick_visits
                if not bool(elig.any()):
                    elig = root.my_N >= max(1.0, float(root.my_N.max()))
                best = int(np.argmax(np.where(elig, score, -np.inf)))
                pick = 0
                if best != 0 and (score[best] - score[0]) >= self.override_margin:
                    pick = best
            else:
                best = int(np.lexsort((q, root.my_N))[-1])
                pick = 0
                if best != 0 and q[best] - q[0] >= self.override_margin:
                    pick = best
            self.last_stats = {
                "sims": new_done + reused, "new_sims": new_done, "reused": reused,
                "batches": n_batches, "lazy_expanded": n_lazy_exp, "step_ticks": step,
                "pick": pick, "best": best, "root_op_acts": len(op_acts),
                "q": q.tolist(), "n": root.my_N.tolist(),
            }
            if self.reuse_subtree:
                self._cache_chosen_children(root, pick, player)
            return ordered[pick][0] if pick != 0 else ar_orders
        finally:
            root.close()

    def _new_children_batch(
        self, parents: List[_Node], pairs: List[Tuple[int, int]], mp: int, player: int, step: int, dt_step: float
    ) -> List[_Node]:
        hs = self._step_children(parents, pairs, mp, player, step)
        kids: List[_Node] = []
        for parent, (a, b), h in zip(parents, pairs, hs):
            kid = _Node(h, parent.depth + 1, parent.t + dt_step)
            parent.children[(a, b)] = kid
            kids.append(kid)
        return kids

    def _should_stop(self, root: _Node) -> bool:
        vis = root.my_N > 0
        if vis.sum() < 2:
            return False
        q = root.my_W[vis] / root.my_N[vis]
        if q.min() > self.decided_value or q.max() < -self.decided_value:
            return True
        top = np.sort(q)[::-1]
        return bool(top[0] - top[1] >= self.early_stop_margin)


class GalconGen8BeamSearchAgent(GalconGen8MCTSAgent):
    """Matched-Horizon Reactive Multi-Ply Beam Search over Gen 8 macro actions.

    Eliminates the three failure modes of low-sim PUCT in simultaneous-move GalCon:
    1. Matched horizon: every top-K candidate is compared at identical reactive checkpoints
       (zero horizon-drift bias between shallow and deep branches).
    2. Reactive spacing: both seats issue full multi-order policy responses every 2-3 ticks
       before the final flight-resolution cruise (2.2x lower rollout error than 1-ply/6-tick freezes).
    3. Symmetric opponent branching: when the opponent has a strong alternative root counter-reply,
       every top-K candidate is evaluated symmetrically against the same opponent reply distribution.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        *,
        beam_k: int = 4,
        react_steps: Tuple[int, ...] | str = (2, 2, 2, 2),
        tail_ticks: Optional[int] = None,
        prune_after: int = 2,
        prune_k: int = 2,
        root_op_k: int = 2,
        min_opp_branch_prob: float = 0.22,
        opp_worst_weight: float = 0.25,
        mid_weight: float = 0.25,
        override_margin: float = 0.025,
        early_stop_margin: float = 0.25,
        decided_value: float = 0.92,
        root_pct_variants: bool = True,
        root_pct_max_planets: int = 16,
        root_pct_max_candidates: int = 10,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("v3_above_planets", 0)
        kwargs.setdefault("interior_op_k", max(1, int(root_op_k)))
        kwargs.setdefault("min_opp_branch_prob", float(min_opp_branch_prob))
        super().__init__(
            checkpoint_path,
            override_margin=override_margin,
            early_stop_margin=early_stop_margin,
            decided_value=decided_value,
            root_pct_variants=bool(root_pct_variants),
            **kwargs,
        )
        self.beam_k = max(2, int(beam_k))
        if isinstance(react_steps, str):
            self.react_steps = tuple(max(1, int(x)) for x in react_steps.split("-") if x.strip())
        else:
            self.react_steps = tuple(max(1, int(x)) for x in react_steps)
        self.tail_ticks = None if tail_ticks is None else max(1, int(tail_ticks))
        self.prune_after = max(0, int(prune_after))
        self.prune_k = max(2, int(prune_k))
        self.root_op_k = max(1, int(root_op_k))
        self.opp_worst_weight = float(opp_worst_weight)
        self.mid_weight = float(mid_weight)
        self.root_pct_max_planets = max(0, int(root_pct_max_planets))
        self._aug_max_candidates = max(int(self.max_candidates), int(root_pct_max_candidates))

    def _rollout_step_policy(
        self,
        hs: List[FastGalconCppSim],
        ts: List[float],
        player: int,
        mirrors: Tuple[Tuple[bool, bool], Tuple[bool, bool]],
        mp: int,
        map_diag: float,
        fleet_speed: float,
        net: GalconGen8Transformer,
        need_actions: bool,
    ) -> Tuple[List[float], List[_Action], List[_Action]]:
        """Score our value and (optionally) decode greedy multi-order policy for both seats in ONE encode."""
        from galcon.gen8_train import _make_ar_step_summary, _obs_slice_to_tensors

        B = len(hs)
        if B == 0:
            return [], [], []
        opp = 3 - player
        if not need_actions:
            obs = self._extract(hs, [player] * B, [mirrors[0]] * B, mp, map_diag, fleet_speed)
            rows = np.arange(B)
            bt = _obs_slice_to_tensors(obs, rows, self.device)
            tok8, glob8, pair = augment_gen8_batch(
                bt["tok"], bt["coords"], bt["ftgt"], bt["glob"], bt["tok_mask"], bt["planet_mask"],
                bt["raw_ships"], bt["raw_x"], bt["raw_y"], bt["raw_p_rad"], bt["raw_p_ships"],
                bt["raw_p_own_sign"], bt["map_diag"], bt["fleet_speed"],
            )
            h_cls, h_ent = self.main_model.encode(tok8, pair, glob8, bt["tok_mask"])
            v_my = self.main_model.decode_value_only(
                h_cls, h_ent, bt["tok_mask"], wdl_temp=self.wdl_temp
            ).float().cpu().numpy()
            vals = [
                (self.val_weight_open if ts[i] < GEN8_OPENING_SWAP_T else self.val_weight) * float(v_my[i])
                + (1.0 - (self.val_weight_open if ts[i] < GEN8_OPENING_SWAP_T else self.val_weight))
                * float(hs[i].evaluate_heuristic(player, self.heur_horizon))
                for i in range(B)
            ]
            return vals, [], []

        M = 2 * B
        obs = self._extract(hs * 2, [player] * B + [opp] * B, [mirrors[0]] * B + [mirrors[1]] * B, mp, map_diag, fleet_speed)
        rows = np.arange(M)
        bt = _obs_slice_to_tensors(obs, rows, self.device)
        tok8, glob8, pair = augment_gen8_batch(
            bt["tok"], bt["coords"], bt["ftgt"], bt["glob"], bt["tok_mask"], bt["planet_mask"],
            bt["raw_ships"], bt["raw_x"], bt["raw_y"], bt["raw_p_rad"], bt["raw_p_ships"],
            bt["raw_p_own_sign"], bt["map_diag"], bt["fleet_speed"],
        )
        h_cls, h_ent = net.encode(tok8, pair, glob8, bt["tok_mask"])
        if net is self.main_model:
            v_my = self.main_model.decode_value_only(
                h_cls[:B], h_ent[:B], bt["tok_mask"][:B], wdl_temp=self.wdl_temp
            ).float().cpu().numpy()
        else:
            v_my = self._leaf_values(obs, np.arange(B))

        vals = [
            (self.val_weight_open if ts[i] < GEN8_OPENING_SWAP_T else self.val_weight) * float(v_my[i])
            + (1.0 - (self.val_weight_open if ts[i] < GEN8_OPENING_SWAP_T else self.val_weight))
            * float(hs[i].evaluate_heuristic(player, self.heur_horizon))
            for i in range(B)
        ]

        dev = self.device
        cur_t = int(obs["cur_t"])
        used_tgt0 = torch.zeros((M, mp), dtype=torch.bool, device=dev)
        used_fl0 = torch.zeros((M, cur_t), dtype=torch.bool, device=dev)
        comm0 = torch.zeros((M, mp), dtype=torch.float32, device=dev)
        init_sh0 = (bt["raw_ships"][:, :mp] * (bt["raw_p_own_sign"] > 0.5).float()).sum(dim=1).clamp(min=1.0)
        open_sm0 = torch.exp(-bt["glob"][:, 0] * 6.0)
        eff_ltgt0 = compute_dynamic_legal_targets(
            bt["planet_mask"], bt["sel_mask"], bt["raw_ships"], used_tgt0, used_fl0, bt["ftgt"], mp
        )
        step_sum0 = _make_ar_step_summary(
            bt["raw_ships"], bt["raw_p_own_sign"], init_sh0, comm0, eff_ltgt0, open_sm0, mp
        )
        h_cls0 = net.make_step_cls(h_cls, 0, step_sum0)
        g_logit0, tgt_l0 = net.decode_gate_and_target(
            h_cls0, h_ent, bt["planet_mask"], eff_ltgt0, 0, committed_to_tgt=comm0, used_tgt=used_tgt0
        )
        gate_p0 = torch.sigmoid(g_logit0.float() + self.gate_bias).cpu().numpy()
        tgt_l0_np = tgt_l0.float().cpu().numpy()
        ltgt0_np = eff_ltgt0.cpu().numpy()

        branch_rows: List[int] = []
        forced_tgts: List[int] = []
        branch_ts: List[float] = []
        row_to_bidx: List[int] = [-1] * M
        for r in range(M):
            if float(gate_p0[r]) >= self.gate_threshold and bool(ltgt0_np[r].any()):
                leg = np.flatnonzero(ltgt0_np[r])
                t_best = int(leg[int(np.argmax(tgt_l0_np[r, leg]))])
                row_to_bidx[r] = len(branch_rows)
                branch_rows.append(r)
                forced_tgts.append(t_best)
                branch_ts.append(ts[r % B])

        decoded: List[_Action] = []
        if branch_rows:
            h_own = net.sel_own_proj(h_ent)
            decoded = self._decode_batched_branches(
                net, obs, bt, tok8, h_cls, h_ent, h_own, h_cls0, branch_rows, forced_tgts, branch_ts, mp
            )
        my_acts = [decoded[row_to_bidx[i]] if row_to_bidx[i] >= 0 else self._hold(mp) for i in range(B)]
        op_acts = [decoded[row_to_bidx[B + i]] if row_to_bidx[B + i] >= 0 else self._hold(mp) for i in range(B)]
        return vals, my_acts, op_acts

    def _step_handles_inplace(
        self, hs: List[FastGalconCppSim], my_acts: List[_Action], op_acts: List[_Action],
        mp: int, player: int, step: int,
    ) -> None:
        """Apply simultaneous macro actions in-place on live handles and advance ``step`` ticks in C++."""
        n = len(hs)
        if n == 0:
            return
        km, mf = GEN8_MAX_SUBORDERS, GEN8_MAX_FLEETS
        mt = mp + mf
        ptrs = (ctypes.c_void_p * n)(*[h._require_handle() for h in hs])
        arr = {s: (np.full((n, km), -1, np.int32), np.full((n, km), 9, np.int32), np.zeros((n, km, mt), np.uint8),
                   np.zeros((n, mf), np.int32), np.zeros(n, np.int32)) for s in (1, 2)}
        for i in range(n):
            for seat, act in ((player, my_acts[i]), (3 - player, op_acts[i])):
                t, p, s, f, c = arr[seat]
                t[i], p[i], s[i], f[i], c[i] = act.tgt, act.pct, act.sel, act.fids, act.fcnt
        outs = [np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.float64),
                np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)]
        (t1, p1, s1, f1, c1), (t2, p2, s2, f2, c2) = arr[1], arr[2]
        _LIB.sim_batch_step_gen8(
            0, n, ctypes.addressof(ptrs), mp, mf, km,
            t1.ctypes.data, p1.ctypes.data, s1.ctypes.data, f1.ctypes.data, c1.ctypes.data,
            t2.ctypes.data, p2.ctypes.data, s2.ctypes.data, f2.ctypes.data, c2.ctypes.data,
            *[o.ctypes.data for o in outs],
        )
        if step > 1:
            for h in hs:
                h.step_n_ticks(step - 1)

    @torch.no_grad()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        early, ctx = self._search_root(sim, player)
        if ctx is None:
            return early if early is not None else []
        if not (HAS_FAST_SIM_CPP and _LIB is not None and FastGalconCppSim.can_represent(sim)):
            return GalconGen8SearchAgent.act(self, sim, player)

        match_t: float = ctx["match_t"]
        enc: EncodedGen7State = ctx["enc"]
        mx, my = bool(ctx["mx"]), bool(ctx["my"])
        ar_orders: List[Order] = ctx["ar_orders"]
        ordered: List[Tuple[List[Order], float]] = ctx["ordered"]
        opp_orders: List[Order] = ctx["opp_orders"]
        opp = 3 - player
        mp = max(1, len(enc.planet_ids))
        net = ctx["net"]
        if self.root_pct_variants and (self.root_pct_max_planets == 0 or mp <= self.root_pct_max_planets):
            ordered, _ = self._augment_root_candidates(sim, enc, ordered, ctx.get("ar_subs"), mp)

        # Stage 1: exact Search v3 1-ply screen over all root candidates
        horizon1 = self.rollout_horizon_open if match_t < self.opening_swap_t else self.rollout_horizon_mid
        v1_by_ci = self._eval_candidates_batch(
            sim, player, enc, mx, my, ordered, opp_orders, horizon1, opp_enc=ctx.get("opp_enc")
        )
        s1_by_ci = {ci: v1_by_ci[ci] + self.prior_weight * ordered[ci][1] for ci in range(len(ordered))}
        ranked = sorted(range(len(ordered)), key=lambda ci: -s1_by_ci[ci])
        v1_vals = [v1_by_ci[ci] for ci in range(len(ordered))]
        if min(v1_vals) > self.decided_value or max(v1_vals) < -self.decided_value:
            self.last_stats = {"mode": "beam", "stage2": False, "pick": 0, "best_val": float(v1_by_ci[0])}
            return ar_orders
        if ranked[0] == 0 and len(ranked) >= 2 and (s1_by_ci[0] - s1_by_ci[ranked[1]]) >= self.early_stop_margin:
            self.last_stats = {"mode": "beam", "stage2": False, "pick": 0, "best_val": float(v1_by_ci[0])}
            return ar_orders

        # Select top-K beam candidates (always retaining slot 0 = ar_orders)
        beam_cis: List[int] = [0]
        for ci in ranked:
            if ci not in beam_cis:
                beam_cis.append(ci)
            if len(beam_cis) >= self.beam_k:
                break

        # Build symmetric opponent root replies (1 or 2 when uncertain)
        op_acts, op_P = self._build_root_opp_actions(sim, ctx, mp)
        op_acts = op_acts[: self.root_op_k]
        op_P = op_P[: len(op_acts)]
        op_P = op_P / max(1e-12, float(op_P.sum()))

        mirrors = ((mx, my), self._get_mirror(sim, opp))
        tail = self.tail_ticks or (board_step_ticks(sim.width, sim.height, sim.fleet_speed, sim.tick_dt) + 2)
        schedule = list(self.react_steps) + [tail]
        dt = float(sim.tick_dt)

        # Stage 2: matched-horizon reactive rollout over all (beam_ci, opp_b) pairs
        my_acts_beam = [self._orders_to_action(enc, ordered[ci][0], mp) for ci in beam_cis]
        K, O = len(beam_cis), len(op_acts)
        B = K * O
        root_h = FastGalconCppSim.from_sim(sim)
        handles: List[FastGalconCppSim] = []
        try:
            handles = [root_h.clone() for _ in range(B)]
            cur_my = [my_acts_beam[ci_idx] for ci_idx in range(K) for _ in range(O)]
            cur_op = [op_acts[b_idx] for _ in range(K) for b_idx in range(O)]
            cur_t = [match_t] * B
            done_flags = [False] * B
            active_cands = list(range(K))
            term_vals = [0.0] * B
            traj_vals: List[List[float]] = [[] for _ in range(B)]

            def _cand_agg(ci_idx: int) -> float:
                opp_vs: List[float] = []
                for b_idx in range(O):
                    idx_b = ci_idx * O + b_idx
                    tr = traj_vals[idx_b]
                    v_fin = tr[-1]
                    if (not done_flags[idx_b]) and len(tr) > 1 and self.mid_weight > 0.0:
                        v_mid = float(sum(tr[:-1]) / len(tr[:-1]))
                        v_path = (1.0 - self.mid_weight) * v_fin + self.mid_weight * v_mid
                    else:
                        v_path = v_fin
                    opp_vs.append(v_path)
                if O == 1:
                    v_cand = opp_vs[0]
                else:
                    v_exp = float(sum(float(op_P[b]) * opp_vs[b] for b in range(O)))
                    v_min = float(min(opp_vs))
                    v_cand = (1.0 - self.opp_worst_weight) * v_exp + self.opp_worst_weight * v_min
                return v_cand + self.prior_weight * ordered[beam_cis[ci_idx]][1]

            for s_idx, step in enumerate(schedule):
                is_last = s_idx == len(schedule) - 1
                active_beams = [ci_idx * O + b_idx for ci_idx in active_cands for b_idx in range(O)]
                live_idxs = [i for i in active_beams if not done_flags[i]]
                if live_idxs:
                    live_hs = [handles[i] for i in live_idxs]
                    self._step_handles_inplace(
                        live_hs, [cur_my[i] for i in live_idxs], [cur_op[i] for i in live_idxs], mp, player, step
                    )
                    for i in live_idxs:
                        cur_t[i] += step * dt
                        _tk, dn, win = self._read_meta(handles[i])
                        if dn:
                            done_flags[i] = True
                            term_vals[i] = 2.0 if win == player else (0.0 if win == 0 else -2.0)

                eval_idxs = [i for i in active_beams if not done_flags[i]]
                if eval_idxs:
                    vals, next_my, next_op = self._rollout_step_policy(
                        [handles[i] for i in eval_idxs],
                        [cur_t[i] for i in eval_idxs],
                        player, mirrors, mp, enc.map_diag, enc.fleet_speed, net,
                        need_actions=not is_last,
                    )
                    for j, i in enumerate(eval_idxs):
                        traj_vals[i].append(vals[j])
                        if not is_last:
                            cur_my[i] = next_my[j]
                            cur_op[i] = next_op[j]
                for i in active_beams:
                    if done_flags[i]:
                        traj_vals[i].append(term_vals[i])

                # Optional progressive pruning after ply `prune_after` (always retains slot 0 = ar_orders)
                if (
                    not is_last
                    and self.prune_after > 0
                    and (s_idx + 1) == self.prune_after
                    and len(active_cands) > self.prune_k
                ):
                    ranked_c = sorted(active_cands, key=lambda c_i: -_cand_agg(c_i))
                    kept = [0]
                    for c_i in ranked_c:
                        if c_i not in kept:
                            kept.append(c_i)
                        if len(kept) >= self.prune_k:
                            break
                    active_cands = kept

            # Aggregate matched-horizon trajectory + symmetric opponent reply distribution over finalists
            scores_map = {c_i: _cand_agg(c_i) for c_i in active_cands}
            best_c = max(active_cands, key=lambda c_i: scores_map[c_i])
            pick_c = best_c if (best_c != 0 and (scores_map[best_c] - scores_map[0]) >= self.override_margin) else 0
            pick_ci = beam_cis[pick_c] if pick_c != 0 else 0
            self.last_stats = {
                "mode": "beam", "stage2": True, "beam_k": K, "finalists": len(active_cands),
                "root_op_acts": O, "horizon_ticks": sum(schedule), "pick": pick_ci,
                "best_val": float(scores_map[pick_c]),
                "scores": [scores_map.get(i, float("-inf")) for i in range(K)],
            }
            return ordered[pick_ci][0] if pick_ci != 0 else ar_orders
        finally:
            root_h.close()
            for h in handles:
                h.close()


__all__ = ["GalconGen8MCTSAgent", "GalconGen8BeamSearchAgent", "board_step_ticks"]
