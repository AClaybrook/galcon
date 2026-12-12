"""Search v4: board-size-aware batched PUCT over Gen 8 macro actions.

Each tree edge is a joint action: one of our macro candidates and one opponent reply, applied
together and followed by ``step_ticks`` ticks in the C++ sim. Every node holds a native
``SimState`` handle, so the tree never round-trips through Python ``GalconSim``.

- Root: our candidates are Search v3's deduplicated set (policy, HOLD, top-k alternatives,
  no-redirect, tactical redirect, tick-0 split), with priors from their relative log-probs.
- Interior nodes: the greedy policy move (``interior_hold=True`` adds HOLD, prior from the gate
  probability). Averaging exploratory HOLD lines into the root Q cost strength in head-to-heads.
- Opponent: ``opp_mode="argmax"`` plays the greedy policy reply at every node;
  ``"decoupled"`` keeps {policy, HOLD} for the opponent with its own PUCT statistics
  (decoupled simultaneous-move UCT).
- Leaves are scored like v3 (value head blended with the C++ heuristic, terminals at +/-2) and
  expanded ``leaf_batch`` at a time: one batched encode, value and greedy AR decode for both
  seats of every new leaf.
- ``step_ticks`` defaults to the board's fleet crossing time: 4 ticks on 16p, 5 on 20p, 6 on 26p.

The policy move is kept unless the searched alternative beats it by ``override_margin``.
Boards with more than ``v3_above_planets`` planets (default 20) use Search v3 unchanged: v4 showed
no lift over v3 on 26p in head-to-heads, and a lift on 16p and 20p.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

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


class _Action:
    """One player's macro action in slot form: ``k_max`` sub-orders over ``mp + mf`` tokens."""

    __slots__ = ("tgt", "pct", "sel", "fids", "fcnt")

    def __init__(self, km: int, mt: int, mf: int) -> None:
        self.tgt = np.full(km, -1, dtype=np.int32)
        self.pct = np.full(km, 9, dtype=np.int32)
        self.sel = np.zeros((km, mt), dtype=np.uint8)
        self.fids = np.zeros(mf, dtype=np.int32)
        self.fcnt = 0

    @property
    def is_hold(self) -> bool:
        return not bool((self.tgt >= 0).any())


class _Node:
    __slots__ = (
        "h", "depth", "t", "terminal", "value",
        "my_acts", "my_P", "my_N", "my_W", "my_pend",
        "op_acts", "op_P", "op_N", "op_W", "op_pend",
        "N", "children",
    )

    def __init__(self, h: Optional[FastGalconCppSim], depth: int, t: float) -> None:
        self.h = h
        self.depth = depth
        self.t = t
        self.terminal = False
        self.value = 0.0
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

    @property
    def expandable(self) -> bool:
        return not self.terminal and len(self.my_acts) > 0

    def close(self) -> None:
        stack = [self]
        while stack:
            n = stack.pop()
            if n.h is not None:
                n.h.close()
                n.h = None
            stack.extend(n.children.values())


class GalconGen8MCTSAgent(GalconGen8SearchAgent):
    """Search v4: batched PUCT / decoupled SM-MCTS over Gen 8 macro actions."""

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
        prior_temp: float = 1.0,
        interior_hold: bool = False,
        v3_above_planets: int = 20,
        **kwargs: Any,
    ) -> None:
        super().__init__(checkpoint_path, **kwargs)
        if opp_mode not in ("argmax", "decoupled"):
            raise ValueError(f"opp_mode must be 'argmax' or 'decoupled', got {opp_mode!r}")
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
        self.prior_temp = max(1e-3, float(prior_temp))
        self.interior_hold = bool(interior_hold)
        self.v3_above_planets = int(v3_above_planets)
        self.last_stats: Dict[str, Any] = {}
        self._meta = (ctypes.c_int32 * 7)()

    # ------------------------------------------------------------------ helpers

    def _orders_to_action(self, enc: EncodedGen7State, ords: Sequence[Order], mp: int) -> _Action:
        km, mf = GEN8_MAX_SUBORDERS, GEN8_MAX_FLEETS
        a = _Action(km, mp + mf, mf)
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
        return _Action(GEN8_MAX_SUBORDERS, mp + GEN8_MAX_FLEETS, GEN8_MAX_FLEETS)

    def _read_meta(self, h: FastGalconCppSim) -> Tuple[int, bool, int]:
        _LIB.sim_get_meta(h._require_handle(), ctypes.addressof(self._meta))
        return int(self._meta[0]), bool(self._meta[1]), int(self._meta[2])

    def _step_children(self, parents: List[_Node], pairs: List[Tuple[int, int]], mp: int, player: int, step: int) -> List[FastGalconCppSim]:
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

    def _extract(self, hs: List[FastGalconCppSim], players: List[int], mirrors: List[Tuple[bool, bool]], mp: int,
                 map_diag: float, fleet_speed: float) -> Dict[str, Any]:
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

    def _leaf_values(self, obs: Dict[str, Any], rows: np.ndarray) -> np.ndarray:
        from galcon.gen8_train import _obs_slice_to_tensors

        bt = _obs_slice_to_tensors(obs, rows, self.device)
        tok8, glob8, pair = augment_gen8_batch(
            bt["tok"], bt["coords"], bt["ftgt"], bt["glob"], bt["tok_mask"], bt["planet_mask"],
            bt["raw_ships"], bt["raw_x"], bt["raw_y"], bt["raw_p_rad"], bt["raw_p_ships"],
            bt["raw_p_own_sign"], bt["map_diag"], bt["fleet_speed"],
        )
        h_cls, h_ent = self.main_model.encode(tok8, pair, glob8, bt["tok_mask"])
        return self.main_model.decode_value_only(h_cls, h_ent, bt["tok_mask"], wdl_temp=self.wdl_temp).float().cpu().numpy()

    def _policy_actions(self, net: GalconGen8Transformer, obs: Dict[str, Any], rows: np.ndarray, mp: int) -> Tuple[List[_Action], np.ndarray, Optional[np.ndarray]]:
        """Greedy AR action and gate probability per row (one batched decode); values when ``net`` is the value net."""
        from galcon.gen8_train import _batched_gen8_act

        need_val = net is self.main_model and self.wdl_temp == 1.0
        out = _batched_gen8_act(
            net, obs, rows, self.device, mp, greedy=True, need_value=need_val,
            k_max_open=self.opening_k_max, k_max_mid=self.midgame_k_max,
        )
        km, mf = GEN8_MAX_SUBORDERS, GEN8_MAX_FLEETS
        cur_t = int(obs["cur_t"])
        acts: List[_Action] = []
        kb = out["k_tgt"].shape[1]
        for j, r in enumerate(rows):
            a = _Action(km, mp + mf, mf)
            a.tgt[:kb] = out["k_tgt"][j]
            a.pct[:kb] = out["k_pct"][j]
            a.sel[:kb, :cur_t] = out["k_sel"][j]
            fc = int(obs["f_cnts"][r])
            a.fids[:fc] = obs["f_ids"][r, :fc]
            a.fcnt = fc
            acts.append(a)
        return acts, out["gate0_prob"].astype(np.float64), (out["val"] if need_val else None)

    def _expand_leaves(self, leaves: List[_Node], player: int, mirrors: Tuple[Tuple[bool, bool], Tuple[bool, bool]],
                       mp: int, map_diag: float, fleet_speed: float, net: GalconGen8Transformer) -> None:
        """Score new leaves and give them interior action sets, in one batched pass for both seats."""
        opp = 3 - player
        live: List[_Node] = []
        for nd in leaves:
            _tick, done, winner = self._read_meta(nd.h)
            if done:
                nd.terminal = True
                nd.value = 2.0 if winner == player else (0.0 if winner == 0 else -2.0)
            else:
                live.append(nd)
        if not live:
            return
        L = len(live)
        hs = [nd.h for nd in live] * 2
        obs = self._extract(hs, [player] * L + [opp] * L, [mirrors[0]] * L + [mirrors[1]] * L, mp, map_diag, fleet_speed)
        my_rows = np.arange(L)
        acts, gate_p, vals = self._policy_actions(net, obs, np.arange(2 * L), mp)
        if vals is None:
            v_my = self._leaf_values(obs, my_rows)
        else:
            v_my = vals[:L]
        for i, nd in enumerate(live):
            vw = self.val_weight_open if nd.t < GEN8_OPENING_SWAP_T else self.val_weight
            heur = nd.h.evaluate_heuristic(player, self.heur_horizon)
            nd.value = vw * float(v_my[i]) + (1.0 - vw) * float(heur)
            if nd.depth >= self.max_depth:
                continue
            my_ar, g = acts[i], float(gate_p[i])
            if my_ar.is_hold or not self.interior_hold:
                my_acts, my_P = [my_ar], [1.0]
            else:
                my_acts, my_P = [my_ar, self._hold(mp)], [g, 1.0 - g]
            op_ar, go = acts[L + i], float(gate_p[L + i])
            if self.opp_mode == "argmax" or op_ar.is_hold:
                op_acts, op_P = [op_ar], [1.0]
            else:
                op_acts, op_P = [op_ar, self._hold(mp)], [go, 1.0 - go]
            nd.set_actions(my_acts, my_P, op_acts, op_P)

    def _select(self, node: _Node) -> Tuple[int, int]:
        sq = math.sqrt(max(1, node.N))
        n_eff = node.my_N + node.my_pend
        q = np.where(n_eff > 0, (node.my_W - self.virtual_loss * node.my_pend) / np.maximum(n_eff, 1), node.value)
        a = int(np.argmax(q + self.c_puct * node.my_P * sq / (1.0 + n_eff)))
        if len(node.op_acts) == 1:
            return a, 0
        o_eff = node.op_N + node.op_pend
        qo = np.where(o_eff > 0, (-node.op_W - self.virtual_loss * node.op_pend) / np.maximum(o_eff, 1), -node.value)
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

    # ------------------------------------------------------------------ act

    @torch.inference_mode()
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

        my_acts = [self._orders_to_action(enc, o, mp) for o, _ in ordered]
        rel = np.asarray([lp for _, lp in ordered], dtype=np.float64) / self.prior_temp
        my_P = np.exp(rel - rel.max())
        my_P /= my_P.sum()

        opp_enc: Optional[EncodedGen7State] = ctx["opp_enc"]
        if opp_enc is not None and ctx["opp_orders"]:
            op_ar = self._orders_to_action(opp_enc, ctx["opp_orders"], mp)
        else:
            op_ar = self._hold(mp)
        if self.opp_mode == "decoupled" and not op_ar.is_hold:
            g = float(torch.sigmoid(ctx["opp_gate0_l"][0]).item()) if ctx.get("opp_gate0_l") is not None else 0.5
            op_acts, op_P = [op_ar, self._hold(mp)], [g, 1.0 - g]
        else:
            op_acts, op_P = [op_ar], [1.0]

        root = _Node(FastGalconCppSim.from_sim(sim), 0, ctx["match_t"])
        root.set_actions(my_acts, my_P, op_acts, op_P)
        net = ctx["net"]
        try:
            # Batch 1: every root candidate against the opponent's policy reply (v3's 1-ply set).
            pairs = [(a, 0) for a in range(len(my_acts))]
            kids = self._new_children(root, pairs, mp, player, step, dt_step)
            self._expand_leaves(kids, player, mirrors, mp, enc.map_diag, enc.fleet_speed, net)
            for (a, b), kid in zip(pairs, kids):
                self._backup([(root, a, b)], kid.value)
            done = len(pairs)
            n_batches = 1
            while done < self.sims and not self._should_stop(root):
                paths: List[List[Tuple[_Node, int, int]]] = []
                new_leaves: List[_Node] = []
                known: List[Tuple[List[Tuple[_Node, int, int]], float]] = []
                pending: set = set()
                for _ in range(min(self.leaf_batch, self.sims - done)):
                    path: List[Tuple[_Node, int, int]] = []
                    nd = root
                    collided = False
                    while True:
                        a, b = self._select(nd)
                        path.append((nd, a, b))
                        child = nd.children.get((a, b))
                        if child is None:
                            child = self._new_children(nd, [(a, b)], mp, player, step, dt_step)[0]
                            new_leaves.append(child)
                            pending.add(id(child))
                            paths.append(path)
                            break
                        if id(child) in pending:
                            collided = True
                            break
                        if not child.expandable:
                            known.append((path, child.value))
                            break
                        nd = child
                    if collided:
                        break
                    self._mark(path, +1)
                    done += 1
                if not new_leaves and not known:
                    break
                self._expand_leaves(new_leaves, player, mirrors, mp, enc.map_diag, enc.fleet_speed, net)
                for path, leaf in zip(paths, new_leaves):
                    self._mark(path, -1)
                    self._backup(path, leaf.value)
                for path, v in known:
                    self._mark(path, -1)
                    self._backup(path, v)
                n_batches += 1

            q = np.where(root.my_N > 0, root.my_W / np.maximum(root.my_N, 1), -np.inf)
            best = int(np.lexsort((q, root.my_N))[-1])
            pick = 0
            if best != 0 and q[best] - q[0] >= self.override_margin:
                pick = best
            self.last_stats = {
                "sims": done, "batches": n_batches, "step_ticks": step, "pick": pick, "best": best,
                "q": q.tolist(), "n": root.my_N.tolist(),
            }
            return ordered[pick][0] if pick != 0 else ar_orders
        finally:
            root.close()

    def _new_children(self, parent: _Node, pairs: List[Tuple[int, int]], mp: int, player: int, step: int, dt_step: float) -> List[_Node]:
        hs = self._step_children([parent] * len(pairs), pairs, mp, player, step)
        kids = []
        for (a, b), h in zip(pairs, hs):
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


__all__ = ["GalconGen8MCTSAgent", "board_step_ticks"]
