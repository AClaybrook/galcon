"""Gen 7 High-Throughput GPU-Batched PFSP Pure Self-Play League Trainer.

Architecture & Training Principles (Zero ``wafflenn`` Distillation):
- **Lockstep Vectorized C++17 Envs + Batched ``bf16`` GPU Rollouts:**
  Steps ``B = 128..256`` simultaneous games in parallel via ``Gen7VecEnv`` (native C++17
  ``SimBatchPool`` + zero-copy feature extraction) and runs ALL learner seats plus grouped PFSP
  opponent snapshots in large GPU batches — 20-50x higher game throughput than Gen 6.5.
- **Persistent PFSP (Prioritized Fictitious Self-Play) League:**
  Mixes live self-play (both seats training on the same batch), PFSP-weighted historical
  snapshots (``p_k ~ (1 - wr_k)^2 + 0.05``), and optional algorithmic sparring anchors
  (``waffleopt``, ``waffle``, ``sparkyn``, ``counter``, ``hivemind`` — strictly zero ``wafflenn``
  imitation or training).
- **Un-leashed On-Policy Factored PPO + Policy-Invariant PBRS:**
  Standard PPO-Clip (``clip_eps=0.2``) with within-iteration approx-KL early stopping and
  annealed entropy bonus — NO static ``waffleopt`` KL anchor straitjacket and NO passive hold or
  redirect thresholds. Uses exact policy-invariant Potential-Based Reward Shaping
  (``gamma * phi_next - phi_prev``) plus dual GAE-MSE + WDL-CE value supervision.
- **Stage 2 Dedicated Opening Specialist (``t < 10.0s``):**
  Freezes mature ``main_model`` for ``t >= 10.0s`` and trains ``opening_model`` at full LR on
  ticks ``0..39`` using exact playouts to completion + ``main_model`` value baseline.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import multiprocessing
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from galcon.gen6_train import DEFAULT_ARENA_ROOT, _amp_ctx, _load_sparring_bot, _mp_context_for_workers, _resolve_device
from galcon.gen7_model import (
    GEN7_GLOB_DIM,
    GEN7_MAX_FLEETS,
    GEN7_OPENING_SWAP_T,
    GEN7_SEL_EXTRA_DIM,
    GEN7_TOKEN_DIM,
    GalconGen7Agent,
    GalconGen7Transformer,
    build_galcon_gen7_transformer,
    compute_gen7_sel_extra,
    compute_gen7_sel_extra_batch,
    decode_gen7_orders,
    extract_gen7_state,
    load_gen7_bundle,
    margin_target_select,
    save_gen7_checkpoint,
)
from galcon.gen7_vec_env import EnvSpec, Gen7VecEnv, gen7_potential, make_env_spec
from galcon.sim import GalconSim, Order, RedirOrder, SendOrder, generate_galcon_map

# Fast classic algorithmic sparring anchors (zero external NN / zero wafflenn!)
GEN7_ALGORITHMIC_ANCHORS: Tuple[str, ...] = (
    "arena:waffleopt",
    "arena:waffle",
    "arena:sparkyn",
    "arena:hivemind",
)

# Our own high-tier previous champions (auto-enabled when checkpoints/galcon_gen6_pure.pt exists;
# 100% our own models, zero external NN / zero wafflenn!)
GEN7_OWN_MODEL_ANCHORS: Tuple[str, ...] = (
    "ours:gen6_pure",    # 1679.1 s26 / 1214.0 s16 (~6-11 ms/t)
    "ours:gen6_search",  # 1822.0 s26 (~17 ms/t Xeon C++ 1-ply lookahead)
)

# Relative per-episode wall-clock cost weights for LPT worker bin-packing
_ANCHOR_COST_WEIGHTS: Dict[str, float] = {
    "ours:gen6_search": 4.0,
    "arena:hivemind": 2.0,
    "ours:gen6_pure": 1.6,
}


def _resolve_gen7_anchors(
    arena_root: Path = DEFAULT_ARENA_ROOT,
    *,
    include_own_models: bool = True,
    repo_root: Optional[Path] = None,
) -> Tuple[str, ...]:
    """Return active Gen 7 sparring anchors (strictly zero wafflenn / external NNs)."""
    anchors: List[str] = []
    if arena_root.is_dir():
        anchors.extend(GEN7_ALGORITHMIC_ANCHORS)
    if include_own_models:
        root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
        if (root / "checkpoints" / "galcon_gen6_pure.pt").is_file():
            anchors.extend(GEN7_OWN_MODEL_ANCHORS)
    for a in anchors:
        if "wafflenn" in a.lower():
            raise RuntimeError(f"External NN {a!r} is strictly forbidden in Gen 7 sparring anchors.")
    return tuple(anchors)


def _pack_anchor_chunks(episodes: Sequence[Dict[str, Any]], num_workers: int) -> List[List[Dict[str, Any]]]:
    """Greedy LPT bin-packing so slow anchor bots get dedicated 1-game CPU workers."""
    if not episodes:
        return []
    n_bins = max(1, min(int(num_workers), len(episodes)))

    def _ep_cost(ep: Dict[str, Any]) -> float:
        base = float(_ANCHOR_COST_WEIGHTS.get(str(ep.get("opp_spec", "")), 0.6))
        return base * (0.75 if int(ep.get("num_planets", 26)) <= 16 else 1.0)

    ordered = sorted(episodes, key=_ep_cost, reverse=True)
    bins: List[List[Dict[str, Any]]] = [[] for _ in range(n_bins)]
    loads: List[float] = [0.0] * n_bins
    for ep in ordered:
        b = min(range(n_bins), key=lambda idx: (loads[idx], len(bins[idx]), idx))
        bins[b].append(ep)
        loads[b] += _ep_cost(ep)
    return [ch for ch in bins if ch]


# ---------------------------------------------------------------------------
# Persistent PFSP Snapshot League Manager
# ---------------------------------------------------------------------------


class PFSPPool:
    """Rolling Prioritized Fictitious Self-Play league persisted across sessions."""

    def __init__(
        self,
        league_dir: str | Path,
        *,
        max_pool_size: int = 24,
        pfsp_power: float = 2.0,
        min_weight: float = 0.05,
    ) -> None:
        self.league_dir = Path(league_dir)
        self.snaps_dir = self.league_dir / "snaps"
        self.state_path = self.league_dir / "league_state.json"
        self.max_pool_size = max(2, int(max_pool_size))
        self.pfsp_power = float(pfsp_power)
        self.min_weight = float(min_weight)
        self.snaps_dir.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict[str, Any]] = []
        self.next_snap_id: int = 1
        self.load()

    def load(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            blob = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.next_snap_id = int(blob.get("next_snap_id", 1))
            kept: List[Dict[str, Any]] = []
            for e in blob.get("entries", []):
                p = Path(e["path"])
                if not p.is_file():
                    # Try relative to snaps_dir for cross-machine portability
                    p_rel = self.snaps_dir / p.name
                    if p_rel.is_file():
                        e = dict(e)
                        e["path"] = str(p_rel)
                        kept.append(e)
                else:
                    kept.append(dict(e))
            self.entries = kept
        except Exception:
            self.entries = []

    def save(self) -> None:
        self.league_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "next_snap_id": self.next_snap_id,
            "entries": self.entries,
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def __len__(self) -> int:
        return len(self.entries)

    def add_snapshot(
        self,
        main_model: GalconGen7Transformer,
        *,
        opening_model: Optional[GalconGen7Transformer] = None,
        iter_idx: int = 0,
        total_games: int = 0,
        pinned: bool = False,
        tag: str = "",
    ) -> Dict[str, Any]:
        sid = self.next_snap_id
        self.next_snap_id += 1
        p = self.snaps_dir / f"snap_{sid:05d}.pt"
        save_gen7_checkpoint(
            p,
            main_model,
            opening_model=opening_model,
            meta={"snap_id": sid, "iter": int(iter_idx), "total_games": int(total_games), "tag": tag},
            fp16=True,
        )
        entry = {
            "id": sid,
            "path": str(p),
            "iter": int(iter_idx),
            "total_games": int(total_games),
            "wr_ema": 0.50,
            "games": 0,
            "pinned": bool(pinned),
            "tag": tag,
        }
        self.entries.append(entry)
        self._prune_if_needed()
        self.save()
        return entry

    def _prune_if_needed(self) -> None:
        while len(self.entries) > self.max_pool_size:
            unpinned = [i for i, e in enumerate(self.entries) if not e.get("pinned", False)]
            if not unpinned:
                unpinned = list(range(len(self.entries) - 1))
            if not unpinned:
                break
            # Evict the easiest (highest learner WR) among the older half of unpinned snapshots
            half = max(1, len(unpinned) // 2)
            cand_idxs = unpinned[:half]
            drop_i = max(cand_idxs, key=lambda idx: (float(self.entries[idx].get("wr_ema", 0.5)), -int(self.entries[idx]["id"])))
            dropped = self.entries.pop(drop_i)
            try:
                Path(dropped["path"]).unlink(missing_ok=True)
            except OSError:
                pass

    def sample_opponents(self, k: int, rng: random.Random) -> List[Dict[str, Any]]:
        """Sample up to ``k`` distinct league snapshots via PFSP ``w_i ~ (1 - wr_i)^p + eps``."""
        if not self.entries or k <= 0:
            return []
        pool = list(self.entries)
        chosen: List[Dict[str, Any]] = []
        n_pick = min(int(k), len(pool))
        for _ in range(n_pick):
            weights = [
                max(0.0, 1.0 - float(e.get("wr_ema", 0.5))) ** self.pfsp_power + self.min_weight
                for e in pool
            ]
            tot = sum(weights)
            r = rng.random() * tot
            acc = 0.0
            pick_idx = len(pool) - 1
            for idx, w in enumerate(weights):
                acc += w
                if r <= acc:
                    pick_idx = idx
                    break
            chosen.append(pool.pop(pick_idx))
        return chosen

    def update_wr(self, snap_id: int, wins: int, draws: int, losses: int, *, ema_alpha: float = 0.25) -> None:
        tot = wins + draws + losses
        if tot <= 0:
            return
        batch_wr = (float(wins) + 0.5 * float(draws)) / float(tot)
        for e in self.entries:
            if int(e["id"]) == int(snap_id):
                prev_g = int(e.get("games", 0))
                if prev_g == 0:
                    e["wr_ema"] = round(batch_wr, 4)
                else:
                    e["wr_ema"] = round((1.0 - ema_alpha) * float(e["wr_ema"]) + ema_alpha * batch_wr, 4)
                e["games"] = prev_g + tot
                break

    def summary_str(self) -> str:
        if not self.entries:
            return "pool=0"
        wrs = [float(e["wr_ema"]) for e in self.entries]
        return f"pool={len(self.entries)} wr=[{min(wrs)*100:.0f}%..{max(wrs)*100:.0f}%]"


# ---------------------------------------------------------------------------
# Batched GPU Policy Execution
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _batched_gen7_act(
    model: GalconGen7Transformer,
    obs: Dict[str, np.ndarray],
    row_indices: np.ndarray,
    device: torch.device,
    max_p: int,
    *,
    temperature: float = 1.0,
    greedy: bool = False,
    margin_hold: bool = True,
    need_value: bool = True,
    value_model: Optional[GalconGen7Transformer] = None,
) -> Dict[str, np.ndarray]:
    """Run one batched GPU/CPU forward pass for ``M = len(row_indices)`` agent seats.

    Returns NumPy arrays of length ``M`` containing sampled/greedy actions, exact on-policy
    log-probs, computed ``sel_extra`` & ``legal_sel``, and scalar values.
    """
    M = int(len(row_indices))
    cur_t = int(obs["cur_t"])
    if M == 0:
        return {
            "act_idx": np.zeros(0, dtype=np.int32),
            "tgt_slot": np.full(0, -1, dtype=np.int32),
            "pct_bucket": np.full(0, 9, dtype=np.int32),
            "has_pct": np.zeros(0, dtype=np.uint8),
            "sel_bits": np.zeros((0, cur_t), dtype=np.uint8),
            "sel_ex": np.zeros((0, cur_t, GEN7_SEL_EXTRA_DIM), dtype=np.float16),
            "legal_sel": np.zeros((0, cur_t), dtype=np.uint8),
            "lp_act": np.zeros(0, dtype=np.float32),
            "lp_pct": np.zeros(0, dtype=np.float32),
            "lp_sel": np.zeros((0, cur_t), dtype=np.float16),
            "val": np.zeros(0, dtype=np.float32),
            "has_policy": np.zeros(0, dtype=np.uint8),
        }

    non_block = device.type == "cuda"
    idx = row_indices
    tok_t = torch.from_numpy(obs["tok"][idx]).to(device, non_blocking=non_block)
    coords_t = torch.from_numpy(obs["coords"][idx]).to(device, non_blocking=non_block)
    ftgt_t = torch.from_numpy(obs["ftgt"][idx].astype(np.int64)).to(device, non_blocking=non_block)
    glob_t = torch.from_numpy(obs["glob"][idx]).to(device, non_blocking=non_block)
    tmask_t = torch.from_numpy(obs["tok_mask"][idx]).to(device, non_blocking=non_block)
    pmask_t = torch.from_numpy(obs["planet_mask"][idx]).to(device, non_blocking=non_block)
    ltmask_t = torch.from_numpy(obs["legal_tgt"][idx]).to(device, non_blocking=non_block)
    sel_mask_t = torch.from_numpy(obs["sel_mask"][idx]).to(device, non_blocking=non_block)

    has_legal_any = ltmask_t.any(dim=-1)  # (M,)

    with _amp_ctx(device):
        h_cls, h_ent = model.encode(tok_t, coords_t, ftgt_t, glob_t, tmask_t)
        if need_value and value_model is None:
            act_logits, _, val_t = model.decode_target_and_value(
                h_cls, h_ent, tmask_t, pmask_t, legal_target_mask=ltmask_t
            )
        else:
            act_logits = model.decode_target_only(h_cls, h_ent, pmask_t, legal_target_mask=ltmask_t)
            if need_value and value_model is not None:
                vh_cls, vh_ent = value_model.encode(tok_t, coords_t, ftgt_t, glob_t, tmask_t)
                val_t = value_model.decode_value_only(vh_cls, vh_ent, tmask_t)
            else:
                val_t = torch.zeros(M, dtype=torch.float32, device=device)

    act_logits = act_logits.float()
    val_t = val_t.float()

    inv_t = 1.0 / max(0.1, float(temperature))
    if greedy:
        if margin_hold:
            act_idx_t = margin_target_select(act_logits, ltmask_t)
        else:
            act_idx_t = act_logits.argmax(dim=-1)
        act_idx_t = torch.where(has_legal_any, act_idx_t, torch.zeros_like(act_idx_t))
        lp_act_t = torch.zeros(M, dtype=torch.float32, device=device)
    else:
        act_dist = torch.distributions.Categorical(logits=act_logits * inv_t)
        act_idx_t = act_dist.sample()
        act_idx_t = torch.where(has_legal_any, act_idx_t, torch.zeros_like(act_idx_t))
        lp_act_t = torch.where(has_legal_any, act_dist.log_prob(act_idx_t), torch.zeros(M, dtype=torch.float32, device=device))

    pct_b_t = torch.full((M,), 9, dtype=torch.long, device=device)
    has_pct_t = torch.zeros(M, dtype=torch.bool, device=device)
    sel_bits_t = torch.zeros((M, cur_t), dtype=torch.bool, device=device)
    sel_ex_t = torch.zeros((M, cur_t, GEN7_SEL_EXTRA_DIM), dtype=torch.float32, device=device)
    legal_sel_t = torch.zeros((M, cur_t), dtype=torch.bool, device=device)
    lp_pct_t = torch.zeros(M, dtype=torch.float32, device=device)
    lp_sel_t = torch.zeros((M, cur_t), dtype=torch.float32, device=device)

    active_m = act_idx_t > 0
    if bool(active_m.any()):
        a_pos = active_m.nonzero(as_tuple=False).squeeze(-1)
        a_rows = idx[a_pos.cpu().numpy()]
        tslot_a = (act_idx_t[a_pos] - 1).clamp(0, max_p - 1)

        raw_x_a = torch.from_numpy(obs["raw_x"][a_rows]).to(device, non_blocking=non_block)
        raw_y_a = torch.from_numpy(obs["raw_y"][a_rows]).to(device, non_blocking=non_block)
        raw_s_a = torch.from_numpy(obs["raw_ships"][a_rows]).to(device, non_blocking=non_block)
        raw_pr_a = torch.from_numpy(obs["raw_p_rad"][a_rows]).to(device, non_blocking=non_block)
        raw_ps_a = torch.from_numpy(obs["raw_p_ships"][a_rows]).to(device, non_blocking=non_block)
        raw_po_a = torch.from_numpy(obs["raw_p_own_sign"][a_rows]).to(device, non_blocking=non_block)
        diag_a = torch.from_numpy(obs["map_diag"][a_rows]).to(device, non_blocking=non_block)
        spd_a = torch.from_numpy(obs["fleet_speed"][a_rows]).to(device, non_blocking=non_block)

        ex_a, leg_a = compute_gen7_sel_extra_batch(
            tslot_a,
            raw_x_a,
            raw_y_a,
            raw_s_a,
            raw_pr_a,
            raw_ps_a,
            raw_po_a,
            ftgt_t[a_pos],
            sel_mask_t[a_pos],
            tok_t[a_pos, :, 28],
            diag_a,
            spd_a,
            max_p=max_p,
        )

        with _amp_ctx(device):
            pct_l_a, sel_l_a = model.decode_pct_and_sources(h_cls[a_pos], h_ent[a_pos], tslot_a, ex_a, leg_a)
        pct_l_a = pct_l_a.float()
        sel_l_a = sel_l_a.float()

        if greedy:
            pb_a = pct_l_a.argmax(dim=-1)
            sp_a = torch.sigmoid(sel_l_a)
            sb_a = leg_a & (sp_a >= 0.50)
            none_m = ~sb_a.any(dim=-1)
            if bool(none_m.any()):
                masked_sp = torch.where(leg_a, sp_a, torch.full_like(sp_a, -1.0))
                best_val, best_i = masked_sp.max(dim=-1)
                fix_rows = (none_m & (best_val >= 0.25)).nonzero(as_tuple=False).squeeze(-1)
                if fix_rows.numel() > 0:
                    sb_a[fix_rows, best_i[fix_rows]] = True
            hs_a = sb_a[:, :max_p].any(dim=-1)
            lpp_a = torch.zeros_like(pb_a, dtype=torch.float32)
            lps_a = torch.zeros_like(sel_l_a)
        else:
            pct_dist = torch.distributions.Categorical(logits=pct_l_a * inv_t)
            pb_a = pct_dist.sample()
            sel_dist = torch.distributions.Bernoulli(logits=sel_l_a * inv_t)
            sel_samp = sel_dist.sample()
            sb_a = leg_a & (sel_samp > 0.5)
            hs_a = sb_a[:, :max_p].any(dim=-1)
            lpp_a = torch.where(hs_a, pct_dist.log_prob(pb_a), torch.zeros_like(pb_a, dtype=torch.float32))
            lps_a = torch.where(leg_a, sel_dist.log_prob(sel_samp), torch.zeros_like(sel_l_a))

        pct_b_t[a_pos] = pb_a
        has_pct_t[a_pos] = hs_a
        sel_bits_t[a_pos] = sb_a
        sel_ex_t[a_pos] = ex_a
        legal_sel_t[a_pos] = leg_a
        lp_pct_t[a_pos] = lpp_a
        lp_sel_t[a_pos] = lps_a

    act_np = act_idx_t.cpu().numpy().astype(np.int32)
    tgt_np = np.where(act_np > 0, act_np - 1, -1).astype(np.int32)
    return {
        "act_idx": act_np,
        "tgt_slot": tgt_np,
        "pct_bucket": pct_b_t.cpu().numpy().astype(np.int32),
        "has_pct": has_pct_t.cpu().numpy().astype(np.uint8),
        "sel_bits": sel_bits_t.cpu().numpy().astype(np.uint8),
        "sel_ex": sel_ex_t.cpu().numpy().astype(np.float16),
        "legal_sel": legal_sel_t.cpu().numpy().astype(np.uint8),
        "lp_act": lp_act_t.cpu().numpy().astype(np.float32),
        "lp_pct": lp_pct_t.cpu().numpy().astype(np.float32),
        "lp_sel": lp_sel_t.cpu().numpy().astype(np.float16),
        "val": val_t.cpu().numpy().astype(np.float32),
        "has_policy": has_legal_any.cpu().numpy().astype(np.uint8),
    }


@torch.inference_mode()
def _batched_gen7_value(
    model: GalconGen7Transformer,
    obs: Dict[str, np.ndarray],
    row_indices: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    if len(row_indices) == 0:
        return np.zeros(0, dtype=np.float32)
    non_block = device.type == "cuda"
    idx = row_indices
    tok_t = torch.from_numpy(obs["tok"][idx]).to(device, non_blocking=non_block)
    coords_t = torch.from_numpy(obs["coords"][idx]).to(device, non_blocking=non_block)
    ftgt_t = torch.from_numpy(obs["ftgt"][idx].astype(np.int64)).to(device, non_blocking=non_block)
    glob_t = torch.from_numpy(obs["glob"][idx]).to(device, non_blocking=non_block)
    tmask_t = torch.from_numpy(obs["tok_mask"][idx]).to(device, non_blocking=non_block)
    with _amp_ctx(device):
        h_cls, h_ent = model.encode(tok_t, coords_t, ftgt_t, glob_t, tmask_t)
        val_t = model.decode_value_only(h_cls, h_ent, tmask_t)
    return val_t.float().cpu().numpy()


# ---------------------------------------------------------------------------
# Lightweight CPU Algorithmic Anchor Rollout Worker (Zero wafflenn!)
# ---------------------------------------------------------------------------


def _anchor_rollout_worker(task: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect on-policy Gen 7 transitions against strictly algorithmic arena bots."""
    torch.set_num_threads(1)
    arena_root = Path(task["arena_root"])
    main_model, open_model, _, swap_t, _ = load_gen7_bundle(task["ckpt_path"], device="cpu")
    temp = float(task.get("temperature", 1.0))
    gamma = float(task.get("gamma", 0.99))
    lam = float(task.get("gae_lambda", 0.95))
    pbrs_coef = float(task.get("pbrs_coef", 0.25))
    speed_bonus = float(task.get("speed_bonus", 0.05))
    max_p = int(task.get("max_p", 26))

    transitions: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {"games": 0, "wins": 0, "draws": 0, "losses": 0, "sends": 0, "redirs": 0, "by_opp": {}}

    for ep in task["episodes"]:
        opp_spec = str(ep["opp_spec"])
        opp_bot = _load_sparring_bot(opp_spec, arena_root)
        opp_bot.reset()
        seat = int(ep["seat"])
        opp_seat = 2 if seat == 1 else 1

        p_raw = generate_galcon_map(
            seed=int(ep["seed"]),
            num_planets=int(ep["num_planets"]),
            width=float(ep["width"]),
            height=float(ep["height"]),
            symmetric=True,
        )
        sim = GalconSim(
            p_raw,
            [],
            width=float(ep["width"]),
            height=float(ep["height"]),
            max_ticks=int(ep["max_ticks"]),
            allow_redirect=bool(ep["allow_redirect"]),
            use_cpp=True,
        )
        best_p = max((p for p in sim.planets.values() if p.owner == seat), key=lambda p: p.production, default=None)
        mx = (best_p.x > sim.width * 0.5) if best_p is not None else False
        my = (best_p.y > sim.height * 0.5) if best_p is not None else False

        ep_steps: List[Dict[str, Any]] = []
        phi_prev = gen7_potential(sim, seat)
        inv_t = 1.0 / max(0.1, temp)

        while not sim.done and sim.tick < sim.max_ticks:
            opp_orders = opp_bot.act(sim, opp_seat)
            enc = extract_gen7_state(sim, seat, mirror_x=mx, mirror_y=my, max_planets=max_p)
            p_cnt = len(enc.planet_ids)
            f_cnt = len(enc.fleet_ids)
            tn = p_cnt + f_cnt
            if p_cnt == 0 or not np.any(enc.legal_targets):
                sim.step({seat: [], opp_seat: opp_orders})
                phi_prev = gen7_potential(sim, seat)
                continue

            is_open = open_model is not None and (float(sim.tick) * float(sim.tick_dt) < swap_t)
            net = open_model if (is_open and open_model is not None) else main_model

            with torch.inference_mode():
                tok_t = torch.from_numpy(enc.tok).unsqueeze(0)
                coords_t = torch.from_numpy(enc.coords).unsqueeze(0)
                ftgt_t = torch.from_numpy(enc.ftgt.astype(np.int64)).unsqueeze(0)
                glob_t = torch.from_numpy(enc.glob).unsqueeze(0)
                tmask = torch.ones((1, tn), dtype=torch.bool)
                pmask = torch.ones((1, p_cnt), dtype=torch.bool)
                ltmask = torch.from_numpy(enc.legal_targets).unsqueeze(0)

                h_cls, h_ent = net.encode(tok_t, coords_t, ftgt_t, glob_t, tmask)
                if is_open:
                    act_logits = net.decode_target_only(h_cls, h_ent, pmask, legal_target_mask=ltmask)
                    hm_cls, hm_ent = main_model.encode(tok_t, coords_t, ftgt_t, glob_t, tmask)
                    val_t = main_model.decode_value_only(hm_cls, hm_ent, tmask)
                else:
                    act_logits, _, val_t = net.decode_target_and_value(
                        h_cls, h_ent, tmask, pmask, legal_target_mask=ltmask
                    )
                act_dist = torch.distributions.Categorical(logits=act_logits[0] * inv_t)
                act_idx = int(act_dist.sample().item())
                lp_act = float(act_dist.log_prob(torch.tensor(act_idx)).item())
                val = float(val_t[0].item())

                pct_b = 9
                has_pct = 0
                lp_pct = 0.0
                sel_bits = np.zeros(tn, dtype=np.uint8)
                sel_ex = np.zeros((tn, GEN7_SEL_EXTRA_DIM), dtype=np.float16)
                legal_sel = np.zeros(tn, dtype=np.uint8)
                lp_sel = np.zeros(tn, dtype=np.float16)
                my_orders: List[Order] = []

                if act_idx > 0:
                    tslot = act_idx - 1
                    ex_np, leg_np = compute_gen7_sel_extra(enc, tslot)
                    if np.any(leg_np):
                        pct_l, sel_l = net.decode_pct_and_sources(
                            h_cls,
                            h_ent,
                            torch.tensor([tslot], dtype=torch.long),
                            torch.from_numpy(ex_np).unsqueeze(0),
                            torch.from_numpy(leg_np).unsqueeze(0),
                        )
                        pct_dist = torch.distributions.Categorical(logits=pct_l[0] * inv_t)
                        pct_b = int(pct_dist.sample().item())
                        sel_dist = torch.distributions.Bernoulli(logits=sel_l[0] * inv_t)
                        sel_s = sel_dist.sample()
                        sb_bool = leg_np & (sel_s.numpy() > 0.5)
                        has_send = bool(np.any(sb_bool[:p_cnt]))
                        has_pct = 1 if has_send else 0
                        lp_pct = float(pct_dist.log_prob(torch.tensor(pct_b)).item()) if has_send else 0.0
                        lps_v = sel_dist.log_prob(sel_s).numpy()
                        lp_sel = np.where(leg_np, lps_v, 0.0).astype(np.float16)
                        sel_bits = sb_bool.astype(np.uint8)
                        sel_ex = ex_np.astype(np.float16)
                        legal_sel = leg_np.astype(np.uint8)
                        my_orders = decode_gen7_orders(sim, enc, tslot, pct_b, sb_bool)

            stats["sends"] += sum(1 for o in my_orders if isinstance(o, SendOrder))
            stats["redirs"] += sum(1 for o in my_orders if isinstance(o, RedirOrder))
            sim.step({seat: my_orders, opp_seat: opp_orders})
            phi_next = gen7_potential(sim, seat)
            if sim.done:
                step_r = pbrs_coef * (0.0 - phi_prev)
            else:
                step_r = pbrs_coef * (gamma * phi_next - phi_prev)
            phi_prev = phi_next

            ep_steps.append(
                {
                    "p_cnt": p_cnt,
                    "f_cnt": f_cnt,
                    "tok": enc.tok.astype(np.float16),
                    "coords": enc.coords.astype(np.float16),
                    "ftgt": enc.ftgt.astype(np.int16),
                    "legal_tgt": enc.legal_targets.astype(np.uint8),
                    "glob": enc.glob.astype(np.float32),
                    "act_idx": act_idx,
                    "pct_bucket": pct_b,
                    "has_pct": has_pct,
                    "sel_t": sel_bits,
                    "sel_ex": sel_ex,
                    "legal_s": legal_sel,
                    "old_lp_act": lp_act,
                    "old_lp_pct": lp_pct,
                    "old_lp_sel": lp_sel,
                    "val": val,
                    "reward": step_r,
                    "has_policy": 1,
                    "stream_group": f"anc:{opp_spec}",
                }
            )

        win = sim.winner()
        stats["games"] += 1
        bo = stats["by_opp"].setdefault(opp_spec, [0, 0, 0])
        sp_fac = speed_bonus * max(0.0, 1.0 - float(sim.tick) / max(1.0, float(sim.max_ticks)))
        if win == seat:
            term_r, wdl_t = 1.0 + sp_fac, 2
            stats["wins"] += 1
            bo[0] += 1
        elif win == 0:
            term_r, wdl_t = 0.0, 1
            stats["draws"] += 1
            bo[1] += 1
        else:
            term_r, wdl_t = -1.0 - sp_fac, 0
            stats["losses"] += 1
            bo[2] += 1

        if ep_steps:
            ep_steps[-1]["reward"] += term_r
            gae = 0.0
            next_v = 0.0
            for idx_s in range(len(ep_steps) - 1, -1, -1):
                st = ep_steps[idx_s]
                delta = st["reward"] + gamma * next_v - st["val"]
                gae = delta + gamma * lam * gae
                st["adv"] = float(gae)
                st["ret"] = float(gae + st["val"])
                st["wdl"] = wdl_t
                st["has_wdl"] = 1
                next_v = st["val"]
            transitions.extend(ep_steps)

    return transitions, stats


# ---------------------------------------------------------------------------
# PPO Collation & Update (Un-leashed Clipped PPO + Dual Value Loss)
# ---------------------------------------------------------------------------


class Gen7TensorBuffer:
    """Contiguous compact rollout buffer for single-upload GPU-resident PPO updates.

    Stores variable-fleet observations in padded ``(N, max_t)`` arrays using compact dtypes
    (``float16`` / ``int16`` / ``uint8`` / ``bool``) matching ``Gen7VecEnv``'s native layout
    so 120k+ transitions fit in <1 GB of VRAM and slice directly on GPU with zero CPU collation.
    """

    def __init__(
        self,
        *,
        max_p: int,
        max_t: int,
        tok: np.ndarray,
        coords: np.ndarray,
        ftgt: np.ndarray,
        tok_mask: np.ndarray,
        planet_mask: np.ndarray,
        legal_tgt: np.ndarray,
        glob: np.ndarray,
        act_idx: np.ndarray,
        pct_bucket: np.ndarray,
        has_pct: np.ndarray,
        has_policy: np.ndarray,
        sel_t: np.ndarray,
        sel_ex: np.ndarray,
        legal_s: np.ndarray,
        old_lp_act: np.ndarray,
        old_lp_pct: np.ndarray,
        old_lp_sel: np.ndarray,
        adv: np.ndarray,
        ret: np.ndarray,
        wdl: np.ndarray,
        has_wdl: np.ndarray,
        group_id: np.ndarray,
    ) -> None:
        self.max_p = int(max_p)
        self.max_t = int(max_t)
        self.tok = tok
        self.coords = coords
        self.ftgt = ftgt
        self.tok_mask = tok_mask
        self.planet_mask = planet_mask
        self.legal_tgt = legal_tgt
        self.glob = glob
        self.act_idx = act_idx
        self.pct_bucket = pct_bucket
        self.has_pct = has_pct
        self.has_policy = has_policy
        self.sel_t = sel_t
        self.sel_ex = sel_ex
        self.legal_s = legal_s
        self.old_lp_act = old_lp_act
        self.old_lp_pct = old_lp_pct
        self.old_lp_sel = old_lp_sel
        self.adv = adv
        self.ret = ret
        self.wdl = wdl
        self.has_wdl = has_wdl
        self.group_id = group_id

    def __len__(self) -> int:
        return int(self.act_idx.shape[0])

    @staticmethod
    def concat(buffers: Sequence["Gen7TensorBuffer"]) -> "Gen7TensorBuffer":
        non_empty = [b for b in buffers if len(b) > 0]
        if not non_empty:
            raise ValueError("Cannot concatenate empty Gen7TensorBuffer sequence")
        if len(non_empty) == 1:
            return non_empty[0]

        max_p = max(b.max_p for b in non_empty)
        max_f = max(b.max_t - b.max_p for b in non_empty)
        max_t = max_p + max_f
        n_tot = sum(len(b) for b in non_empty)

        tok = np.zeros((n_tot, max_t, GEN7_TOKEN_DIM), dtype=np.float16)
        coords = np.zeros((n_tot, max_t, 2), dtype=np.float16)
        ftgt = np.full((n_tot, max_t), -1, dtype=np.int16)
        tok_mask = np.zeros((n_tot, max_t), dtype=np.bool_)
        planet_mask = np.zeros((n_tot, max_p), dtype=np.bool_)
        legal_tgt = np.zeros((n_tot, max_p), dtype=np.bool_)
        sel_t = np.zeros((n_tot, max_t), dtype=np.uint8)
        sel_ex = np.zeros((n_tot, max_t, GEN7_SEL_EXTRA_DIM), dtype=np.float16)
        legal_s = np.zeros((n_tot, max_t), dtype=np.bool_)
        old_lp_sel = np.zeros((n_tot, max_t), dtype=np.float16)

        row = 0
        gid_off = 0
        group_ids: List[np.ndarray] = []
        for b in non_empty:
            n = len(b)
            r1 = row + n
            bp = b.max_p
            bf = b.max_t - bp
            tok[row:r1, :bp] = b.tok[:, :bp]
            coords[row:r1, :bp] = b.coords[:, :bp]
            tok_mask[row:r1, :bp] = b.tok_mask[:, :bp]
            planet_mask[row:r1, :bp] = b.planet_mask[:, :bp]
            legal_tgt[row:r1, :bp] = b.legal_tgt[:, :bp]
            sel_t[row:r1, :bp] = b.sel_t[:, :bp]
            sel_ex[row:r1, :bp] = b.sel_ex[:, :bp]
            legal_s[row:r1, :bp] = b.legal_s[:, :bp]
            old_lp_sel[row:r1, :bp] = b.old_lp_sel[:, :bp]
            if bf > 0:
                tok[row:r1, max_p : max_p + bf] = b.tok[:, bp : bp + bf]
                coords[row:r1, max_p : max_p + bf] = b.coords[:, bp : bp + bf]
                ftgt[row:r1, max_p : max_p + bf] = b.ftgt[:, bp : bp + bf]
                tok_mask[row:r1, max_p : max_p + bf] = b.tok_mask[:, bp : bp + bf]
                sel_t[row:r1, max_p : max_p + bf] = b.sel_t[:, bp : bp + bf]
                sel_ex[row:r1, max_p : max_p + bf] = b.sel_ex[:, bp : bp + bf]
                legal_s[row:r1, max_p : max_p + bf] = b.legal_s[:, bp : bp + bf]
                old_lp_sel[row:r1, max_p : max_p + bf] = b.old_lp_sel[:, bp : bp + bf]
            gid = b.group_id.astype(np.int32, copy=False) + gid_off
            group_ids.append(gid)
            gid_off = int(gid.max()) + 1
            row = r1

        return Gen7TensorBuffer(
            max_p=max_p,
            max_t=max_t,
            tok=tok,
            coords=coords,
            ftgt=ftgt,
            tok_mask=tok_mask,
            planet_mask=planet_mask,
            legal_tgt=legal_tgt,
            glob=np.concatenate([b.glob for b in non_empty], axis=0),
            act_idx=np.concatenate([b.act_idx for b in non_empty], axis=0),
            pct_bucket=np.concatenate([b.pct_bucket for b in non_empty], axis=0),
            has_pct=np.concatenate([b.has_pct for b in non_empty], axis=0),
            has_policy=np.concatenate([b.has_policy for b in non_empty], axis=0),
            sel_t=sel_t,
            sel_ex=sel_ex,
            legal_s=legal_s,
            old_lp_act=np.concatenate([b.old_lp_act for b in non_empty], axis=0),
            old_lp_pct=np.concatenate([b.old_lp_pct for b in non_empty], axis=0),
            old_lp_sel=old_lp_sel,
            adv=np.concatenate([b.adv for b in non_empty], axis=0),
            ret=np.concatenate([b.ret for b in non_empty], axis=0),
            wdl=np.concatenate([b.wdl for b in non_empty], axis=0),
            has_wdl=np.concatenate([b.has_wdl for b in non_empty], axis=0),
            group_id=np.concatenate(group_ids, axis=0),
        )

    def to_device(self, dev: torch.device) -> Dict[str, torch.Tensor]:
        nb = dev.type == "cuda"
        def _mv(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(arr))
            return t.to(dev, non_blocking=nb)

        return {
            "tok": _mv(self.tok),
            "coords": _mv(self.coords),
            "ftgt": _mv(self.ftgt),
            "tok_mask": _mv(self.tok_mask),
            "planet_mask": _mv(self.planet_mask),
            "legal_tgt": _mv(self.legal_tgt),
            "glob": _mv(self.glob),
            "act_idx": _mv(self.act_idx),
            "pct_bucket": _mv(self.pct_bucket),
            "has_pct": _mv(self.has_pct),
            "has_policy": _mv(self.has_policy),
            "sel_t": _mv(self.sel_t),
            "sel_ex": _mv(self.sel_ex),
            "legal_s": _mv(self.legal_s),
            "old_lp_act": _mv(self.old_lp_act),
            "old_lp_pct": _mv(self.old_lp_pct),
            "old_lp_sel": _mv(self.old_lp_sel),
            "adv": _mv(self.adv),
            "ret": _mv(self.ret),
            "wdl": _mv(self.wdl),
            "has_wdl": _mv(self.has_wdl),
        }


def _pack_dict_transitions_to_buffer(
    items: Sequence[Dict[str, Any]],
    *,
    min_max_p: int = 0,
) -> Gen7TensorBuffer:
    """Convert a list of dict transitions (anchor workers / opening stage) into a compact ``Gen7TensorBuffer``."""
    B = len(items)
    max_p = max(int(min_max_p), max((int(s["p_cnt"]) for s in items), default=1))
    max_f = max((int(s["f_cnt"]) for s in items), default=0)
    max_t = max_p + max_f

    tok = np.zeros((B, max_t, GEN7_TOKEN_DIM), dtype=np.float16)
    coords = np.zeros((B, max_t, 2), dtype=np.float16)
    ftgt = np.full((B, max_t), -1, dtype=np.int16)
    tok_mask = np.zeros((B, max_t), dtype=np.bool_)
    planet_mask = np.zeros((B, max_p), dtype=np.bool_)
    legal_tgt = np.zeros((B, max_p), dtype=np.bool_)
    sel_t = np.zeros((B, max_t), dtype=np.uint8)
    sel_ex = np.zeros((B, max_t, GEN7_SEL_EXTRA_DIM), dtype=np.float16)
    legal_s = np.zeros((B, max_t), dtype=np.bool_)
    old_lp_sel = np.zeros((B, max_t), dtype=np.float16)
    glob = np.empty((B, GEN7_GLOB_DIM), dtype=np.float32)
    act_idx = np.empty(B, dtype=np.int64)
    pct_bucket = np.empty(B, dtype=np.int64)
    has_pct = np.empty(B, dtype=np.bool_)
    has_policy = np.empty(B, dtype=np.bool_)
    old_lp_act = np.empty(B, dtype=np.float32)
    old_lp_pct = np.empty(B, dtype=np.float32)
    adv = np.empty(B, dtype=np.float32)
    ret = np.empty(B, dtype=np.float32)
    wdl = np.empty(B, dtype=np.int64)
    has_wdl = np.empty(B, dtype=np.bool_)
    group_id = np.empty(B, dtype=np.int32)
    grp_map: Dict[str, int] = {}

    for row, s in enumerate(items):
        pc = int(s["p_cnt"])
        fc = int(s["f_cnt"])
        tok[row, :pc] = s["tok"][:pc]
        coords[row, :pc] = s["coords"][:pc]
        tok_mask[row, :pc] = True
        planet_mask[row, :pc] = True
        legal_tgt[row, :pc] = s["legal_tgt"][:pc].astype(np.bool_)
        sel_t[row, :pc] = s["sel_t"][:pc]
        sel_ex[row, :pc] = s["sel_ex"][:pc]
        legal_s[row, :pc] = s["legal_s"][:pc].astype(np.bool_)
        old_lp_sel[row, :pc] = s["old_lp_sel"][:pc]
        if fc > 0:
            tok[row, max_p : max_p + fc] = s["tok"][pc : pc + fc]
            coords[row, max_p : max_p + fc] = s["coords"][pc : pc + fc]
            ftgt[row, max_p : max_p + fc] = s["ftgt"][pc : pc + fc]
            tok_mask[row, max_p : max_p + fc] = True
            sel_t[row, max_p : max_p + fc] = s["sel_t"][pc : pc + fc]
            sel_ex[row, max_p : max_p + fc] = s["sel_ex"][pc : pc + fc]
            legal_s[row, max_p : max_p + fc] = s["legal_s"][pc : pc + fc].astype(np.bool_)
            old_lp_sel[row, max_p : max_p + fc] = s["old_lp_sel"][pc : pc + fc]
        glob[row] = s["glob"]
        act_idx[row] = int(s["act_idx"])
        pct_bucket[row] = int(s["pct_bucket"])
        has_pct[row] = bool(s["has_pct"])
        has_policy[row] = bool(s.get("has_policy", 1))
        old_lp_act[row] = float(s["old_lp_act"])
        old_lp_pct[row] = float(s["old_lp_pct"])
        adv[row] = float(s["adv"])
        ret[row] = float(s["ret"])
        wdl[row] = int(s.get("wdl", 1))
        has_wdl[row] = bool(s.get("has_wdl", 0))
        gk = str(s.get("stream_group", "sp"))
        gid = grp_map.get(gk)
        if gid is None:
            gid = len(grp_map)
            grp_map[gk] = gid
        group_id[row] = gid

    return Gen7TensorBuffer(
        max_p=max_p,
        max_t=max_t,
        tok=tok,
        coords=coords,
        ftgt=ftgt,
        tok_mask=tok_mask,
        planet_mask=planet_mask,
        legal_tgt=legal_tgt,
        glob=glob,
        act_idx=act_idx,
        pct_bucket=pct_bucket,
        has_pct=has_pct,
        has_policy=has_policy,
        sel_t=sel_t,
        sel_ex=sel_ex,
        legal_s=legal_s,
        old_lp_act=old_lp_act,
        old_lp_pct=old_lp_pct,
        old_lp_sel=old_lp_sel,
        adv=adv,
        ret=ret,
        wdl=wdl,
        has_wdl=has_wdl,
        group_id=group_id,
    )


def _build_adamw(params: Any, *, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay), fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))


def _open_tb_writer(tb_dir: Optional[str | Path]) -> Any:
    if not tb_dir:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter

        Path(tb_dir).mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(tb_dir))
    except Exception as exc:
        print(f"[gen7 tb] TensorBoard SummaryWriter unavailable ({exc}); skipping tfevents.", flush=True)
        return None


def _collate_gen7_ppo(items: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    B = len(items)
    max_p = max(int(s["p_cnt"]) for s in items)
    max_f = max(int(s["f_cnt"]) for s in items)
    max_t = max_p + max_f

    tok = np.zeros((B, max_t, GEN7_TOKEN_DIM), dtype=np.float32)
    coords = np.zeros((B, max_t, 2), dtype=np.float32)
    ftgt = np.full((B, max_t), -1, dtype=np.int64)
    tok_mask = np.zeros((B, max_t), dtype=np.bool_)
    planet_mask = np.zeros((B, max_p), dtype=np.bool_)
    legal_tgt = np.zeros((B, max_p), dtype=np.bool_)
    sel_t = np.zeros((B, max_t), dtype=np.float32)
    sel_ex = np.zeros((B, max_t, GEN7_SEL_EXTRA_DIM), dtype=np.float32)
    legal_s = np.zeros((B, max_t), dtype=np.bool_)
    old_lp_sel = np.zeros((B, max_t), dtype=np.float32)

    for row, s in enumerate(items):
        pc = int(s["p_cnt"])
        fc = int(s["f_cnt"])
        tok[row, :pc] = s["tok"][:pc]
        coords[row, :pc] = s["coords"][:pc]
        tok_mask[row, :pc] = True
        planet_mask[row, :pc] = True
        legal_tgt[row, :pc] = s["legal_tgt"][:pc].astype(np.bool_)
        sel_t[row, :pc] = s["sel_t"][:pc]
        sel_ex[row, :pc] = s["sel_ex"][:pc]
        legal_s[row, :pc] = s["legal_s"][:pc].astype(np.bool_)
        old_lp_sel[row, :pc] = s["old_lp_sel"][:pc]
        if fc > 0:
            tok[row, max_p : max_p + fc] = s["tok"][pc : pc + fc]
            coords[row, max_p : max_p + fc] = s["coords"][pc : pc + fc]
            ftgt[row, max_p : max_p + fc] = s["ftgt"][pc : pc + fc]
            tok_mask[row, max_p : max_p + fc] = True
            sel_t[row, max_p : max_p + fc] = s["sel_t"][pc : pc + fc]
            sel_ex[row, max_p : max_p + fc] = s["sel_ex"][pc : pc + fc]
            legal_s[row, max_p : max_p + fc] = s["legal_s"][pc : pc + fc].astype(np.bool_)
            old_lp_sel[row, max_p : max_p + fc] = s["old_lp_sel"][pc : pc + fc]

    return {
        "tok": torch.from_numpy(tok),
        "coords": torch.from_numpy(coords),
        "ftgt": torch.from_numpy(ftgt),
        "tok_mask": torch.from_numpy(tok_mask),
        "planet_mask": torch.from_numpy(planet_mask),
        "legal_tgt": torch.from_numpy(legal_tgt),
        "glob": torch.from_numpy(np.stack([s["glob"] for s in items]).astype(np.float32)),
        "act_idx": torch.tensor([int(s["act_idx"]) for s in items], dtype=torch.long),
        "pct_bucket": torch.tensor([int(s["pct_bucket"]) for s in items], dtype=torch.long),
        "has_pct": torch.tensor([bool(s["has_pct"]) for s in items], dtype=torch.bool),
        "has_policy": torch.tensor([bool(s.get("has_policy", 1)) for s in items], dtype=torch.bool),
        "sel_t": torch.from_numpy(sel_t),
        "sel_ex": torch.from_numpy(sel_ex),
        "legal_s": torch.from_numpy(legal_s),
        "old_lp_act": torch.tensor([float(s["old_lp_act"]) for s in items], dtype=torch.float32),
        "old_lp_pct": torch.tensor([float(s["old_lp_pct"]) for s in items], dtype=torch.float32),
        "old_lp_sel": torch.from_numpy(old_lp_sel),
        "adv": torch.tensor([float(s["adv"]) for s in items], dtype=torch.float32),
        "ret": torch.tensor([float(s["ret"]) for s in items], dtype=torch.float32),
        "wdl": torch.tensor([int(s.get("wdl", 1)) for s in items], dtype=torch.long),
        "has_wdl": torch.tensor([bool(s.get("has_wdl", 0)) for s in items], dtype=torch.bool),
    }


def _make_length_bucketed_batches(
    indices: Sequence[int],
    lengths: np.ndarray,
    batch_size: int,
    rng: random.Random,
) -> List[List[int]]:
    idxs = list(indices)
    rng.shuffle(idxs)
    mega = max(batch_size * 16, batch_size)
    batches: List[List[int]] = []
    for s in range(0, len(idxs), mega):
        chunk = idxs[s : s + mega]
        chunk.sort(key=lambda i: int(lengths[i]))
        for b in range(0, len(chunk), batch_size):
            batches.append(chunk[b : b + batch_size])
    rng.shuffle(batches)
    return batches


def _ppo_update_gen7(
    model: GalconGen7Transformer,
    opt: torch.optim.Optimizer,
    samples: Gen7TensorBuffer | Sequence[Dict[str, Any]],
    *,
    ppo_epochs: int = 3,
    batch_size: int = 512,
    clip_eps: float = 0.20,
    ent_coef: float = 0.005,
    val_coef: float = 0.50,
    target_kl: float = 0.03,
    max_grad_norm: float = 0.5,
    temperature: float = 1.0,
    train_value: bool = True,
    device: Optional[str | torch.device] = None,
) -> Dict[str, float]:
    """Run un-leashed on-policy Clipped PPO on a GPU-resident pre-collated tensor buffer."""
    n_samples = len(samples)
    if n_samples < 16:
        return {"n": n_samples, "pol": 0.0, "val": 0.0, "ent_act": 0.0, "ent_sel": 0.0, "kl": 0.0, "clip": 0.0, "early_stop": 0}

    dev = _resolve_device(device) if device is not None else next(model.parameters()).device
    model.eval()  # LayerNorm-only; keep dropout off to match eval-mode rollouts identically

    buf = samples if isinstance(samples, Gen7TensorBuffer) else _pack_dict_transitions_to_buffer(samples)

    # Group-stratified advantage centering (self-play vs PFSP vs anchor) prevents strong
    # opponent mismatch from uniformly penalizing good moves in mixed batches.
    raw_advs = buf.adv.astype(np.float32, copy=False)
    centered = raw_advs.copy()
    g_mean = float(raw_advs.mean())
    for gid in np.unique(buf.group_id):
        mask = buf.group_id == gid
        if int(mask.sum()) >= 32:
            centered[mask] = raw_advs[mask] - float(raw_advs[mask].mean())
        else:
            centered[mask] = raw_advs[mask] - g_mean
    adv_std = float(centered.std()) + 1e-6
    buf.adv = (centered / adv_std).astype(np.float32, copy=False)

    # Single compact CPU -> GPU upload (keeps fp16/int16/uint8/bool in VRAM, casts each minibatch on GPU)
    g = buf.to_device(dev)

    eff_bs = min(int(batch_size), max(32, n_samples // 4))
    gen = torch.Generator(device=dev)
    gen.manual_seed(n_samples * 31 + 7)
    inv_t = 1.0 / max(0.1, float(temperature))
    zero = torch.tensor(0.0, device=dev)

    pol_sum = val_sum = ent_a_sum = ent_s_sum = kl_sum = clip_sum = 0.0
    n_b = 0
    stopped_early = False

    try:
        for _ in range(max(1, int(ppo_epochs))):
            ep_kl_sum = 0.0
            ep_b = 0
            # Pure i.i.d. minibatch shuffling on GPU ensures every Adam step mixes s16/s26 and early/late states
            perm = torch.randperm(n_samples, generator=gen, device=dev)
            for s_off in range(0, n_samples, eff_bs):
                mb_idx = perm[s_off : s_off + eff_bs]
                if int(mb_idx.numel()) < 4:
                    continue

                b_tok = g["tok"].index_select(0, mb_idx).float()
                b_coords = g["coords"].index_select(0, mb_idx).float()
                b_ftgt = g["ftgt"].index_select(0, mb_idx).long()
                b_glob = g["glob"].index_select(0, mb_idx)
                b_tok_mask = g["tok_mask"].index_select(0, mb_idx)
                b_planet_mask = g["planet_mask"].index_select(0, mb_idx)
                b_legal_tgt = g["legal_tgt"].index_select(0, mb_idx)
                b_has_policy = g["has_policy"].index_select(0, mb_idx)
                if not bool(b_has_policy.any()):
                    continue

                with _amp_ctx(dev):
                    h_cls, h_ent = model.encode(b_tok, b_coords, b_ftgt, b_glob, b_tok_mask)
                    if train_value:
                        act_logits, wdl_logits, val_pred = model.decode_target_and_value(
                            h_cls, h_ent, b_tok_mask, b_planet_mask, legal_target_mask=b_legal_tgt
                        )
                    else:
                        act_logits = model.decode_target_only(
                            h_cls, h_ent, b_planet_mask, legal_target_mask=b_legal_tgt
                        )
                        wdl_logits = None
                        val_pred = None

                act_logits = act_logits.float()
                pm = b_has_policy
                b_act_idx = g["act_idx"].index_select(0, mb_idx)
                b_old_lp_act = g["old_lp_act"].index_select(0, mb_idx)
                adv = g["adv"].index_select(0, mb_idx)

                logp_act_all = F.log_softmax(act_logits * inv_t, dim=-1)
                p_act_all = logp_act_all.exp()
                lp_act = logp_act_all.gather(1, b_act_idx.unsqueeze(1)).squeeze(1)

                log_ratio_act = (lp_act[pm] - b_old_lp_act[pm]).clamp(-10.0, 10.0)
                r_act = torch.exp(log_ratio_act)
                adv_pm = adv[pm]
                loss_pol = -torch.min(r_act * adv_pm, torch.clamp(r_act, 1.0 - clip_eps, 1.0 + clip_eps) * adv_pm).mean()
                approx_kl = ((r_act - 1.0) - log_ratio_act).mean()

                ent_act = -(p_act_all[pm] * logp_act_all[pm].clamp(min=-30.0)).sum(dim=-1).mean()
                ent_tot = ent_act
                ent_sel_val = 0.0

                am = pm & (b_act_idx > 0)
                if bool(am.any()):
                    am_rows = mb_idx[am]
                    tslot = (b_act_idx[am] - 1).clamp(min=0)
                    b_sel_ex = g["sel_ex"].index_select(0, am_rows).float()
                    b_legal_s = g["legal_s"].index_select(0, am_rows)
                    with _amp_ctx(dev):
                        pct_logits, sel_logits = model.decode_pct_and_sources(
                            h_cls[am], h_ent[am], tslot, b_sel_ex, b_legal_s
                        )
                    pct_logits = pct_logits.float()
                    sel_logits = sel_logits.float()
                    adv_am = adv[am]

                    hp_am = g["has_pct"].index_select(0, am_rows)
                    if bool(hp_am.any()):
                        hp_rows = am_rows[hp_am]
                        logp_pct_all = F.log_softmax(pct_logits[hp_am] * inv_t, dim=-1)
                        b_pct_bucket = g["pct_bucket"].index_select(0, hp_rows)
                        b_old_lp_pct = g["old_lp_pct"].index_select(0, hp_rows)
                        lp_pct = logp_pct_all.gather(1, b_pct_bucket.unsqueeze(1)).squeeze(1)
                        r_pct = torch.exp((lp_pct - b_old_lp_pct).clamp(-10.0, 10.0))
                        a_p = adv_am[hp_am]
                        loss_pct = -torch.min(r_pct * a_p, torch.clamp(r_pct, 1.0 - clip_eps, 1.0 + clip_eps) * a_p).mean()
                        loss_pol = loss_pol + 0.35 * loss_pct
                        ent_pct = -(logp_pct_all.exp() * logp_pct_all.clamp(min=-30.0)).sum(dim=-1).mean()
                        ent_tot = ent_tot + 0.15 * ent_pct

                    # Per-token clipped Bernoulli trust region over legal sources
                    b_sel_t = g["sel_t"].index_select(0, am_rows).float()
                    b_old_lp_sel = g["old_lp_sel"].index_select(0, am_rows).float()
                    sel_lp = -F.binary_cross_entropy_with_logits(sel_logits * inv_t, b_sel_t, reduction="none")
                    lm_f = b_legal_s.float()
                    lm_cnt = lm_f.sum(dim=-1).clamp(min=1.0)
                    r_sel = torch.exp((sel_lp - b_old_lp_sel).clamp(-10.0, 10.0))
                    a_s = adv_am.unsqueeze(1)
                    surr_sel = torch.min(r_sel * a_s, torch.clamp(r_sel, 1.0 - clip_eps, 1.0 + clip_eps) * a_s)
                    loss_sel = -((surr_sel * lm_f).sum(dim=-1) / lm_cnt).mean()
                    loss_pol = loss_pol + 1.0 * loss_sel

                    sp_t = torch.sigmoid(sel_logits * inv_t).clamp(1e-5, 1.0 - 1e-5)
                    sel_ent = (-(sp_t * sp_t.log() + (1.0 - sp_t) * (1.0 - sp_t).log()) * lm_f).sum(dim=-1) / lm_cnt
                    ent_sel_mean = sel_ent.mean()
                    ent_tot = ent_tot + 1.0 * ent_sel_mean
                    ent_sel_val = float(ent_sel_mean.item())

                if train_value and val_pred is not None and wdl_logits is not None:
                    b_ret = g["ret"].index_select(0, mb_idx)
                    loss_mse = F.mse_loss(val_pred.float(), b_ret.clamp(-1.0, 1.0))
                    hw = g["has_wdl"].index_select(0, mb_idx)
                    if bool(hw.any()):
                        b_wdl = g["wdl"].index_select(0, mb_idx)
                        loss_ce = F.cross_entropy(wdl_logits[hw].float(), b_wdl[hw], label_smoothing=0.03)
                        loss_val = 0.5 * loss_mse + 0.5 * loss_ce
                    else:
                        loss_val = loss_mse
                else:
                    loss_val = zero

                loss = loss_pol + float(val_coef) * loss_val - float(ent_coef) * ent_tot

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
                opt.step()

                kl_v = float(approx_kl.item())
                pol_sum += float(loss_pol.item())
                val_sum += float(loss_val.item())
                ent_a_sum += float(ent_act.item())
                ent_s_sum += ent_sel_val
                kl_sum += kl_v
                ep_kl_sum += kl_v
                clip_sum += float(((r_act - 1.0).abs() > clip_eps).float().mean().item())
                n_b += 1
                ep_b += 1

                # Mid-epoch KL guard prevents multi-minibatch overshoot when policy entropy tightens
                if float(target_kl) > 0.0 and ep_b >= 4 and (ep_kl_sum / ep_b) > 1.5 * float(target_kl):
                    stopped_early = True
                    break

            if stopped_early or (float(target_kl) > 0.0 and ep_b > 0 and (ep_kl_sum / ep_b) > 1.5 * float(target_kl)):
                stopped_early = True
                break
    finally:
        g.clear()

    model.eval()
    return {
        "n": n_samples,
        "pol": round(pol_sum / max(1, n_b), 4),
        "val": round(val_sum / max(1, n_b), 4),
        "ent_act": round(ent_a_sum / max(1, n_b), 3),
        "ent_sel": round(ent_s_sum / max(1, n_b), 3),
        "kl": round(kl_sum / max(1, n_b), 4),
        "clip": round(clip_sum / max(1, n_b), 3),
        "early_stop": 1 if stopped_early else 0,
    }


# ---------------------------------------------------------------------------
# GPU-Batched Rollout Collector (Live Self-Play + PFSP League)
# ---------------------------------------------------------------------------


def _pack_stream_step(
    obs: Dict[str, np.ndarray],
    act: Dict[str, np.ndarray],
    obs_row: int,
    act_row: int,
    max_p: int,
    reward: float,
    done: bool,
    stream_group: str,
) -> Dict[str, Any]:
    """Slice one compact variable-(p_cnt, f_cnt) transition out of a batched GPU tick."""
    pc = int(obs["p_cnts"][obs_row])
    fc = int(obs["f_cnts"][obs_row])
    tn = pc + fc

    tok = np.empty((tn, GEN7_TOKEN_DIM), dtype=np.float16)
    coords = np.empty((tn, 2), dtype=np.float16)
    ftgt = np.empty(tn, dtype=np.int16)
    sel_t = np.empty(tn, dtype=np.uint8)
    sel_ex = np.empty((tn, GEN7_SEL_EXTRA_DIM), dtype=np.float16)
    legal_s = np.empty(tn, dtype=np.uint8)
    old_lp_sel = np.empty(tn, dtype=np.float16)

    tok[:pc] = obs["tok"][obs_row, :pc]
    coords[:pc] = obs["coords"][obs_row, :pc]
    ftgt[:pc] = -1
    sel_t[:pc] = act["sel_bits"][act_row, :pc]
    sel_ex[:pc] = act["sel_ex"][act_row, :pc]
    legal_s[:pc] = act["legal_sel"][act_row, :pc]
    old_lp_sel[:pc] = act["lp_sel"][act_row, :pc]
    if fc > 0:
        tok[pc:] = obs["tok"][obs_row, max_p : max_p + fc]
        coords[pc:] = obs["coords"][obs_row, max_p : max_p + fc]
        ftgt[pc:] = obs["ftgt"][obs_row, max_p : max_p + fc]
        sel_t[pc:] = act["sel_bits"][act_row, max_p : max_p + fc]
        sel_ex[pc:] = act["sel_ex"][act_row, max_p : max_p + fc]
        legal_s[pc:] = act["legal_sel"][act_row, max_p : max_p + fc]
        old_lp_sel[pc:] = act["lp_sel"][act_row, max_p : max_p + fc]

    return {
        "p_cnt": pc,
        "f_cnt": fc,
        "tok": tok,
        "coords": coords,
        "ftgt": ftgt,
        "legal_tgt": obs["legal_tgt"][obs_row, :pc].astype(np.uint8).copy(),
        "glob": obs["glob"][obs_row].copy(),
        "act_idx": int(act["act_idx"][act_row]),
        "pct_bucket": int(act["pct_bucket"][act_row]),
        "has_pct": int(act["has_pct"][act_row]),
        "has_policy": int(act["has_policy"][act_row]),
        "sel_t": sel_t,
        "sel_ex": sel_ex,
        "legal_s": legal_s,
        "old_lp_act": float(act["lp_act"][act_row]),
        "old_lp_pct": float(act["lp_pct"][act_row]),
        "old_lp_sel": old_lp_sel,
        "val": float(act["val"][act_row]),
        "reward": float(reward),
        "done": 1 if done else 0,
        "wdl": 1,
        "has_wdl": 0,
        "stream_group": stream_group,
    }


def collect_gpu_selfplay_rollout(
    vec_env: Gen7VecEnv,
    model: GalconGen7Transformer,
    pfsp_pool: PFSPPool,
    *,
    device: torch.device,
    rollout_steps: int = 240,
    selfplay_frac: float = 0.45,
    pfsp_k_opps: int = 4,
    s16_frac: float = 0.22,
    noredir_frac: float = 0.0,
    max_ticks: int = 240,
    temperature: float = 1.0,
    opp_temperature: float = 0.65,
    gamma: float = 0.992,
    gae_lambda: float = 0.95,
    pbrs_coef: float = 0.25,
    speed_bonus: float = 0.05,
    seed_cursor: int = 100000,
    rng: Optional[random.Random] = None,
    opp_model_cache: Optional[Dict[str, Tuple[int, GalconGen7Transformer]]] = None,
) -> Tuple[Gen7TensorBuffer, Dict[str, Any], int]:
    """Run ``B`` full lockstep episodes directly into a flat ``Gen7TensorBuffer`` with cached GPU PFSP.

    Running complete episodes up to ``min(rollout_steps, max_ticks)`` (default ``240``) ensures
    100% of games finish naturally on every iteration so every tick receives exact terminal
    win/loss GAE credit and exact 3-class WDL outcome labels even during cold-start RL.
    """
    if rng is None:
        rng = random.Random(seed_cursor)
    B = vec_env.n_envs
    max_p = vec_env.max_p
    max_t_cap = vec_env.max_t
    eff_max_ticks = min(int(max_ticks), int(rollout_steps)) if int(rollout_steps) > 0 else int(max_ticks)

    # Partition envs into Live Self-Play (both seats learn) vs PFSP League (learner vs snapshot)
    pfsp_entries = pfsp_pool.sample_opponents(pfsp_k_opps, rng) if len(pfsp_pool) > 0 else []
    if pfsp_entries and float(selfplay_frac) < 1.0:
        b_sp = max(0, min(B, int(round(B * float(selfplay_frac)))))
    else:
        b_sp = B

    opp_models: List[GalconGen7Transformer] = []
    opp_snap_ids: List[int] = []
    if opp_model_cache is not None:
        live_paths = {str(e["path"]) for e in pfsp_pool.entries}
        for stale_p in [k for k in opp_model_cache if k not in live_paths]:
            opp_model_cache.pop(stale_p, None)
    for entry in pfsp_entries:
        p_str = str(entry["path"])
        om: Optional[GalconGen7Transformer] = None
        if opp_model_cache is not None:
            try:
                mt_ns = Path(p_str).stat().st_mtime_ns
            except OSError:
                mt_ns = -1
            hit = opp_model_cache.get(p_str)
            if hit is not None and hit[0] == mt_ns:
                om = hit[1]
            else:
                om, _, _, _, _ = load_gen7_bundle(p_str, device=device)
                om.eval()
                opp_model_cache[p_str] = (mt_ns, om)
        if om is None:
            om, _, _, _, _ = load_gen7_bundle(p_str, device=device)
            om.eval()
        opp_models.append(om)
        opp_snap_ids.append(int(entry["id"]))

    env_is_pfsp = np.zeros(B, dtype=np.bool_)
    env_learner_seat = np.ones(B, dtype=np.int32)
    env_opp_grp = np.full(B, -1, dtype=np.int32)
    for e in range(b_sp, B):
        k = e - b_sp
        env_is_pfsp[e] = True
        env_opp_grp[e] = (k // 2) % len(opp_models)
        env_learner_seat[e] = 1 if (k % 2 == 0) else 2

    def _next_spec() -> EnvSpec:
        nonlocal seed_cursor
        sd = seed_cursor
        seed_cursor += 1
        u = rng.random()
        if u < float(noredir_frac):
            return make_env_spec(sd, is_s16=False, allow_redirect=False, max_ticks=eff_max_ticks)
        if u < float(noredir_frac) + float(s16_frac):
            return make_env_spec(sd, is_s16=True, allow_redirect=True, max_ticks=eff_max_ticks)
        return make_env_spec(sd, is_s16=False, allow_redirect=True, max_ticks=eff_max_ticks)

    # Reset all B envs with paired identical seeds for PFSP seat symmetry
    specs: List[EnvSpec] = []
    e_i = 0
    while e_i < B:
        if e_i >= b_sp and e_i + 1 < B and env_opp_grp[e_i] == env_opp_grp[e_i + 1]:
            sp = _next_spec()
            specs.append(sp)
            specs.append(sp)
            e_i += 2
        else:
            specs.append(_next_spec())
            e_i += 1
    vec_env.reset_all(specs)

    # Precompute compact stream_id lookup (B, 2) and integer group_id (0 = sp, 1..k = pfsp opp group)
    stream_id_lookup = np.full((B, 2), -1, dtype=np.int32)
    stream_group_ids_list: List[int] = []
    for e in range(b_sp):
        for pl_i in (0, 1):
            stream_id_lookup[e, pl_i] = len(stream_group_ids_list)
            stream_group_ids_list.append(0)
    for e in range(b_sp, B):
        pl_i = int(env_learner_seat[e]) - 1
        stream_id_lookup[e, pl_i] = len(stream_group_ids_list)
        stream_group_ids_list.append(1 + int(env_opp_grp[e]))

    n_streams = len(stream_group_ids_list)
    stream_group_ids = np.asarray(stream_group_ids_list, dtype=np.int32)
    stream_done = np.zeros(n_streams, dtype=np.bool_)
    stream_wdl = np.ones(n_streams, dtype=np.int64)
    stream_has_wdl = np.zeros(n_streams, dtype=np.bool_)

    # Pre-allocate flat compact rollout arrays (zero per-step dict allocation / re-collation)
    cap = n_streams * max(1, eff_max_ticks)
    buf_tok = np.zeros((cap, max_t_cap, GEN7_TOKEN_DIM), dtype=np.float16)
    buf_coords = np.zeros((cap, max_t_cap, 2), dtype=np.float16)
    buf_ftgt = np.full((cap, max_t_cap), -1, dtype=np.int16)
    buf_tok_mask = np.zeros((cap, max_t_cap), dtype=np.bool_)
    buf_planet_mask = np.zeros((cap, max_p), dtype=np.bool_)
    buf_legal_tgt = np.zeros((cap, max_p), dtype=np.bool_)
    buf_glob = np.empty((cap, GEN7_GLOB_DIM), dtype=np.float32)
    buf_act_idx = np.empty(cap, dtype=np.int64)
    buf_pct_bucket = np.empty(cap, dtype=np.int64)
    buf_has_pct = np.empty(cap, dtype=np.bool_)
    buf_has_policy = np.empty(cap, dtype=np.bool_)
    buf_sel_t = np.zeros((cap, max_t_cap), dtype=np.uint8)
    buf_sel_ex = np.zeros((cap, max_t_cap, GEN7_SEL_EXTRA_DIM), dtype=np.float16)
    buf_legal_s = np.zeros((cap, max_t_cap), dtype=np.bool_)
    buf_old_lp_act = np.empty(cap, dtype=np.float32)
    buf_old_lp_pct = np.empty(cap, dtype=np.float32)
    buf_old_lp_sel = np.zeros((cap, max_t_cap), dtype=np.float16)
    buf_val = np.empty(cap, dtype=np.float32)
    buf_reward = np.empty(cap, dtype=np.float32)
    buf_done = np.empty(cap, dtype=np.bool_)
    buf_sid = np.empty(cap, dtype=np.int32)
    buf_group_id = np.empty(cap, dtype=np.int32)
    cursor = 0
    obs_max_t = max_p
    tick_meta: List[Tuple[np.ndarray, int, int]] = []

    stats: Dict[str, Any] = {
        "games": 0,
        "sp_games": 0,
        "pfsp_games": 0,
        "pfsp_w": 0,
        "pfsp_d": 0,
        "pfsp_l": 0,
        "sends": 0,
        "redirs": 0,
        "ticks_total": 0,
        "ep_len_sum": 0,
        "pfsp_by_snap": {sid: [0, 0, 0] for sid in opp_snap_ids},
    }

    active_envs = np.arange(B, dtype=np.int64)
    model.eval()
    for _step in range(eff_max_ticks):
        K = int(len(active_envs))
        if K == 0:
            break
        obs = vec_env.extract_both_seats(trim_fleets=True, active_indices=active_envs)
        cur_t = int(obs["cur_t"])
        if cur_t > obs_max_t:
            obs_max_t = cur_t

        # Vectorized partition of active envs into self-play (both seats) and PFSP (learner + opp)
        is_pfsp_k = env_is_pfsp[active_envs]
        sp_pos = np.flatnonzero(~is_pfsp_k)
        pfsp_pos = np.flatnonzero(is_pfsp_k)
        pfsp_envs = active_envs[pfsp_pos]
        pfsp_pl = env_learner_seat[pfsp_envs]
        pfsp_l_obs = np.where(pfsp_pl == 1, pfsp_pos, K + pfsp_pos)

        l_obs_arr = np.concatenate([sp_pos, K + sp_pos, pfsp_l_obs]).astype(np.int64, copy=False)
        l_pos_arr = np.concatenate([sp_pos, sp_pos, pfsp_pos]).astype(np.int64, copy=False)
        l_env_arr = active_envs[l_pos_arr]
        l_seat_arr = np.concatenate(
            [
                np.ones(len(sp_pos), dtype=np.int32),
                np.full(len(sp_pos), 2, dtype=np.int32),
                pfsp_pl,
            ]
        )

        act_l = _batched_gen7_act(
            model,
            obs,
            l_obs_arr,
            device,
            max_p,
            temperature=temperature,
            greedy=False,
            need_value=True,
        )

        p1_tgt = np.full(K, -1, dtype=np.int32)
        p1_pct = np.full(K, 9, dtype=np.int32)
        p1_sel = np.zeros((K, cur_t), dtype=np.uint8)
        p2_tgt = np.full(K, -1, dtype=np.int32)
        p2_pct = np.full(K, 9, dtype=np.int32)
        p2_sel = np.zeros((K, cur_t), dtype=np.uint8)

        m1 = l_seat_arr == 1
        m2 = ~m1
        if np.any(m1):
            pos1 = l_pos_arr[m1]
            p1_tgt[pos1] = act_l["tgt_slot"][m1]
            p1_pct[pos1] = act_l["pct_bucket"][m1]
            p1_sel[pos1] = act_l["sel_bits"][m1]
        if np.any(m2):
            pos2 = l_pos_arr[m2]
            p2_tgt[pos2] = act_l["tgt_slot"][m2]
            p2_pct[pos2] = act_l["pct_bucket"][m2]
            p2_sel[pos2] = act_l["sel_bits"][m2]

        if len(pfsp_pos) > 0 and opp_models:
            pfsp_grps = env_opp_grp[pfsp_envs]
            pfsp_opp_pl = 3 - pfsp_pl
            pfsp_opp_obs = np.where(pfsp_opp_pl == 1, pfsp_pos, K + pfsp_pos)
            for g_idx, om in enumerate(opp_models):
                gm = pfsp_grps == g_idx
                if not np.any(gm):
                    continue
                g_obs = pfsp_opp_obs[gm]
                g_pos = pfsp_pos[gm]
                g_pl = pfsp_opp_pl[gm]
                use_greedy = (g_idx % 2 == 0)
                act_o = _batched_gen7_act(
                    om,
                    obs,
                    g_obs.astype(np.int64, copy=False),
                    device,
                    max_p,
                    temperature=opp_temperature,
                    greedy=use_greedy,
                    margin_hold=True,
                    need_value=False,
                )
                om1 = g_pl == 1
                om2 = ~om1
                if np.any(om1):
                    op1 = g_pos[om1]
                    p1_tgt[op1] = act_o["tgt_slot"][om1]
                    p1_pct[op1] = act_o["pct_bucket"][om1]
                    p1_sel[op1] = act_o["sel_bits"][om1]
                if np.any(om2):
                    op2 = g_pos[om2]
                    p2_tgt[op2] = act_o["tgt_slot"][om2]
                    p2_pct[op2] = act_o["pct_bucket"][om2]
                    p2_sel[op2] = act_o["sel_bits"][om2]

        prev_phi_p1 = vec_env.phi_p1[active_envs].copy()
        res = vec_env.step_both_seats(
            p1_tgt, p1_pct, p1_sel, obs["f_ids"][:K], obs["f_cnts"][:K],
            p2_tgt, p2_pct, p2_sel, obs["f_ids"][K:], obs["f_cnts"][K:],
            active_indices=active_envs,
        )
        done_arr = res["done"]
        win_arr = res["winner"]
        tick_arr = res["tick"]
        phi_next_p1 = res["phi_p1"]

        stats["ticks_total"] += K
        M = int(len(l_obs_arr))
        if M > 0:
            r0, r1 = cursor, cursor + M
            cursor = r1
            sids_arr = stream_id_lookup[l_env_arr, l_seat_arr - 1]
            sign_arr = np.where(m1, 1.0, -1.0).astype(np.float32)
            phi_prev_arr = prev_phi_p1[l_pos_arr].astype(np.float32) * sign_arr
            phi_next_arr = phi_next_p1[l_pos_arr].astype(np.float32) * sign_arr
            is_done_arr = done_arr[l_pos_arr] != 0
            win_l = win_arr[l_pos_arr]
            tick_l = tick_arr[l_pos_arr].astype(np.float32)

            sp_fac = speed_bonus * np.maximum(0.0, 1.0 - tick_l / max(1.0, float(eff_max_ticks)))
            term_r = np.where(win_l == l_seat_arr, 1.0 + sp_fac, np.where(win_l == 0, 0.0, -1.0 - sp_fac)).astype(np.float32)
            step_r = np.where(
                is_done_arr,
                pbrs_coef * (0.0 - phi_prev_arr) + term_r,
                pbrs_coef * (gamma * phi_next_arr - phi_prev_arr),
            ).astype(np.float32)

            if np.any(m1):
                stats["sends"] += int(res["sends_p1"][l_pos_arr[m1]].sum())
                stats["redirs"] += int(res["redirs_p1"][l_pos_arr[m1]].sum())
            if np.any(m2):
                stats["sends"] += int(res["sends_p2"][l_pos_arr[m2]].sum())
                stats["redirs"] += int(res["redirs_p2"][l_pos_arr[m2]].sum())

            buf_tok[r0:r1, :cur_t] = obs["tok"][l_obs_arr]
            buf_coords[r0:r1, :cur_t] = obs["coords"][l_obs_arr]
            buf_ftgt[r0:r1, :cur_t] = obs["ftgt"][l_obs_arr]
            buf_tok_mask[r0:r1, :cur_t] = obs["tok_mask"][l_obs_arr]
            buf_planet_mask[r0:r1] = obs["planet_mask"][l_obs_arr]
            buf_legal_tgt[r0:r1] = obs["legal_tgt"][l_obs_arr]
            buf_glob[r0:r1] = obs["glob"][l_obs_arr]
            buf_act_idx[r0:r1] = act_l["act_idx"]
            buf_pct_bucket[r0:r1] = act_l["pct_bucket"]
            buf_has_pct[r0:r1] = act_l["has_pct"] != 0
            buf_has_policy[r0:r1] = act_l["has_policy"] != 0
            buf_sel_t[r0:r1, :cur_t] = act_l["sel_bits"]
            buf_sel_ex[r0:r1, :cur_t] = act_l["sel_ex"]
            buf_legal_s[r0:r1, :cur_t] = act_l["legal_sel"] != 0
            buf_old_lp_act[r0:r1] = act_l["lp_act"]
            buf_old_lp_pct[r0:r1] = act_l["lp_pct"]
            buf_old_lp_sel[r0:r1, :cur_t] = act_l["lp_sel"]
            buf_val[r0:r1] = act_l["val"]
            buf_reward[r0:r1] = step_r
            buf_done[r0:r1] = is_done_arr
            buf_sid[r0:r1] = sids_arr
            buf_group_id[r0:r1] = stream_group_ids[sids_arr]
            tick_meta.append((sids_arr, r0, r1))

            if np.any(is_done_arr):
                done_sids = sids_arr[is_done_arr]
                done_win = win_l[is_done_arr]
                done_seat = l_seat_arr[is_done_arr]
                wdl_done = np.where(done_win == done_seat, 2, np.where(done_win == 0, 1, 0)).astype(np.int64)
                stream_done[done_sids] = True
                stream_wdl[done_sids] = wdl_done
                stream_has_wdl[done_sids] = True

        done_pos = np.flatnonzero(done_arr != 0)
        if len(done_pos) > 0:
            for pos_raw in done_pos:
                pos = int(pos_raw)
                e = int(active_envs[pos])
                stats["games"] += 1
                stats["ep_len_sum"] += int(tick_arr[pos])
                if env_is_pfsp[e]:
                    stats["pfsp_games"] += 1
                    pl = int(env_learner_seat[e])
                    sid = opp_snap_ids[int(env_opp_grp[e])]
                    w = int(win_arr[pos])
                    acc = stats["pfsp_by_snap"][sid]
                    if w == pl:
                        stats["pfsp_w"] += 1
                        acc[0] += 1
                    elif w == 0:
                        stats["pfsp_d"] += 1
                        acc[1] += 1
                    else:
                        stats["pfsp_l"] += 1
                        acc[2] += 1
                else:
                    stats["sp_games"] += 1
            active_envs = active_envs[done_arr == 0]

    # Exact vectorized GAE across all completed streams (and value bootstrap if any hit rollout cap)
    next_v = np.zeros(n_streams, dtype=np.float32)
    if len(active_envs) > 0:
        obs_rem = vec_env.extract_both_seats(trim_fleets=True, active_indices=active_envs)
        K_rem = int(len(active_envs))
        rem_rows: List[int] = []
        rem_sids: List[int] = []
        for pos, e_raw in enumerate(active_envs):
            e = int(e_raw)
            if not env_is_pfsp[e]:
                rem_rows.extend([pos, K_rem + pos])
                rem_sids.extend([int(stream_id_lookup[e, 0]), int(stream_id_lookup[e, 1])])
            else:
                pl = int(env_learner_seat[e])
                rem_rows.append(pos if pl == 1 else K_rem + pos)
                rem_sids.append(int(stream_id_lookup[e, pl - 1]))
        bvals = _batched_gen7_value(model, obs_rem, np.asarray(rem_rows, dtype=np.int64), device)
        for s_id, bv in zip(rem_sids, bvals):
            if not stream_done[s_id]:
                next_v[s_id] = float(bv)

    buf_adv = np.empty(cursor, dtype=np.float32)
    buf_ret = np.empty(cursor, dtype=np.float32)
    gae = np.zeros(n_streams, dtype=np.float32)
    for sids_arr, r0, r1 in reversed(tick_meta):
        r = buf_reward[r0:r1]
        v = buf_val[r0:r1]
        m = 1.0 - buf_done[r0:r1].astype(np.float32)
        nv = next_v[sids_arr]
        delta = r + gamma * nv * m - v
        g_cur = delta + gamma * gae_lambda * m * gae[sids_arr]
        buf_adv[r0:r1] = g_cur
        buf_ret[r0:r1] = g_cur + v
        gae[sids_arr] = g_cur
        next_v[sids_arr] = v

    sids_used = buf_sid[:cursor]
    out_buf = Gen7TensorBuffer(
        max_p=max_p,
        max_t=obs_max_t,
        tok=buf_tok[:cursor, :obs_max_t],
        coords=buf_coords[:cursor, :obs_max_t],
        ftgt=buf_ftgt[:cursor, :obs_max_t],
        tok_mask=buf_tok_mask[:cursor, :obs_max_t],
        planet_mask=buf_planet_mask[:cursor],
        legal_tgt=buf_legal_tgt[:cursor],
        glob=buf_glob[:cursor],
        act_idx=buf_act_idx[:cursor],
        pct_bucket=buf_pct_bucket[:cursor],
        has_pct=buf_has_pct[:cursor],
        has_policy=buf_has_policy[:cursor],
        sel_t=buf_sel_t[:cursor, :obs_max_t],
        sel_ex=buf_sel_ex[:cursor, :obs_max_t],
        legal_s=buf_legal_s[:cursor, :obs_max_t],
        old_lp_act=buf_old_lp_act[:cursor],
        old_lp_pct=buf_old_lp_pct[:cursor],
        old_lp_sel=buf_old_lp_sel[:cursor, :obs_max_t],
        adv=buf_adv,
        ret=buf_ret,
        wdl=stream_wdl[sids_used],
        has_wdl=stream_has_wdl[sids_used],
        group_id=buf_group_id[:cursor],
    )

    for sid, (w, d, l) in stats["pfsp_by_snap"].items():
        if w + d + l > 0:
            pfsp_pool.update_wr(sid, w, d, l)

    return out_buf, stats, seed_cursor


# ---------------------------------------------------------------------------
# Stage 1: Main GPU-Batched PFSP Self-Play Trainer
# ---------------------------------------------------------------------------


def train_selfplay(
    *,
    out_path: str | Path = "checkpoints/galcon_gen7_pure.pt",
    league_dir: str | Path = "outputs/gen7_league",
    init_ckpt: Optional[str | Path] = None,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 3,
    dim_ff: int = 256,
    iters: int = 100,
    schedule_total_iters: int = 0,
    max_hours: float = 0.0,
    n_envs: int = 128,
    rollout_steps: int = 240,
    cpp_threads: int = 8,
    ppo_epochs: int = 3,
    batch_size: int = 512,
    lr: float = 2.5e-4,
    lr_end: float = 5.0e-5,
    ent_coef_start: float = 0.008,
    ent_coef_end: float = 0.002,
    clip_eps: float = 0.20,
    target_kl: float = 0.03,
    val_coef: float = 0.50,
    pbrs_coef: float = 0.25,
    temperature: float = 1.0,
    selfplay_frac: float = 0.45,
    pfsp_k_opps: int = 4,
    max_pool_size: int = 24,
    snap_every_iters: int = 10,
    s16_frac: float = 0.22,
    noredir_frac: float = 0.0,
    anchor_episodes: int = 0,
    anchor_every_iters: int = 2,
    anchor_workers: int = 4,
    seed_base: int = 100000,
    arena_root: Path = DEFAULT_ARENA_ROOT,
    drop_opening: bool = False,
    tb_dir: Optional[str | Path] = None,
    device: str | torch.device = "auto",
    on_iter_end: Optional[Any] = None,
) -> Path:
    """Run Stage 1 High-Throughput GPU-Batched PFSP Pure Self-Play League PPO."""
    t_start = time.time()
    dev = _resolve_device(device)
    l_dir = Path(league_dir)
    l_dir.mkdir(parents=True, exist_ok=True)
    out_p = Path(out_path)
    state_ckpt = l_dir / "trainer_state.pt"

    pfsp_pool = PFSPPool(l_dir, max_pool_size=max_pool_size)

    opening_model: Optional[GalconGen7Transformer] = None
    noredir_model: Optional[GalconGen7Transformer] = None
    swap_t = GEN7_OPENING_SWAP_T
    start_iter = 0
    total_games = 0
    seed_cursor = int(seed_base)
    meta: Dict[str, Any] = {}

    if init_ckpt and Path(init_ckpt).is_file():
        main_model, opening_model, noredir_model, swap_t, meta = load_gen7_bundle(init_ckpt, device="cpu")
        start_iter = int(meta.get("iter", 0))
        total_games = int(meta.get("total_games", 0))
        seed_cursor = int(meta.get("seed_cursor", seed_base))
    elif state_ckpt.is_file():
        st_blob = torch.load(str(state_ckpt), map_location="cpu", weights_only=False)
        cfg = dict(st_blob["model_config"])
        cfg.pop("model_class", None)
        main_model = GalconGen7Transformer(**cfg)
        main_model.load_state_dict(st_blob["model_state_dict"])
        if st_blob.get("opening_state_dict") is not None:
            ocfg = dict(st_blob.get("opening_model_config", st_blob["model_config"]))
            ocfg.pop("model_class", None)
            opening_model = GalconGen7Transformer(**ocfg)
            opening_model.load_state_dict(st_blob["opening_state_dict"])
        start_iter = int(st_blob.get("iter", 0))
        total_games = int(st_blob.get("total_games", 0))
        seed_cursor = int(st_blob.get("seed_cursor", seed_base))
        meta = dict(st_blob.get("meta", {}))
    else:
        main_model = build_galcon_gen7_transformer(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, dim_ff=dim_ff, dropout=0.0
        )

    if drop_opening and opening_model is not None:
        print("[gen7 selfplay] --drop-opening active: cleared stale opening_model; training unified net.", flush=True)
        opening_model = None

    main_model.to(dev)
    opt = _build_adamw(main_model.parameters(), lr=float(lr), weight_decay=1e-4, device=dev)
    if state_ckpt.is_file() and not init_ckpt:
        try:
            st_blob = torch.load(str(state_ckpt), map_location="cpu", weights_only=False)
            if "opt_state_dict" in st_blob:
                opt.load_state_dict(st_blob["opt_state_dict"])
        except Exception as exc:
            print(f"[gen7 selfplay] Optimizer state load fallback ({exc}); re-initializing AdamW.", flush=True)

    tb_writer = _open_tb_writer(tb_dir)
    opp_model_cache: Dict[str, Tuple[int, GalconGen7Transformer]] = {}

    n_params = sum(p.numel() for p in main_model.parameters())
    active_anchors = _resolve_gen7_anchors(arena_root)
    use_anchors = bool(anchor_episodes > 0 and len(active_anchors) > 0)
    anc_names = ",".join(a.split(":", 1)[-1] for a in active_anchors)

    print(
        f"[gen7 selfplay] L={main_model.n_layers} D={main_model.d_model} ({n_params:,} params) | "
        f"device={dev} | envs={n_envs} x {rollout_steps}t | ppo_ep={ppo_epochs} bs={batch_size} | "
        f"lr={lr:.1e}->{lr_end:.1e} ent={ent_coef_start:.4f}->{ent_coef_end:.4f} | "
        f"sp_frac={selfplay_frac:.2f} {pfsp_pool.summary_str()} | anchors={anchor_episodes if use_anchors else 0}"
        f"{f' [{anc_names}]' if use_anchors else ''} | "
        f"start_iter={start_iter} prior_games={total_games:,}",
        flush=True,
    )

    if len(pfsp_pool) == 0:
        pfsp_pool.add_snapshot(main_model, opening_model=opening_model, iter_idx=start_iter, total_games=total_games, pinned=True, tag="init")

    anc_ckpt_tmp = l_dir / "anchor_cur.pt"
    rng = random.Random(seed_cursor + 1337)

    try:
        with Gen7VecEnv(n_envs=n_envs, max_p=26, max_f=GEN7_MAX_FLEETS, n_threads=cpp_threads) as vec_env:
            with contextlib.ExitStack() as stack:
                anc_ex: Optional[ProcessPoolExecutor] = (
                    stack.enter_context(ProcessPoolExecutor(max_workers=max(1, int(anchor_workers)), mp_context=_mp_context_for_workers()))
                    if (use_anchors and int(anchor_workers) > 1)
                    else None
                )

                for local_it in range(1, int(iters) + 1):
                    if float(max_hours) > 0.0 and local_it > 1 and (time.time() - t_start) / 3600.0 >= float(max_hours):
                        print(f"[gen7 selfplay] Reached {max_hours:.2f}h cap after {local_it - 1} iters; stopping cleanly.", flush=True)
                        break

                    it = start_iter + local_it
                    t0 = time.perf_counter()
                    if int(schedule_total_iters) > 0:
                        prog = min(1.0, float(it - 1) / max(1.0, float(int(schedule_total_iters) - 1)))
                    else:
                        prog = min(1.0, float(local_it - 1) / max(1.0, float(iters - 1)))
                    cur_lr = float(lr_end) + 0.5 * (float(lr) - float(lr_end)) * (1.0 + math.cos(math.pi * prog))
                    cur_ent = float(ent_coef_start) + (float(ent_coef_end) - float(ent_coef_start)) * prog
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr

                    # 1. GPU-Batched Self-Play + PFSP Rollout (directly into compact Gen7TensorBuffer)
                    t_r0 = time.perf_counter()
                    roll_buf, r_stats, seed_cursor = collect_gpu_selfplay_rollout(
                        vec_env,
                        main_model,
                        pfsp_pool,
                        device=dev,
                        rollout_steps=rollout_steps,
                        selfplay_frac=selfplay_frac,
                        pfsp_k_opps=pfsp_k_opps,
                        s16_frac=s16_frac,
                        noredir_frac=noredir_frac,
                        temperature=temperature,
                        pbrs_coef=pbrs_coef,
                        seed_cursor=seed_cursor,
                        rng=rng,
                        opp_model_cache=opp_model_cache,
                    )
                    dt_roll = time.perf_counter() - t_r0

                    # 2. Optional High-Tier Anchor Sparring (fast classic bots + our own Gen 6 champions; strictly zero wafflenn!)
                    anc_str = ""
                    anc_games = 0
                    anc_wr_val: Optional[float] = None
                    train_buf = roll_buf
                    if use_anchors and (local_it % max(1, int(anchor_every_iters)) == 0):
                        save_gen7_checkpoint(anc_ckpt_tmp, main_model, opening_model=opening_model, opening_swap_t=swap_t)
                        n_anc = int(anchor_episodes)
                        n_pairs = max(1, (n_anc + 1) // 2)
                        ep_list: List[Dict[str, Any]] = []
                        for pi in range(n_pairs):
                            opp_s = active_anchors[(it * 7 + pi) % len(active_anchors)]
                            is_s16 = (pi % 5 == 0)
                            sd = seed_cursor
                            seed_cursor += 1
                            for seat in (1, 2):
                                if len(ep_list) >= n_anc:
                                    break
                                ep_list.append(
                                    {
                                        "seed": sd,
                                        "seat": seat,
                                        "opp_spec": opp_s,
                                        "num_planets": 16 if is_s16 else 26,
                                        "width": 480.0 if is_s16 else 618.0,
                                        "height": 320.0 if is_s16 else 412.0,
                                        "max_ticks": 240,
                                        "allow_redirect": True,
                                    }
                                )
                        nw = max(1, int(anchor_workers))
                        chunks = _pack_anchor_chunks(ep_list, nw)
                        tasks = [
                            {
                                "ckpt_path": str(anc_ckpt_tmp),
                                "episodes": ch,
                                "arena_root": str(arena_root),
                                "temperature": float(temperature),
                                "pbrs_coef": float(pbrs_coef),
                            }
                            for ch in chunks
                        ]
                        if anc_ex is None:
                            anc_outs = [_anchor_rollout_worker(tk) for tk in tasks]
                        else:
                            anc_outs = [f.result() for f in as_completed([anc_ex.submit(_anchor_rollout_worker, tk) for tk in tasks])]
                        aw = ad = al = 0
                        anc_tr_all: List[Dict[str, Any]] = []
                        for tr_a, st_a in anc_outs:
                            anc_tr_all.extend(tr_a)
                            aw += st_a["wins"]
                            ad += st_a["draws"]
                            al += st_a["losses"]
                        if anc_tr_all:
                            anc_buf = _pack_dict_transitions_to_buffer(anc_tr_all, min_max_p=roll_buf.max_p)
                            train_buf = Gen7TensorBuffer.concat([roll_buf, anc_buf])
                        anc_games = aw + ad + al
                        anc_wr_val = 100.0 * (aw + 0.5 * ad) / max(1, anc_games)
                        anc_str = f" anc={aw}-{ad}-{al}({anc_wr_val:4.1f}%)"

                    # 3. Un-leashed Clipped PPO Update on GPU (single upload + GPU minibatch slicing)
                    t_u0 = time.perf_counter()
                    upd = _ppo_update_gen7(
                        main_model,
                        opt,
                        train_buf,
                        ppo_epochs=ppo_epochs,
                        batch_size=batch_size,
                        clip_eps=clip_eps,
                        ent_coef=cur_ent,
                        val_coef=val_coef,
                        target_kl=target_kl,
                        temperature=temperature,
                        train_value=True,
                        device=dev,
                    )
                    dt_upd = time.perf_counter() - t_u0

                    iter_games = int(r_stats["games"]) + anc_games
                    total_games += iter_games
                    dt_tot = time.perf_counter() - t0
                    g_per_min = iter_games * 60.0 / max(0.05, dt_tot)
                    t_per_sec = float(r_stats["ticks_total"]) / max(0.05, dt_roll)
                    mean_len = float(r_stats["ep_len_sum"]) / max(1, int(r_stats["games"]))
                    pfsp_tot = int(r_stats["pfsp_w"] + r_stats["pfsp_d"] + r_stats["pfsp_l"])
                    pfsp_wr = 100.0 * (r_stats["pfsp_w"] + 0.5 * r_stats["pfsp_d"]) / max(1, pfsp_tot) if pfsp_tot > 0 else 50.0
                    snd_pt = float(r_stats["sends"]) / max(1, len(train_buf))
                    rdr_pt = float(r_stats["redirs"]) / max(1, len(train_buf))

                    if tb_writer is not None:
                        tb_writer.add_scalar("train/policy_loss", float(upd["pol"]), total_games)
                        tb_writer.add_scalar("train/value_loss", float(upd["val"]), total_games)
                        tb_writer.add_scalar("train/approx_kl", float(upd["kl"]), total_games)
                        tb_writer.add_scalar("train/clip_frac", float(upd["clip"]), total_games)
                        tb_writer.add_scalar("train/ent_act", float(upd["ent_act"]), total_games)
                        tb_writer.add_scalar("train/ent_sel", float(upd["ent_sel"]), total_games)
                        tb_writer.add_scalar("train/lr", float(cur_lr), total_games)
                        tb_writer.add_scalar("train/early_stop", float(upd.get("early_stop", 0)), total_games)
                        tb_writer.add_scalar("league/pfsp_wr", float(pfsp_wr), total_games)
                        if anc_wr_val is not None:
                            tb_writer.add_scalar("league/anchor_wr", float(anc_wr_val), total_games)
                        tb_writer.add_scalar("league/ep_len", float(mean_len), total_games)
                        tb_writer.add_scalar("league/sends_per_tick", float(snd_pt), total_games)
                        tb_writer.add_scalar("league/redirs_per_tick", float(rdr_pt), total_games)
                        tb_writer.add_scalar("perf/games_per_min", float(g_per_min), total_games)
                        tb_writer.add_scalar("perf/env_ticks_per_sec", float(t_per_sec), total_games)
                        tb_writer.add_scalar("perf/dt_roll_s", float(dt_roll), total_games)
                        tb_writer.add_scalar("perf/dt_upd_s", float(dt_upd), total_games)
                        if local_it % 5 == 0 or local_it == int(iters):
                            tb_writer.flush()

                    # 4. Periodic League Snapshot Promotion & Atomic State Save
                    snap_note = ""
                    if int(snap_every_iters) > 0 and (local_it % int(snap_every_iters) == 0):
                        pin = (total_games // 50000) > ((total_games - iter_games) // 50000)
                        ent_s = pfsp_pool.add_snapshot(
                            main_model,
                            opening_model=opening_model,
                            iter_idx=it,
                            total_games=total_games,
                            pinned=pin,
                            tag=f"it{it}",
                        )
                        snap_note = f" +snap#{ent_s['id']}"

                    meta_cur = {
                        **meta,
                        "stage": "gen7_selfplay",
                        "iter": it,
                        "total_games": total_games,
                        "seed_cursor": seed_cursor,
                        "arch": f"L{main_model.n_layers}_D{main_model.d_model}",
                    }
                    if local_it % max(1, min(5, int(snap_every_iters))) == 0 or local_it == int(iters):
                        save_gen7_checkpoint(
                            out_p,
                            main_model,
                            opening_model=opening_model,
                            noredir_model=noredir_model,
                            opening_swap_t=swap_t,
                            meta=meta_cur,
                            fp16=True,
                        )
                        tmp_st = state_ckpt.with_suffix(".tmp")
                        torch.save(
                            {
                                "model_config": dict(main_model.config),
                                "model_state_dict": {k: v.detach().cpu() for k, v in main_model.state_dict().items()},
                                "opening_model_config": dict(opening_model.config) if opening_model is not None else None,
                                "opening_state_dict": {k: v.detach().cpu() for k, v in opening_model.state_dict().items()} if opening_model is not None else None,
                                "opt_state_dict": opt.state_dict(),
                                "iter": it,
                                "total_games": total_games,
                                "seed_cursor": seed_cursor,
                                "meta": meta_cur,
                            },
                            str(tmp_st),
                        )
                        tmp_st.replace(state_ckpt)

                    print(
                        f"[gen7 it {it:4d}] g={iter_games:3d} (tot={total_games:7,d} | {g_per_min:6.0f} g/m | {t_per_sec:6.0f} env-t/s) "
                        f"len={mean_len:5.1f} snd/t={snd_pt:.2f} rdr/t={rdr_pt:.2f} pfsp={pfsp_wr:4.1f}%({pfsp_tot}){anc_str} | "
                        f"pol={upd['pol']:+.3f} val={upd['val']:.3f} kl={upd['kl']:.4f} cl={upd['clip']:.2f} "
                        f"ent={upd['ent_act']:.2f}/{upd['ent_sel']:.2f} lr={cur_lr:.1e} ({dt_roll:.1f}s+{dt_upd:.1f}s){snap_note}",
                        flush=True,
                    )

                    if on_iter_end is not None:
                        stop_req = on_iter_end(it, total_games, out_p, pfsp_pool, main_model, opening_model)
                        if stop_req:
                            break
    finally:
        if tb_writer is not None:
            try:
                tb_writer.flush()
                tb_writer.close()
            except Exception:
                pass
        opp_model_cache.clear()

    pfsp_pool.save()
    return out_p


# ---------------------------------------------------------------------------
# Stage 2: Dedicated Opening Specialist (t < 10.0s) GPU-Batched RL Trainer
# ---------------------------------------------------------------------------


def train_opening_specialist(
    *,
    init_ckpt: str | Path,
    out_path: str | Path = "checkpoints/galcon_gen7_pure.pt",
    league_dir: str | Path = "outputs/gen7_league",
    iters: int = 40,
    n_envs: int = 128,
    cpp_threads: int = 8,
    ppo_epochs: int = 3,
    batch_size: int = 512,
    lr: float = 2.0e-4,
    ent_coef: float = 0.004,
    clip_eps: float = 0.20,
    target_kl: float = 0.03,
    pbrs_coef: float = 0.25,
    temperature: float = 1.0,
    s16_frac: float = 0.22,
    seed_base: int = 500000,
    device: str | torch.device = "auto",
) -> Path:
    """Train dedicated ``opening_model`` (ticks ``0..39``, ``t < 10.0s``) at full LR with frozen ``main_model``."""
    dev = _resolve_device(device)
    main_model, prev_open, noredir_model, swap_t, meta = load_gen7_bundle(init_ckpt, device="cpu")
    opening_model = copy.deepcopy(prev_open) if prev_open is not None else copy.deepcopy(main_model)
    main_model.to(dev).eval()
    opening_model.to(dev).eval()

    opt = torch.optim.AdamW(opening_model.parameters(), lr=float(lr), weight_decay=1e-4)
    pfsp_pool = PFSPPool(league_dir)
    rng = random.Random(int(seed_base))
    open_ticks = int(round(swap_t / 0.25))  # 40 ticks for 10.0s at 4Hz
    seed_cursor = int(seed_base)
    max_ticks = 240

    print(
        f"[gen7 opening] Training dedicated opening_model (ticks < {open_ticks}) at full lr={lr:.1e} | "
        f"device={dev} | envs={n_envs} | {pfsp_pool.summary_str()}",
        flush=True,
    )

    with Gen7VecEnv(n_envs=n_envs, max_p=26, max_f=GEN7_MAX_FLEETS, n_threads=cpp_threads) as vec_env:
        B = vec_env.n_envs
        max_p = vec_env.max_p
        p1_rows = np.arange(0, B, dtype=np.int64)
        p2_rows = np.arange(B, 2 * B, dtype=np.int64)
        all_rows = np.arange(0, 2 * B, dtype=np.int64)

        for it in range(1, int(iters) + 1):
            t0 = time.perf_counter()
            specs = [
                make_env_spec(seed_cursor + i, is_s16=(rng.random() < s16_frac), allow_redirect=True, max_ticks=max_ticks)
                for i in range(B)
            ]
            seed_cursor += B
            vec_env.reset_all(specs)

            # Seat 1 uses candidate opening_model (stochastic); Seat 2 uses main_model (or PFSP snapshot) for opening
            opp_open_model = main_model
            if len(pfsp_pool) > 0 and it % 2 == 0:
                snaps = pfsp_pool.sample_opponents(1, rng)
                if snaps:
                    om, oo, _, _, _ = load_gen7_bundle(snaps[0]["path"], device=dev)
                    opp_open_model = oo if oo is not None else om

            # Alternate learner seat symmetry: first half Seat 1 = learner, second half Seat 2 = learner
            half = B // 2
            learner_rows = np.concatenate([p1_rows[:half], p2_rows[half:]], axis=0)
            opp_rows = np.concatenate([p2_rows[:half], p1_rows[half:]], axis=0)
            learner_seats = [1] * half + [2] * (B - half)

            streams: List[List[Dict[str, Any]]] = [[] for _ in range(B)]
            active = np.ones(B, dtype=np.bool_)

            # Phase 1: Opening ticks [0 .. open_ticks - 1]
            for _tk in range(open_ticks):
                if not np.any(active):
                    break
                obs = vec_env.extract_both_seats(trim_fleets=True)
                cur_t = int(obs["cur_t"])
                act_l = _batched_gen7_act(
                    opening_model,
                    obs,
                    learner_rows,
                    dev,
                    max_p,
                    temperature=temperature,
                    greedy=False,
                    need_value=True,
                    value_model=main_model,  # Use calibrated main_model WDL critic for opening GAE!
                )
                act_o = _batched_gen7_act(
                    opp_open_model,
                    obs,
                    opp_rows,
                    dev,
                    max_p,
                    temperature=0.7,
                    greedy=(it % 2 == 1),
                    margin_hold=True,
                    need_value=False,
                )

                p1_tgt = np.full(B, -1, dtype=np.int32)
                p1_pct = np.full(B, 9, dtype=np.int32)
                p1_sel = np.zeros((B, cur_t), dtype=np.uint8)
                p2_tgt = np.full(B, -1, dtype=np.int32)
                p2_pct = np.full(B, 9, dtype=np.int32)
                p2_sel = np.zeros((B, cur_t), dtype=np.uint8)

                for e in range(B):
                    if not active[e]:
                        continue
                    if learner_seats[e] == 1:
                        p1_tgt[e], p1_pct[e], p1_sel[e] = act_l["tgt_slot"][e], act_l["pct_bucket"][e], act_l["sel_bits"][e]
                        p2_tgt[e], p2_pct[e], p2_sel[e] = act_o["tgt_slot"][e], act_o["pct_bucket"][e], act_o["sel_bits"][e]
                    else:
                        p2_tgt[e], p2_pct[e], p2_sel[e] = act_l["tgt_slot"][e], act_l["pct_bucket"][e], act_l["sel_bits"][e]
                        p1_tgt[e], p1_pct[e], p1_sel[e] = act_o["tgt_slot"][e], act_o["pct_bucket"][e], act_o["sel_bits"][e]

                prev_phi_p1 = vec_env.phi_p1.copy()
                res = vec_env.step_both_seats(
                    p1_tgt, p1_pct, p1_sel, obs["f_ids"][:B], obs["f_cnts"][:B],
                    p2_tgt, p2_pct, p2_sel, obs["f_ids"][B:], obs["f_cnts"][B:],
                )
                for e in range(B):
                    if not active[e]:
                        continue
                    pl = learner_seats[e]
                    is_done = bool(res["done"][e])
                    phi_prev = float(prev_phi_p1[e]) if pl == 1 else -float(prev_phi_p1[e])
                    phi_next = float(res["phi_p1"][e]) if pl == 1 else -float(res["phi_p1"][e])
                    step_r = pbrs_coef * ((0.0 if is_done else 0.99 * phi_next) - phi_prev)
                    streams[e].append(
                        _pack_stream_step(obs, act_l, int(learner_rows[e]), e, max_p, step_r, is_done, "open")
                    )
                    if is_done:
                        active[e] = False

            # Record handoff value V_main(s_40) right at tick 40
            obs_40 = vec_env.extract_both_seats(trim_fleets=True)
            v_40 = _batched_gen7_value(main_model, obs_40, learner_rows, dev)

            # Phase 2: Play out remaining game with frozen main_model greedily (compacting finished envs)
            act_envs = np.flatnonzero(active)
            for _tk in range(open_ticks, max_ticks):
                K_a = int(len(act_envs))
                if K_a == 0:
                    break
                obs = vec_env.extract_both_seats(trim_fleets=True, active_indices=act_envs)
                act_all = _batched_gen7_act(
                    main_model,
                    obs,
                    np.arange(0, 2 * K_a, dtype=np.int64),
                    dev,
                    max_p,
                    greedy=True,
                    margin_hold=True,
                    need_value=False,
                )
                res = vec_env.step_both_seats(
                    act_all["tgt_slot"][:K_a], act_all["pct_bucket"][:K_a], act_all["sel_bits"][:K_a],
                    obs["f_ids"][:K_a], obs["f_cnts"][:K_a],
                    act_all["tgt_slot"][K_a:], act_all["pct_bucket"][K_a:], act_all["sel_bits"][K_a:],
                    obs["f_ids"][K_a:], obs["f_cnts"][K_a:],
                    active_indices=act_envs,
                )
                act_envs = act_envs[res["done"] == 0]

            # Compute exact opening returns blending final game outcome (0.75) + tick-40 main critic (0.25)
            w_cnt = d_cnt = l_cnt = 0
            all_tr: List[Dict[str, Any]] = []
            for e in range(B):
                seq = streams[e]
                if not seq:
                    continue
                pl = learner_seats[e]
                w = int(vec_env.winner[e])
                if w == pl:
                    outcome = 1.0
                    w_cnt += 1
                elif w == 0:
                    outcome = 0.0
                    d_cnt += 1
                else:
                    outcome = -1.0
                    l_cnt += 1
                # Handoff bootstrap at tick 40 combines true game result + smooth V_main(s_40)
                handoff_v = outcome if seq[-1]["done"] else (0.75 * outcome + 0.25 * float(v_40[e]))
                gae = 0.0
                next_v = handoff_v
                for t in range(len(seq) - 1, -1, -1):
                    st = seq[t]
                    if t == len(seq) - 1 and st["done"]:
                        delta = st["reward"] + outcome - st["val"]
                    else:
                        delta = st["reward"] + 0.99 * next_v - st["val"]
                    gae = delta + 0.99 * 0.95 * gae
                    st["adv"] = float(gae)
                    st["ret"] = float(gae + st["val"])
                    next_v = st["val"]
                all_tr.extend(seq)

            upd = _ppo_update_gen7(
                opening_model,
                opt,
                all_tr,
                ppo_epochs=ppo_epochs,
                batch_size=batch_size,
                clip_eps=clip_eps,
                ent_coef=ent_coef,
                val_coef=0.0,
                target_kl=target_kl,
                temperature=temperature,
                train_value=False,
                device=dev,
            )
            wr = 100.0 * (w_cnt + 0.5 * d_cnt) / max(1, B)
            dt = time.perf_counter() - t0
            print(
                f"[gen7 open {it:3d}/{iters}] {w_cnt:3d}-{d_cnt:2d}-{l_cnt:3d} ({wr:4.1f}%) | "
                f"n={upd['n']} pol={upd['pol']:+.3f} kl={upd['kl']:.4f} ent={upd['ent_act']:.2f}/{upd['ent_sel']:.2f} ({dt:.1f}s)",
                flush=True,
            )

    saved = save_gen7_checkpoint(
        out_path,
        main_model,
        opening_model=opening_model,
        noredir_model=noredir_model,
        opening_swap_t=swap_t,
        meta={**meta, "stage": "gen7_opening", "opening_iters": int(iters)},
        fp16=True,
    )
    # Keep trainer_state.pt synced with the newly trained opening_model so subsequent self-play blocks preserve it
    state_ckpt = Path(league_dir) / "trainer_state.pt"
    if state_ckpt.is_file():
        try:
            st_blob = torch.load(str(state_ckpt), map_location="cpu", weights_only=False)
            st_blob["opening_model_config"] = dict(opening_model.config)
            st_blob["opening_state_dict"] = {k: v.detach().cpu() for k, v in opening_model.state_dict().items()}
            tmp_st = state_ckpt.with_suffix(".tmp")
            torch.save(st_blob, str(tmp_st))
            tmp_st.replace(state_ckpt)
        except Exception:
            pass
    return saved


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Gen 7 GPU-Batched PFSP Pure Self-Play League Trainer.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("train_selfplay", help="Stage 1 GPU-batched PFSP pure self-play league PPO.")
    sp.add_argument("--out", default="checkpoints/galcon_gen7_pure.pt")
    sp.add_argument("--league-dir", default="outputs/gen7_league")
    sp.add_argument("--init", default="")
    sp.add_argument("--d-model", type=int, default=128)
    sp.add_argument("--n-heads", type=int, default=4)
    sp.add_argument("--n-layers", type=int, default=3)
    sp.add_argument("--dim-ff", type=int, default=256)
    sp.add_argument("--iters", type=int, default=100)
    sp.add_argument("--schedule-total-iters", type=int, default=0, help="Global horizon for smooth cross-block cosine LR & entropy decay (0 = per-call iters).")
    sp.add_argument("--max-hours", type=float, default=0.0)
    sp.add_argument("--envs", type=int, default=128)
    sp.add_argument("--rollout-steps", type=int, default=240)
    sp.add_argument("--cpp-threads", type=int, default=8)
    sp.add_argument("--ppo-epochs", type=int, default=3)
    sp.add_argument("--batch-size", type=int, default=512)
    sp.add_argument("--lr", type=float, default=2.5e-4)
    sp.add_argument("--lr-end", type=float, default=5.0e-5)
    sp.add_argument("--ent-start", type=float, default=0.008)
    sp.add_argument("--ent-end", type=float, default=0.002)
    sp.add_argument("--clip-eps", type=float, default=0.20)
    sp.add_argument("--target-kl", type=float, default=0.03)
    sp.add_argument("--val-coef", type=float, default=0.50)
    sp.add_argument("--pbrs-coef", type=float, default=0.25)
    sp.add_argument("--temperature", type=float, default=1.0)
    sp.add_argument("--selfplay-frac", type=float, default=0.45)
    sp.add_argument("--pfsp-k-opps", type=int, default=4)
    sp.add_argument("--max-pool-size", type=int, default=24)
    sp.add_argument("--snap-every", type=int, default=10)
    sp.add_argument("--s16-frac", type=float, default=0.22)
    sp.add_argument("--noredir-frac", type=float, default=0.0)
    sp.add_argument("--anchor-episodes", type=int, default=0)
    sp.add_argument("--anchor-every", type=int, default=2)
    sp.add_argument("--anchor-workers", type=int, default=4)
    sp.add_argument("--seed-base", type=int, default=100000)
    sp.add_argument("--arena-root", default=str(DEFAULT_ARENA_ROOT))
    sp.add_argument("--drop-opening", action="store_true", help="Clear any persisted opening_model on resume to train a single unified net.")
    sp.add_argument("--tb-dir", default="", help="Optional TensorBoard log directory for native tfevents scalar logging.")
    sp.add_argument("--device", default="auto")

    op = sub.add_parser("train_opening", help="Stage 2 Dedicated Opening Specialist (t < 10.0s) RL.")
    op.add_argument("--init", required=True)
    op.add_argument("--out", default="checkpoints/galcon_gen7_pure.pt")
    op.add_argument("--league-dir", default="outputs/gen7_league")
    op.add_argument("--iters", type=int, default=40)
    op.add_argument("--envs", type=int, default=128)
    op.add_argument("--cpp-threads", type=int, default=8)
    op.add_argument("--ppo-epochs", type=int, default=3)
    op.add_argument("--batch-size", type=int, default=512)
    op.add_argument("--lr", type=float, default=2.0e-4)
    op.add_argument("--ent-coef", type=float, default=0.004)
    op.add_argument("--clip-eps", type=float, default=0.20)
    op.add_argument("--target-kl", type=float, default=0.03)
    op.add_argument("--pbrs-coef", type=float, default=0.25)
    op.add_argument("--temperature", type=float, default=1.0)
    op.add_argument("--s16-frac", type=float, default=0.22)
    op.add_argument("--seed-base", type=int, default=500000)
    op.add_argument("--device", default="auto")

    args = ap.parse_args(argv)
    if args.cmd == "train_selfplay":
        train_selfplay(
            out_path=args.out,
            league_dir=args.league_dir,
            init_ckpt=args.init or None,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            dim_ff=args.dim_ff,
            iters=args.iters,
            schedule_total_iters=args.schedule_total_iters,
            max_hours=args.max_hours,
            n_envs=args.envs,
            rollout_steps=args.rollout_steps,
            cpp_threads=args.cpp_threads,
            ppo_epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            lr_end=args.lr_end,
            ent_coef_start=args.ent_start,
            ent_coef_end=args.ent_end,
            clip_eps=args.clip_eps,
            target_kl=args.target_kl,
            val_coef=args.val_coef,
            pbrs_coef=args.pbrs_coef,
            temperature=args.temperature,
            selfplay_frac=args.selfplay_frac,
            pfsp_k_opps=args.pfsp_k_opps,
            max_pool_size=args.max_pool_size,
            snap_every_iters=args.snap_every,
            s16_frac=args.s16_frac,
            noredir_frac=args.noredir_frac,
            anchor_episodes=args.anchor_episodes,
            anchor_every_iters=args.anchor_every,
            anchor_workers=args.anchor_workers,
            seed_base=args.seed_base,
            arena_root=Path(args.arena_root),
            drop_opening=bool(args.drop_opening),
            tb_dir=args.tb_dir or None,
            device=args.device,
        )
    elif args.cmd == "train_opening":
        train_opening_specialist(
            init_ckpt=args.init,
            out_path=args.out,
            league_dir=args.league_dir,
            iters=args.iters,
            n_envs=args.envs,
            cpp_threads=args.cpp_threads,
            ppo_epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            ent_coef=args.ent_coef,
            clip_eps=args.clip_eps,
            target_kl=args.target_kl,
            pbrs_coef=args.pbrs_coef,
            temperature=args.temperature,
            s16_frac=args.s16_frac,
            seed_base=args.seed_base,
            device=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
