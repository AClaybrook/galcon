"""Gen 8 High-Throughput Autoregressive Online ExIt + PPO Pure Self-Play Trainer.

Architecture & Training Principles (Strictly Zero ``wafflenn`` Distillation / Sparring):
1. **Stage 0 Self-Bootstrap (``bootstrap``):**
   Warm-starts ``GalconGen8Transformer`` in ~3-5 minutes from our OWN pure self-play champion
   ``checkpoints/galcon_gen7_pure.pt`` (``gen7_b61``, 1750.6 Pure / 1849.0 Search) upgraded with
   exact C++ lookahead opening splits, redirect-stripping, and ``HOLD`` overrides. Zero external
   neural networks!
2. **Stage 1 Online Playout-Cap ExIt + Multi-Step AR PPO (``train_selfplay``):**
   - **Exact Multi-Order AR Rollouts (``K <= 3`` opening, ``K <= 2`` midgame):**
     Runs lockstep C++ ``Gen8VecEnv`` games with GPU-batched autoregressive decoding and exact
     sequential ship deduction matching ``GalconSim.apply_orders``.
   - **Online Playout-Cap Expert Iteration (ExIt):**
     Evaluates ``C = 6`` vectorized candidates (``HOLD``, policy AR, redirect-stripped / k=1,
     alt top target, 2-target composite, and vectorized opening multi-neutral split / high-ROI
     snipe) on 100% of sampled opening ticks (``H = 16``) and 15% of midgame ticks (``H = 8``)
     via C++ ``sim_batch_lookahead_gen8`` + single GPU value pass.
     When ``Q(c*) > Q(a_pure) + margin``, trains with **Advantage-Filtered ExIt CE** (setting
     ``has_policy = 0`` so PPO never sees off-policy ratios) and **Bellman-blended WDL/MSE**
     value targets (``0.55 * z + 0.45 * V_search``).
   - **Symmetric Gate + Decoupled-Entropy PPO + Opening-Only Policy-Invariant PBRS:**
     Decoupled binary ``act_gate`` entropy (``0.004``) prevents ``HOLD`` collapse; tiny fleet
     secondary entropy (``0.002`` vs ``0.015`` for planets) prevents redirect spam; time-decayed
     telescopic PBRS (``t <= 15s -> 0 at 20s``) sharpens opening macro without polluting midgame
     value targets; KataGo ``aux_own`` / ``aux_prod`` / ``aux_margin`` teach long-horizon foresight.
   - **Stratified PFSP League + Own-Model & Classic Anchors:**
     Spars against historical Gen 8 snapshots plus ``waffleopt``, ``waffle``, ``hivemind``,
     ``sparkyn``, ``gen6_pure``, ``gen7_pure``, and ``gen7_search`` (strictly zero ``wafflenn``).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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
    GEN7_TOKEN_DIM,
    extract_gen7_state,
    load_gen7_bundle,
)
from galcon.gen7_train import (
    _batched_gen7_act,
    select_stratified_league_entries,
)
from galcon.gen8_model import (
    GEN8_AUX_HORIZONS,
    GEN8_GLOB_DIM,
    GEN8_MARGIN_HORIZONS,
    GEN8_MAX_FLEETS,
    GEN8_MAX_PLANETS,
    GEN8_MAX_SUBORDERS,
    GEN8_MIDGAME_K_MAX,
    GEN8_NUM_PCT_BUCKETS,
    GEN8_OPENING_K_MAX,
    GEN8_OPENING_SWAP_T,
    GEN8_PAIR_DIM,
    GEN8_TOKEN_DIM,
    GalconGen8Transformer,
    _extract_gen8_cpp_one,
    augment_gen8_batch,
    build_galcon_gen8_transformer,
    compute_dynamic_legal_targets,
    compute_gen8_sel_extra_batch,
    decode_gen8_suborders_to_orders,
    is_gen8_checkpoint,
    load_gen8_bundle,
    load_gen8_full_bundle,
    load_gen8_state_dict,
    save_gen8_checkpoint,
)
from galcon.gen8_vec_env import EnvSpec, Gen8VecEnv, gen7_potential, make_env_spec
from galcon.sim import NEUTRAL_SHIPS_MAX, GalconSim, Order, RedirOrder, SendOrder, TIE_EPS, generate_galcon_map


# ---------------------------------------------------------------------------
# Sparring Anchors (Strictly Zero wafflenn / Zero External NNs)
# ---------------------------------------------------------------------------

GEN8_ALGORITHMIC_ANCHORS: Tuple[str, ...] = (
    "arena:waffleopt",
    "arena:waffleopt",
    "arena:waffle",
    "arena:hivemind",
    "arena:sparkyn",
)

GEN8_OWN_MODEL_ANCHORS_GEN6: Tuple[str, ...] = (
    "ours:gen6_pure",
)

GEN8_OWN_MODEL_ANCHORS_GEN7: Tuple[str, ...] = (
    "ours:gen7_pure",    # 1750.6 Pure self-play champion
    "ours:gen7_search",  # 1849.0 Search self-play champion
    "ours:gen7_search",  # 2x weight on our strongest non-external sparring opponent
)

_ANCHOR_COST_WEIGHTS: Dict[str, float] = {
    "ours:gen7_search": 4.5,
    "ours:gen6_search": 4.0,
    "ours:gen7_pure": 1.8,
    "ours:gen6_pure": 1.6,
    "arena:hivemind": 2.0,
}

# Sampled opening ticks (0..36 = 0.0s..9.0s) where 100% of ExIt envs run H=16 lookahead
GEN8_EXIT_OPENING_TICKS = frozenset({0, 1, 2, 4, 6, 8, 12, 16, 20, 28, 36})


def _resolve_gen8_anchors(
    arena_root: Path = DEFAULT_ARENA_ROOT,
    *,
    include_own_models: bool = True,
    include_arena_anchors: bool = False,
    repo_root: Optional[Path] = None,
) -> Tuple[str, ...]:
    """Return active Gen 8 sparring anchors (100% pure self-play by default; zero external bots)."""
    anchors: List[str] = []
    if include_arena_anchors and arena_root.is_dir():
        anchors.extend(GEN8_ALGORITHMIC_ANCHORS)
    if include_own_models:
        root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
        if (root / "checkpoints" / "galcon_gen7_pure.pt").is_file():
            anchors.extend(GEN8_OWN_MODEL_ANCHORS_GEN7)
    for a in anchors:
        if "wafflenn" in a.lower():
            raise RuntimeError(f"External NN {a!r} is strictly forbidden in Gen 8 sparring anchors.")
        if (not include_arena_anchors) and a.lower().startswith("arena:"):
            raise RuntimeError(f"External arena anchor {a!r} forbidden when include_arena_anchors=False.")
    return tuple(anchors)


def _compile_targets_gen8(model: GalconGen8Transformer) -> List[nn.Module]:
    return [*model.layers, model.pair_mlp]


def _uncompile_gen8(model: GalconGen8Transformer) -> None:
    for m in _compile_targets_gen8(model):
        m._compiled_call_impl = None


def maybe_compile_gen8(
    model: GalconGen8Transformer,
    device: torch.device,
    enabled: bool,
    *,
    allow_cpu: bool = False,
) -> bool:
    """Optionally ``torch.compile`` the Gen 8 trunk (relational blocks + edge-bias MLP) in place.

    Uses ``nn.Module.compile`` so parameter names, checkpoints and optimizer state are unchanged.
    Runs a small warm-up ``encode``; on any compile error it reverts to eager and returns False.
    Only CUDA by default (Inductor on CPU needs a C++ toolchain and rarely pays off here).
    """
    if not enabled:
        return False
    if (device.type != "cuda" and not allow_cpu) or not hasattr(nn.Module, "compile"):
        print(f"[gen8 compile] skipped on {device.type}; using eager.", flush=True)
        return False
    try:
        for m in _compile_targets_gen8(model):
            m.compile(dynamic=True)
        B, T = 2, 24
        with torch.no_grad(), _amp_ctx(device):
            model.encode(
                torch.zeros((B, T, GEN8_TOKEN_DIM), device=device),
                torch.zeros((B, T, T, int(model.pair_dim)), device=device),
                torch.zeros((B, GEN8_GLOB_DIM), device=device),
                torch.ones((B, T), dtype=torch.bool, device=device),
            )
        print("[gen8 compile] torch.compile enabled for relational blocks + pair MLP.", flush=True)
        return True
    except Exception as exc:
        _uncompile_gen8(model)
        print(f"[gen8 compile] torch.compile failed ({exc}); reverted to eager.", flush=True)
        return False


def _build_gen8_optimizer(model: GalconGen8Transformer, lr: float) -> torch.optim.AdamW:
    """Build AdamW with dampened LR/weight-decay on shared ``sec_fleet_bias`` to stop redirect drift."""
    main_params: List[torch.nn.Parameter] = []
    fleet_bias_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "sec_fleet_bias":
            fleet_bias_params.append(p)
        else:
            main_params.append(p)
    groups: List[Dict[str, Any]] = [
        {"params": main_params, "lr": float(lr), "lr_mult": 1.0, "weight_decay": 1e-4},
    ]
    if fleet_bias_params:
        groups.append(
            {"params": fleet_bias_params, "lr": float(lr) * 0.1, "lr_mult": 0.1, "weight_decay": 1e-3}
        )
    return torch.optim.AdamW(groups)


def _sample_gen8_env_spec(
    rng: random.Random,
    *,
    s16_frac: float = 0.25,
    s20_frac: float = 0.0,
    max_ticks: int = 240,
) -> EnvSpec:
    u = rng.random()
    is_s16 = u < float(s16_frac)
    is_s20 = (not is_s16) and (u < float(s16_frac) + float(s20_frac))
    return make_env_spec(
        rng.randint(1, 2_000_000_000),
        is_s16=is_s16,
        is_s20=is_s20,
        allow_redirect=True,
        max_ticks=int(max_ticks),
    )


def _pack_anchor_chunks(episodes: Sequence[Dict[str, Any]], num_workers: int) -> List[List[Dict[str, Any]]]:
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
# Machine-Tier-Aware Scaling (Decoupled GPU VRAM + CPU Core Affinity)
# ---------------------------------------------------------------------------

_DEFAULT_GEN8_TIERS: Dict[str, Dict[str, Any]] = {
    "t4": {
        "envs": 48,
        "exit_envs": 12,
        "batch_size": 384,
        "ppo_epochs": 3,
        "iters_per_block": 25,
        "anchor_episodes": 8,
        "anchor_every": 4,
        "bootstrap_games": 128,
        "max_cpp_threads": 4,
        "max_anchor_workers": 2,
        "max_eval_workers": 4,
        "cpu_reserve": 0,
    },
    "l4": {
        "envs": 96,
        "exit_envs": 24,
        "batch_size": 768,
        "ppo_epochs": 3,
        "iters_per_block": 30,
        "anchor_episodes": 16,
        "anchor_every": 2,
        "bootstrap_games": 256,
        "max_cpp_threads": 8,
        "max_anchor_workers": 6,
        "max_eval_workers": 10,
        "cpu_reserve": 2,
    },
    "a100": {
        "envs": 144,
        "exit_envs": 32,
        "batch_size": 1024,
        "ppo_epochs": 3,
        "iters_per_block": 35,
        "anchor_episodes": 20,
        "anchor_every": 2,
        "bootstrap_games": 320,
        "max_cpp_threads": 8,
        "max_anchor_workers": 6,
        "max_eval_workers": 12,
        "cpu_reserve": 2,
    },
    "g4_shared": {
        "envs": 160,
        "exit_envs": 32,
        "batch_size": 1024,
        "ppo_epochs": 3,
        "iters_per_block": 35,
        "anchor_episodes": 20,
        "anchor_every": 2,
        "bootstrap_games": 320,
        "max_cpp_threads": 14,
        "max_anchor_workers": 10,
        "max_eval_workers": 18,
        "cpu_reserve": 2,
    },
    "g4_shared_wide": {
        "envs": 192,
        "exit_envs": 32,
        "batch_size": 1280,
        "ppo_epochs": 3,
        "iters_per_block": 40,
        "anchor_episodes": 24,
        "anchor_every": 2,
        "bootstrap_games": 384,
        "max_cpp_threads": 20,
        "max_anchor_workers": 14,
        "max_eval_workers": 24,
        "cpu_reserve": 2,
    },
    "g4_solo": {
        "envs": 256,
        "exit_envs": 40,
        "batch_size": 1536,
        "ppo_epochs": 2,
        "iters_per_block": 45,
        "anchor_episodes": 32,
        "anchor_every": 2,
        "bootstrap_games": 384,
        "max_cpp_threads": 32,
        "max_anchor_workers": 20,
        "max_eval_workers": 32,
        "cpu_reserve": 4,
    },
    "cpu": {
        "envs": 12,
        "exit_envs": 4,
        "batch_size": 192,
        "ppo_epochs": 2,
        "iters_per_block": 4,
        "anchor_episodes": 2,
        "anchor_every": 4,
        "bootstrap_games": 8,
        "max_cpp_threads": 4,
        "max_anchor_workers": 2,
        "max_eval_workers": 4,
        "cpu_reserve": 0,
    },
}


def select_gen8_machine_profile(
    gpu_name: str,
    vram_gb: float,
    n_cpus: int,
    sp_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Select GPU-tier batching/ExIt/LR and CPU-affinity worker counts independently."""
    sp = dict(sp_cfg or {})
    vram = float(vram_gb or 0.0)
    cpus = max(1, int(n_cpus or 1))
    gname = str(gpu_name or "").strip()

    if vram <= 0.5:
        tier = "cpu"
    elif vram >= 70.0:
        if cpus >= 36:
            tier = "g4_solo"
        elif cpus >= 24:
            tier = "g4_shared_wide"
        else:
            tier = "g4_shared"
    elif vram >= 32.0:
        tier = "a100"
    elif vram >= 18.0:
        tier = "l4"
    else:
        tier = "t4"

    base = dict(_DEFAULT_GEN8_TIERS[tier])
    tiers_override = sp.get("tiers") or {}
    if isinstance(tiers_override, dict) and isinstance(tiers_override.get(tier), dict):
        base.update(tiers_override[tier])

    envs = max(4, int(base["envs"]))
    exit_envs = max(0, min(envs, int(base.get("exit_envs", min(24, envs // 4)))))
    batch_size = max(64, int(base["batch_size"]))
    ppo_epochs = max(1, int(base.get("ppo_epochs", sp.get("ppo_epochs", 3))))
    iters_per_block = max(1, int(base["iters_per_block"]))
    anchor_episodes = max(0, int(base["anchor_episodes"]))
    anchor_every = max(1, int(base["anchor_every"]))
    bootstrap_games = max(4, int(base.get("bootstrap_games", 256)))

    lr_ref = float(sp.get("lr_ref", sp.get("lr", 8.0e-5)))
    lr_end_ref = float(sp.get("lr_end_ref", sp.get("lr_end", 1.5e-5)))
    lr_exp = float(sp.get("lr_bs_exponent", 0.35))
    lr_scale = max(0.75, min(1.30, (float(batch_size) / 1024.0) ** lr_exp))
    lr = float(base["lr"]) if "lr" in base else (lr_ref * lr_scale)
    lr_end = float(base["lr_end"]) if "lr_end" in base else (lr_end_ref * lr_scale)

    reserve = int(base.get("cpu_reserve", 2))
    avail = max(1, cpus - reserve) if cpus > reserve else 1
    min_th = 1 if cpus <= 2 else 2
    cpp_threads = max(min_th, min(int(base.get("max_cpp_threads", 8)), avail))
    anchor_workers = max(1, min(int(base.get("max_anchor_workers", 8)), avail))
    eval_workers = max(1, min(int(base.get("max_eval_workers", 12)), cpus))

    return {
        "tier": tier,
        "gpu_name": gname or ("CPU" if tier == "cpu" else "GPU"),
        "vram_gb": round(vram, 1),
        "n_cpus": cpus,
        "envs": envs,
        "exit_envs": exit_envs,
        "batch_size": batch_size,
        "ppo_epochs": ppo_epochs,
        "iters_per_block": iters_per_block,
        "bootstrap_games": bootstrap_games,
        "lr": float(f"{lr:.4g}"),
        "lr_end": float(f"{lr_end:.4g}"),
        "lr_scale": round(lr_scale, 3),
        "cpp_threads": cpp_threads,
        "anchor_episodes": anchor_episodes,
        "anchor_every": anchor_every,
        "anchor_workers": anchor_workers,
        "eval_workers": eval_workers,
    }


# ---------------------------------------------------------------------------
# Persistent Stratified Gen 8 PFSP League Pool
# ---------------------------------------------------------------------------


class Gen8LeaguePool:
    """Manages disk-persisted Gen 8 historical checkpoints with stratified PFSP sampling."""

    def __init__(
        self,
        pool_dir: Path,
        *,
        max_snaps: int = 24,
        pfsp_power: float = 2.0,
        min_weight: float = 0.05,
    ) -> None:
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.max_snaps = max(2, int(max_snaps))
        self.pfsp_power = float(pfsp_power)
        self.min_weight = float(min_weight)
        self.entries: List[Dict[str, Any]] = []
        self._next_id = 1
        self._cache: Dict[int, GalconGen8Transformer] = {}

    def state_dict(self) -> Dict[str, Any]:
        return {
            "next_id": self._next_id,
            "entries": [dict(e) for e in self.entries],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._next_id = int(state.get("next_id", 1))
        loaded: List[Dict[str, Any]] = []
        for raw in state.get("entries", []):
            p = Path(raw.get("path", ""))
            if not p.is_file():
                p_alt = self.pool_dir / p.name
                if p_alt.is_file():
                    p = p_alt
                else:
                    continue
            e = dict(raw)
            e["path"] = str(p)
            loaded.append(e)
        self.entries = loaded
        if self.entries:
            self._next_id = max(self._next_id, max(int(e["id"]) for e in self.entries) + 1)

    def add_snapshot(
        self,
        model: GalconGen8Transformer,
        *,
        step: int,
        tag: str = "snap",
        pinned: bool = False,
    ) -> Dict[str, Any]:
        snap_id = self._next_id
        self._next_id += 1
        fname = f"gen8_snap_{snap_id:04d}_s{step:05d}.pt"
        fpath = self.pool_dir / fname
        save_gen8_checkpoint(
            fpath,
            model,
            meta={"snap_id": snap_id, "step": int(step), "tag": tag},
            fp16=True,
            include_aux=False,
        )
        entry = {
            "id": snap_id,
            "step": int(step),
            "tag": tag,
            "path": str(fpath),
            "wr_ema": 0.50,
            "games": 0,
            "pinned": bool(pinned),
        }
        self.entries.append(entry)
        self._prune()
        return entry

    def _prune(self) -> None:
        if len(self.entries) <= self.max_snaps:
            return
        keep = select_stratified_league_entries(
            self.entries,
            max_snaps=self.max_snaps,
            hist_slots=max(4, self.max_snaps // 3),
        )
        keep_ids = {int(e["id"]) for e in keep}
        for e in self.entries:
            if int(e["id"]) not in keep_ids:
                self._cache.pop(int(e["id"]), None)
                try:
                    Path(e["path"]).unlink(missing_ok=True)
                except OSError:
                    pass
        self.entries = keep

    def get_model(self, entry: Dict[str, Any], device: torch.device) -> GalconGen8Transformer:
        sid = int(entry["id"])
        m = self._cache.get(sid)
        if m is None:
            m, _ = load_gen8_bundle(entry["path"], device=device)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._cache[sid] = m
            while len(self._cache) > 8:
                oldest = next(iter(self._cache))
                if oldest == sid:
                    break
                self._cache.pop(oldest, None)
        return m

    def sample_opponents(self, k: int, rng: random.Random) -> List[Dict[str, Any]]:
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
                if e.get("pinned", False) and e["games"] >= 100 and float(e["wr_ema"]) >= 0.92:
                    e["pinned"] = False
                break

    def summary_str(self) -> str:
        if not self.entries:
            return "pool=0"
        wrs = [float(e["wr_ema"]) for e in self.entries]
        return f"pool={len(self.entries)} wr=[{min(wrs)*100:.0f}%..{max(wrs)*100:.0f}%]"


# ---------------------------------------------------------------------------
# Opening-Only Policy-Invariant PBRS Helper
# ---------------------------------------------------------------------------


def _pbrs_opening_weight(tick: int) -> float:
    """Smooth time weight for opening-only policy-invariant PBRS (1.0 <= 15s, 0.0 >= 20s)."""
    if tick <= 60:
        return 1.0
    if tick >= 80:
        return 0.0
    return float(80 - tick) / 20.0


def _margin_from_glob(glob_row: np.ndarray) -> np.ndarray:
    """Compute bounded ``[prod_margin, ship_margin]`` in ``[-1, 1]`` from Gen 7 glob[3..6]."""
    ms = float(glob_row[3]) * 500.0
    es = float(glob_row[4]) * 500.0
    mp = float(glob_row[5]) * 500.0
    ep = float(glob_row[6]) * 500.0
    pm = (mp - ep) / max(40.0, mp + ep)
    sm = (ms - es) / max(30.0, ms + es)
    return np.array([max(-1.0, min(1.0, pm)), max(-1.0, min(1.0, sm))], dtype=np.float32)


def _apply_sequential_deduction_batch(
    rem_ships: torch.Tensor,      # (B, T) float32 (mutated in-place)
    used_tgt: torch.Tensor,       # (B, P) bool (mutated in-place)
    used_fleet: torch.Tensor,     # (B, T) bool (mutated in-place)
    committed: torch.Tensor,      # (B, P) float32 (mutated in-place)
    a_pos: torch.Tensor,          # (A,) int64 active row indices
    tslot_a: torch.Tensor,        # (A,) int64
    pb_a: torch.Tensor,           # (A,) int64
    sb_a: torch.Tensor,           # (A, T) bool
    max_p: int,
) -> None:
    """Exact vectorized sequential ship deduction matching ``GalconGen8Agent._decode_ar_suborders``."""
    if a_pos.numel() == 0:
        return
    P = int(max_p)
    T = int(rem_ships.shape[1])
    pct_frac = ((pb_a.float() + 1.0) * 5.0).clamp(5.0, 100.0) / 100.0  # (A,)

    safe_t = tslot_a.clamp(0, P - 1)
    used_tgt[a_pos, safe_t] = True

    p_sent = sb_a[:, :P]  # (A, P)
    avail = rem_ships[a_pos, :P]
    raw_send = torch.floor(avail * pct_frac.unsqueeze(1) + 0.5)
    send_ships = torch.minimum(avail, raw_send)
    valid_send = p_sent & (send_ships >= 1.0 - TIE_EPS)
    sent_eff = torch.where(valid_send, send_ships, torch.zeros_like(send_ships))
    rem_ships[a_pos, :P] = (avail - sent_eff).clamp_min(0.0)
    comm_add = sent_eff.sum(dim=1)

    if T > P:
        f_sent = sb_a[:, P:]
        if bool(f_sent.any()):
            used_fleet[a_pos, P:] = used_fleet[a_pos, P:] | f_sent
            comm_add = comm_add + (rem_ships[a_pos, P:] * f_sent.float()).sum(dim=1)

    committed[a_pos, safe_t] = committed[a_pos, safe_t] + comm_add


def _make_ar_step_summary(
    rem_ships: torch.Tensor,      # (B, T)
    raw_p_own_sign: torch.Tensor, # (B, P)
    init_my_ships: torch.Tensor,  # (B,)
    committed: torch.Tensor,      # (B, P)
    lt_k: torch.Tensor,           # (B, P)
    open_smooth: torch.Tensor,    # (B,)
    max_p: int,
) -> torch.Tensor:
    rem_my = (rem_ships[:, :max_p] * (raw_p_own_sign > 0.5).float()).sum(dim=1)
    return torch.stack(
        [
            (rem_my / init_my_ships).clamp(0.0, 1.0),
            (committed.sum(dim=1) / 100.0).clamp(0.0, 5.0),
            lt_k.float().mean(dim=1),
            open_smooth,
        ],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# GPU-Batched Autoregressive Rollout Execution
# ---------------------------------------------------------------------------


def _obs_slice_to_tensors(
    obs: Dict[str, np.ndarray],
    row_indices: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    nb = device.type == "cuda"
    idx = row_indices
    return {
        "tok": torch.from_numpy(obs["tok"][idx]).to(device, non_blocking=nb),
        "coords": torch.from_numpy(obs["coords"][idx]).to(device, non_blocking=nb),
        "ftgt": torch.from_numpy(obs["ftgt"][idx].astype(np.int64)).to(device, non_blocking=nb),
        "glob": torch.from_numpy(obs["glob"][idx]).to(device, non_blocking=nb),
        "tok_mask": torch.from_numpy(obs["tok_mask"][idx]).to(device, non_blocking=nb),
        "planet_mask": torch.from_numpy(obs["planet_mask"][idx]).to(device, non_blocking=nb),
        "legal_tgt": torch.from_numpy(obs["legal_tgt"][idx]).to(device, non_blocking=nb),
        "sel_mask": torch.from_numpy(obs["sel_mask"][idx]).to(device, non_blocking=nb),
        "raw_ships": torch.from_numpy(obs["raw_ships"][idx]).to(device, non_blocking=nb),
        "raw_x": torch.from_numpy(obs["raw_x"][idx]).to(device, non_blocking=nb),
        "raw_y": torch.from_numpy(obs["raw_y"][idx]).to(device, non_blocking=nb),
        "raw_p_rad": torch.from_numpy(obs["raw_p_rad"][idx]).to(device, non_blocking=nb),
        "raw_p_ships": torch.from_numpy(obs["raw_p_ships"][idx]).to(device, non_blocking=nb),
        "raw_p_own_sign": torch.from_numpy(obs["raw_p_own_sign"][idx]).to(device, non_blocking=nb),
        "map_diag": torch.from_numpy(obs["map_diag"][idx]).to(device, non_blocking=nb),
        "fleet_speed": torch.from_numpy(obs["fleet_speed"][idx]).to(device, non_blocking=nb),
    }


@torch.inference_mode()
def _batched_gen8_act(
    model: GalconGen8Transformer,
    obs: Dict[str, np.ndarray],
    row_indices: np.ndarray,
    device: torch.device,
    max_p: int,
    *,
    temperature: float = 1.0,
    greedy: bool = False,
    need_value: bool = True,
    k_max_open: int = GEN8_OPENING_K_MAX,
    k_max_mid: Optional[int] = None,
    return_cache: bool = False,
) -> Dict[str, Any]:
    """Run one batched GPU/CPU autoregressive Gen 8 forward pass for ``M = len(row_indices)`` seats."""
    M = int(len(row_indices))
    cur_t = int(obs["cur_t"])
    eff_k_mid = int(model.config.get("midgame_k_max", GEN8_MIDGAME_K_MAX)) if k_max_mid is None else int(k_max_mid)
    km = max(1, min(GEN8_MAX_SUBORDERS, max(int(k_max_open), eff_k_mid)))
    if M == 0:
        return {
            "k_tgt": np.full((0, km), -1, dtype=np.int32),
            "k_pct": np.full((0, km), 9, dtype=np.int32),
            "k_prim": np.full((0, km), -1, dtype=np.int32),
            "k_has_pct": np.zeros((0, km), dtype=np.uint8),
            "k_sel": np.zeros((0, km, cur_t), dtype=np.uint8),
            "lp_gate": np.zeros((0, km), dtype=np.float32),
            "lp_tgt": np.zeros((0, km), dtype=np.float32),
            "lp_prim": np.zeros((0, km), dtype=np.float32),
            "lp_pct": np.zeros((0, km), dtype=np.float32),
            "lp_sec": np.zeros((0, km, cur_t), dtype=np.float32),
            "val": np.zeros(0, dtype=np.float32),
            "has_policy": np.zeros(0, dtype=np.uint8),
            "gate0_prob": np.zeros(0, dtype=np.float32),
        }

    bt = _obs_slice_to_tensors(obs, row_indices, device)
    tok8, glob8, pair_feat = augment_gen8_batch(
        bt["tok"], bt["coords"], bt["ftgt"], bt["glob"],
        bt["tok_mask"], bt["planet_mask"], bt["raw_ships"],
        bt["raw_x"], bt["raw_y"], bt["raw_p_rad"], bt["raw_p_ships"],
        bt["raw_p_own_sign"], bt["map_diag"], bt["fleet_speed"],
    )

    with _amp_ctx(device):
        h_cls, h_ent = model.encode(tok8, pair_feat, glob8, bt["tok_mask"])
        if need_value:
            val_t = model.decode_value_only(h_cls, h_ent, bt["tok_mask"]).float()
        else:
            val_t = torch.zeros(M, dtype=torch.float32, device=device)

    # Opening indicator from glob[:, 1] (1.0 when match_t < 10.0s)
    is_open = bt["glob"][:, 1] > 0.5
    seat_k_max = torch.where(
        is_open,
        torch.full((M,), int(k_max_open), dtype=torch.long, device=device),
        torch.full((M,), int(eff_k_mid), dtype=torch.long, device=device),
    )

    rem_ships = bt["raw_ships"].clone()
    init_my_ships = (bt["raw_ships"][:, :max_p] * (bt["raw_p_own_sign"] > 0.5).float()).sum(dim=1).clamp(min=1.0)
    used_tgt = torch.zeros((M, max_p), dtype=torch.bool, device=device)
    used_fleet = torch.zeros((M, cur_t), dtype=torch.bool, device=device)
    committed = torch.zeros((M, max_p), dtype=torch.float32, device=device)
    open_smooth = torch.exp(-bt["glob"][:, 0] * 6.0)
    with _amp_ctx(device):
        h_own = model.sel_own_proj(h_ent)
    alive = torch.ones(M, dtype=torch.bool, device=device)

    k_tgt = torch.full((M, km), -1, dtype=torch.long, device=device)
    k_pct = torch.full((M, km), 9, dtype=torch.long, device=device)
    k_prim = torch.full((M, km), -1, dtype=torch.long, device=device)
    k_has_pct = torch.zeros((M, km), dtype=torch.bool, device=device)
    k_sel = torch.zeros((M, km, cur_t), dtype=torch.bool, device=device)

    lp_gate = torch.zeros((M, km), dtype=torch.float32, device=device)
    lp_tgt = torch.zeros((M, km), dtype=torch.float32, device=device)
    lp_prim = torch.zeros((M, km), dtype=torch.float32, device=device)
    lp_pct = torch.zeros((M, km), dtype=torch.float32, device=device)
    lp_sec = torch.zeros((M, km, cur_t), dtype=torch.float32, device=device)

    inv_t = 1.0 / max(0.1, float(temperature))
    has_any0 = torch.zeros(M, dtype=torch.bool, device=device)
    gate0_prob = torch.zeros(M, dtype=torch.float32, device=device)
    tgt0_logits_cache: Optional[torch.Tensor] = None
    h_cls0_cache: Optional[torch.Tensor] = None

    for k in range(km):
        eff_ltgt = compute_dynamic_legal_targets(
            bt["planet_mask"], bt["sel_mask"], rem_ships, used_tgt, used_fleet, bt["ftgt"], max_p
        )
        has_any_k = eff_ltgt.any(dim=-1)
        if k == 0:
            has_any0 = has_any_k
        can_k = alive & has_any_k & (k < seat_k_max)

        step_sum = _make_ar_step_summary(
            rem_ships, bt["raw_p_own_sign"], init_my_ships, committed, eff_ltgt, open_smooth, max_p
        )
        with _amp_ctx(device):
            h_cls_k = model.make_step_cls(h_cls, k, step_sum)
            g_logit, tgt_l_all = model.decode_gate_and_target(
                h_cls_k, h_ent, bt["planet_mask"], eff_ltgt, k,
                committed_to_tgt=committed, used_tgt=used_tgt,
            )
        g_logit = g_logit.float()
        tgt_l_all = tgt_l_all.float()

        if k == 0:
            gate0_prob = torch.sigmoid(g_logit)
            if return_cache:
                tgt0_logits_cache = tgt_l_all
                h_cls0_cache = h_cls_k

        if greedy:
            act_k = can_k & (torch.sigmoid(g_logit) >= 0.50)
        else:
            g_dist = torch.distributions.Bernoulli(logits=g_logit * inv_t)
            g_samp = g_dist.sample()
            act_k = can_k & (g_samp > 0.5)
            lp_gate[:, k] = torch.where(can_k, g_dist.log_prob(act_k.float()), torch.zeros_like(g_logit))

        alive = act_k
        if not bool(act_k.any()):
            break

        a_pos = act_k.nonzero(as_tuple=False).squeeze(-1)
        tgt_l_a = tgt_l_all[a_pos]

        if greedy:
            tslot_a = tgt_l_a.argmax(dim=-1)
        else:
            t_dist = torch.distributions.Categorical(logits=tgt_l_a * inv_t)
            tslot_a = t_dist.sample()
            lp_tgt[a_pos, k] = t_dist.log_prob(tslot_a)

        ex_a, leg_a = compute_gen8_sel_extra_batch(
            tslot_a,
            rem_ships[a_pos],
            bt["raw_ships"][a_pos],
            bt["raw_x"][a_pos],
            bt["raw_y"][a_pos],
            bt["raw_p_rad"][a_pos],
            bt["raw_p_ships"][a_pos],
            bt["raw_p_own_sign"][a_pos],
            bt["ftgt"][a_pos],
            bt["sel_mask"][a_pos],
            used_fleet[a_pos],
            tok8[a_pos],
            committed[a_pos],
            bt["map_diag"][a_pos],
            bt["fleet_speed"][a_pos],
            max_p,
        )
        has_leg = leg_a.any(dim=-1)
        with _amp_ctx(device):
            prim_l_a, sec_l_a = model.decode_sources(
                h_cls_k[a_pos], h_ent[a_pos], tslot_a, ex_a, leg_a, max_p, h_own=h_own[a_pos]
            )
        prim_l_a = prim_l_a.float()
        sec_l_a = sec_l_a.float()
        row_a = torch.arange(a_pos.numel(), device=device)

        if greedy:
            prim_a = prim_l_a.argmax(dim=-1)
            sec_mask = leg_a.clone()
            sec_mask[row_a, prim_a] = False
            sb_a = sec_mask & (torch.sigmoid(sec_l_a) >= 0.50)
            sb_a[row_a, prim_a] = has_leg
        else:
            p_dist = torch.distributions.Categorical(logits=prim_l_a * inv_t)
            prim_a = p_dist.sample()
            lp_prim[a_pos, k] = torch.where(has_leg, p_dist.log_prob(prim_a), torch.zeros_like(prim_a, dtype=torch.float32))
            sec_mask = leg_a.clone()
            sec_mask[row_a, prim_a] = False
            s_dist = torch.distributions.Bernoulli(logits=sec_l_a * inv_t)
            s_samp = s_dist.sample()
            sb_a = sec_mask & (s_samp > 0.5)
            sb_a[row_a, prim_a] = has_leg
            lp_sec[a_pos, k] = torch.where(sec_mask, s_dist.log_prob(s_samp), torch.zeros_like(sec_l_a))

        with _amp_ctx(device):
            pct_l_a = model.decode_pct(h_cls_k[a_pos], h_ent[a_pos], tslot_a, prim_a, ex_a).float()

        hs_a = sb_a[:, :max_p].any(dim=-1)
        if greedy:
            pb_a = pct_l_a.argmax(dim=-1)
        else:
            pct_dist = torch.distributions.Categorical(logits=pct_l_a * inv_t)
            pb_a = pct_dist.sample()
            lp_pct[a_pos, k] = torch.where(hs_a, pct_dist.log_prob(pb_a), torch.zeros_like(pb_a, dtype=torch.float32))

        k_tgt[a_pos, k] = torch.where(has_leg, tslot_a, torch.full_like(tslot_a, -1))
        k_pct[a_pos, k] = pb_a
        k_prim[a_pos, k] = torch.where(has_leg, prim_a, torch.full_like(prim_a, -1))
        k_has_pct[a_pos, k] = hs_a
        k_sel[a_pos, k] = sb_a

        _apply_sequential_deduction_batch(
            rem_ships, used_tgt, used_fleet, committed,
            a_pos, tslot_a, pb_a, sb_a, max_p=max_p,
        )

    out: Dict[str, Any] = {
        "k_tgt": k_tgt.cpu().numpy().astype(np.int32),
        "k_pct": k_pct.cpu().numpy().astype(np.int32),
        "k_prim": k_prim.cpu().numpy().astype(np.int32),
        "k_has_pct": k_has_pct.cpu().numpy().astype(np.uint8),
        "k_sel": k_sel.cpu().numpy().astype(np.uint8),
        "lp_gate": lp_gate.cpu().numpy().astype(np.float32),
        "lp_tgt": lp_tgt.cpu().numpy().astype(np.float32),
        "lp_prim": lp_prim.cpu().numpy().astype(np.float32),
        "lp_pct": lp_pct.cpu().numpy().astype(np.float32),
        "lp_sec": lp_sec.cpu().numpy().astype(np.float32),
        "val": val_t.cpu().numpy().astype(np.float32),
        "has_policy": has_any0.cpu().numpy().astype(np.uint8),
        "gate0_prob": gate0_prob.cpu().numpy().astype(np.float32),
    }
    if return_cache:
        out["_cache"] = {
            "bt": bt,
            "tok8": tok8,
            "h_cls": h_cls0_cache if h_cls0_cache is not None else h_cls,
            "h_ent": h_ent,
            "h_own": h_own,
            "tgt0_logits": tgt0_logits_cache,
        }
    return out


# ---------------------------------------------------------------------------
# Vectorized Online Playout-Cap ExIt (Zero Python to_sim() Overhead!)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _build_exit_candidates_for_seats(
    model: GalconGen8Transformer,
    cache: Dict[str, Any],
    seat_pos: np.ndarray,        # indices into cache/policy output arrays (length E)
    pol_tgt: np.ndarray,         # (M, km) int32
    pol_pct: np.ndarray,         # (M, km) int32
    pol_prim: np.ndarray,        # (M, km) int32
    pol_sel: np.ndarray,         # (M, km, cur_t) uint8
    ticks: np.ndarray,           # (E,) int32
    max_p: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build ``C = 7`` vectorized multi-order candidates per ExIt seat directly on GPU/NumPy.

    Candidates:
      0: HOLD (no-op)
      1: Policy AR action (``a_pure``)
      2: Redirect-stripped policy action (or 1st sub-order only if no redirects)
      3: Alternative top target (2nd-best legal target, or 1st if policy chose HOLD)
      4: 2-target composite (policy k=0 + alt target)
      5: Vectorized opening multi-neutral split (t < 40) / high-ROI capture snipe (t >= 40)
      6: Vectorized tactical fleet redirect (divert surplus/doomed fleets to rescue or snipe)
    """
    E = int(len(seat_pos))
    km = int(pol_tgt.shape[1])
    cur_t = int(pol_sel.shape[2])
    C = 7

    cand_tgt = np.full((E, C, km), -1, dtype=np.int32)
    cand_pct = np.full((E, C, km), 9, dtype=np.int32)
    cand_prim = np.full((E, C, km), -1, dtype=np.int32)
    cand_sel = np.zeros((E, C, km, cur_t), dtype=np.uint8)

    # c0 = HOLD (already -1 / 0)
    # c1 = policy AR action
    cand_tgt[:, 1] = pol_tgt[seat_pos]
    cand_pct[:, 1] = pol_pct[seat_pos]
    cand_prim[:, 1] = pol_prim[seat_pos]
    cand_sel[:, 1] = pol_sel[seat_pos]

    # c2 = redirect-stripped policy (or k=0-only ablation if no redirects were present)
    for ei in range(E):
        p_t = cand_tgt[ei, 1]
        p_pc = cand_pct[ei, 1]
        p_pr = cand_prim[ei, 1]
        p_s = cand_sel[ei, 1]
        has_redir = (cur_t > max_p) and bool(p_s[:, max_p:].any())
        if has_redir:
            out_k = 0
            for k in range(km):
                if p_t[k] < 0:
                    break
                p_bits = p_s[k, :max_p]
                if not p_bits.any():
                    continue
                cand_tgt[ei, 2, out_k] = p_t[k]
                cand_pct[ei, 2, out_k] = p_pc[k]
                cand_sel[ei, 2, out_k, :max_p] = p_bits
                pr_k = int(p_pr[k])
                if 0 <= pr_k < max_p and p_bits[pr_k]:
                    cand_prim[ei, 2, out_k] = pr_k
                else:
                    cand_prim[ei, 2, out_k] = int(np.flatnonzero(p_bits)[0])
                out_k += 1
        elif km >= 2 and p_t[1] >= 0:
            # No redirects -> ablate multi-target down to single sub-order k=0
            cand_tgt[ei, 2, 0] = p_t[0]
            cand_pct[ei, 2, 0] = p_pc[0]
            cand_prim[ei, 2, 0] = p_pr[0]
            cand_sel[ei, 2, 0] = p_s[0]
        else:
            cand_tgt[ei, 2] = p_t
            cand_pct[ei, 2] = p_pc
            cand_prim[ei, 2] = p_pr
            cand_sel[ei, 2] = p_s

    # c3 = alternative top target decoded greedily via model sources + pct
    bt = cache["bt"]
    tok8 = cache["tok8"]
    h_cls = cache["h_cls"]
    h_ent = cache["h_ent"]
    tgt0_l = cache["tgt0_logits"]

    sp_t = torch.from_numpy(seat_pos.astype(np.int64)).to(device)
    ltgt_e = bt["legal_tgt"][sp_t]  # (E, P)
    if tgt0_l is not None:
        tl_e = tgt0_l[sp_t].clone()
    else:
        with _amp_ctx(device):
            _, tl_e = model.decode_gate_and_target(h_cls[sp_t], h_ent[sp_t], bt["planet_mask"][sp_t], ltgt_e, 0)
            tl_e = tl_e.float()

    # Mask out policy's k=0 target if policy acted, so c3 explores the top ALTERNATIVE target
    alt_mask = ltgt_e.clone()
    pol_t0 = torch.from_numpy(cand_tgt[:, 1, 0].astype(np.int64)).to(device)
    has_pol0 = pol_t0 >= 0
    if bool(has_pol0.any()):
        rows_h = has_pol0.nonzero(as_tuple=False).squeeze(-1)
        alt_mask[rows_h, pol_t0[rows_h].clamp(0, max_p - 1)] = False
    # If masking left no legal target, fall back to original legal targets
    has_alt = alt_mask.any(dim=-1)
    use_mask = torch.where(has_alt.unsqueeze(1), alt_mask, ltgt_e)
    can_c3 = use_mask.any(dim=-1)
    if bool(can_c3.any()):
        tl_alt = tl_e.masked_fill(~use_mask, -1e9)
        alt_tslot = tl_alt.argmax(dim=-1)
        zero_uf = torch.zeros((E, cur_t), dtype=torch.bool, device=device)
        zero_cm = torch.zeros((E, max_p), dtype=torch.float32, device=device)
        ex3, leg3 = compute_gen8_sel_extra_batch(
            alt_tslot,
            bt["raw_ships"][sp_t], bt["raw_ships"][sp_t],
            bt["raw_x"][sp_t], bt["raw_y"][sp_t],
            bt["raw_p_rad"][sp_t], bt["raw_p_ships"][sp_t], bt["raw_p_own_sign"][sp_t],
            bt["ftgt"][sp_t], bt["sel_mask"][sp_t], zero_uf, tok8[sp_t], zero_cm,
            bt["map_diag"][sp_t], bt["fleet_speed"][sp_t], max_p,
        )
        has_l3 = leg3.any(dim=-1) & can_c3
        h_own_e = cache["h_own"][sp_t] if "h_own" in cache else None
        with _amp_ctx(device):
            pr3_l, sc3_l = model.decode_sources(h_cls[sp_t], h_ent[sp_t], alt_tslot, ex3, leg3, max_p, h_own=h_own_e)
        pr3 = pr3_l.float().argmax(dim=-1)
        row_e = torch.arange(E, device=device)
        sm3 = leg3.clone()
        sm3[row_e, pr3] = False
        sb3 = sm3 & (torch.sigmoid(sc3_l.float()) >= 0.50)
        sb3[row_e, pr3] = has_l3
        with _amp_ctx(device):
            pc3_l = model.decode_pct(h_cls[sp_t], h_ent[sp_t], alt_tslot, pr3, ex3).float()
        pb3 = pc3_l.argmax(dim=-1)

        alt_t_np = torch.where(has_l3, alt_tslot, torch.full_like(alt_tslot, -1)).cpu().numpy().astype(np.int32)
        alt_pb_np = pb3.cpu().numpy().astype(np.int32)
        alt_pr_np = torch.where(has_l3, pr3, torch.full_like(pr3, -1)).cpu().numpy().astype(np.int32)
        alt_sb_np = sb3.cpu().numpy().astype(np.uint8)

        cand_tgt[:, 3, 0] = alt_t_np
        cand_pct[:, 3, 0] = alt_pb_np
        cand_prim[:, 3, 0] = alt_pr_np
        cand_sel[:, 3, 0] = alt_sb_np

        # c4 = 2-target composite (policy k=0 + alt target) when distinct and km >= 2
        if km >= 2:
            for ei in range(E):
                t0 = int(cand_tgt[ei, 1, 0])
                t1 = int(alt_t_np[ei])
                if t0 >= 0 and t1 >= 0 and t0 != t1:
                    cand_tgt[ei, 4, 0] = t0
                    cand_pct[ei, 4, 0] = cand_pct[ei, 1, 0]
                    cand_prim[ei, 4, 0] = cand_prim[ei, 1, 0]
                    cand_sel[ei, 4, 0] = cand_sel[ei, 1, 0]
                    cand_tgt[ei, 4, 1] = t1
                    cand_pct[ei, 4, 1] = alt_pb_np[ei]
                    cand_prim[ei, 4, 1] = alt_pr_np[ei]
                    cand_sel[ei, 4, 1] = alt_sb_np[ei]
                elif t1 >= 0:
                    cand_tgt[ei, 4, 0] = t1
                    cand_pct[ei, 4, 0] = alt_pb_np[ei]
                    cand_prim[ei, 4, 0] = alt_pr_np[ei]
                    cand_sel[ei, 4, 0] = alt_sb_np[ei]

    # c5 = vectorized opening multi-neutral split (t < 40) or exact high-ROI capture snipe (t >= 40)
    raw_x_np = bt["raw_x"][sp_t, :max_p].cpu().numpy()
    raw_y_np = bt["raw_y"][sp_t, :max_p].cpu().numpy()
    raw_sh_np = bt["raw_ships"][sp_t, :max_p].cpu().numpy()
    p_rad_np = bt["raw_p_rad"][sp_t].cpu().numpy()
    p_own_np = bt["raw_p_own_sign"][sp_t].cpu().numpy()
    p_prod_np = tok8[sp_t, :max_p, 7].cpu().numpy() * 100.0
    pmask_np = bt["planet_mask"][sp_t].cpu().numpy()
    spd_np = bt["fleet_speed"][sp_t].cpu().numpy()
    inc0_np = tok8[sp_t, :max_p, 11].cpu().numpy() * 100.0
    inc1_np = tok8[sp_t, :max_p, 12].cpu().numpy() * 100.0

    for ei in range(E):
        valid_p = pmask_np[ei]
        mine_idx = np.flatnonzero(valid_p & (p_own_np[ei] > 0.5) & (raw_sh_np[ei] >= 4.0))
        if mine_idx.size == 0:
            continue
        # Pick strongest home/staging planet
        src_i = int(mine_idx[np.argmax(raw_sh_np[ei, mine_idx])])
        avail = float(raw_sh_np[ei, src_i])
        sx, sy, sr = float(raw_x_np[ei, src_i]), float(raw_y_np[ei, src_i]), float(p_rad_np[ei, src_i])
        spd = max(1.0, float(spd_np[ei]))

        is_open_e = int(ticks[ei]) < 40
        scored_tgts: List[Tuple[float, int, float]] = []
        for pj in range(max_p):
            if not valid_p[pj] or pj == src_i:
                continue
            own_j = float(p_own_np[ei, pj])
            if is_open_e and abs(own_j) > 0.5:
                continue  # Focus opening split on neutrals
            if own_j > 0.5:
                continue  # Don't snipe own planets here
            d = math.hypot(float(raw_x_np[ei, pj]) - sx, float(raw_y_np[ei, pj]) - sy)
            eta = max(0.25, max(0.0, d - sr - float(p_rad_np[ei, pj]) - 12.0) / spd)
            # Net ships needed to flip planet cleanly (accounting for enemy growth if enemy-owned)
            base_def = float(raw_sh_np[ei, pj])
            if own_j < -0.5:
                base_def += (float(p_prod_np[ei, pj]) / 50.0) * eta
            need = base_def + float(inc1_np[ei, pj]) - float(inc0_np[ei, pj]) + 1.5
            max_ratio = 0.90 if (not is_open_e or int(ticks[ei]) < 12) else 0.80
            if need < 1.0 or need > avail * max_ratio:
                continue
            roi = (float(p_prod_np[ei, pj]) + 10.0) / ((need + 6.0) * (eta + 1.5))
            scored_tgts.append((roi, pj, need))

        if not scored_tgts:
            continue
        scored_tgts.sort(key=lambda x: -x[0])
        rem_a = avail
        max_picks = min(km, 3 if int(ticks[ei]) < 12 else (2 if is_open_e else 1))
        out_k = 0
        for _, pj, need in scored_tgts:
            if out_k >= max_picks or rem_a < 2.0:
                break
            if need > rem_a * 0.92:
                continue
            pct_req = int(math.ceil((need / max(1.0, rem_a)) * 20.0)) * 5
            pct_req = max(5, min(95, pct_req))
            send_est = min(rem_a, math.floor(rem_a * pct_req / 100.0 + 0.5))
            if send_est < 1.0:
                continue
            pb_req = max(0, min(GEN8_NUM_PCT_BUCKETS - 1, pct_req // 5 - 1))
            cand_tgt[ei, 5, out_k] = pj
            cand_pct[ei, 5, out_k] = pb_req
            cand_prim[ei, 5, out_k] = src_i
            cand_sel[ei, 5, out_k, src_i] = 1
            rem_a = max(0.0, rem_a - send_est)
            out_k += 1

    # c6 = symmetric tactical fleet redirect (diverts surplus/doomed own fleets to rescue or capture)
    cand_tgt[:, 6] = cand_tgt[:, 1]
    cand_pct[:, 6] = cand_pct[:, 1]
    cand_prim[:, 6] = cand_prim[:, 1]
    cand_sel[:, 6] = cand_sel[:, 1]
    if cur_t > max_p:
        fl_sel_mask = bt["sel_mask"][sp_t, max_p:].cpu().numpy()
        fl_ships_np = bt["raw_ships"][sp_t, max_p:].cpu().numpy()
        fl_x_np = bt["raw_x"][sp_t, max_p:].cpu().numpy()
        fl_y_np = bt["raw_y"][sp_t, max_p:].cpu().numpy()
        fl_tgt_np = bt["ftgt"][sp_t, max_p:].cpu().numpy()
        fl_surp_np = tok8[sp_t, max_p:, 41].cpu().numpy()
        fl_crit_np = tok8[sp_t, max_p:, 45].cpu().numpy()
        proj8_np = tok8[sp_t, :max_p, 28].cpu().numpy() * 100.0
        tneed_np = tok8[sp_t, :max_p, 34].cpu().numpy() * 100.0

        for ei in range(E):
            valid_p = pmask_np[ei]
            spd = max(1.0, float(spd_np[ei]))
            div_fleets: List[Tuple[int, float, int, int]] = []  # (priority, ships, fl_rel, cur_tgt)
            for fi in range(cur_t - max_p):
                if not fl_sel_mask[ei, fi]:
                    continue
                sh_f = float(fl_ships_np[ei, fi])
                if sh_f < 3.0:
                    continue
                ct = int(fl_tgt_np[ei, fi])
                is_surplus = float(fl_surp_np[ei, fi]) > 0.5
                is_doomed = (
                    (float(fl_crit_np[ei, fi]) < 0.5)
                    and (0 <= ct < max_p)
                    and (float(proj8_np[ei, ct]) < -4.0)
                )
                if is_surplus or is_doomed:
                    div_fleets.append((2, sh_f, fi, ct))
                elif sh_f >= 4.0:
                    div_fleets.append((1, sh_f, fi, ct))
            if not div_fleets:
                continue
            div_fleets.sort(key=lambda x: (-x[0], -x[1]))

            # Score legal planet targets for redirecting divertable fleets: rescue first, else high-ROI capture
            best_score = -1.0
            best_pj = -1
            best_chosen: List[int] = []
            for pj in range(max_p):
                if not valid_p[pj]:
                    continue
                avail_f = [(prio, sh_f, fi) for prio, sh_f, fi, ct in div_fleets if ct != pj]
                if not avail_f:
                    continue
                own_j = float(p_own_np[ei, pj])
                pr8_j = float(proj8_np[ei, pj])
                need_j = float(tneed_np[ei, pj])
                px_j, py_j, prad_j = float(raw_x_np[ei, pj]), float(raw_y_np[ei, pj]), float(p_rad_np[ei, pj])
                prod_j = float(p_prod_np[ei, pj])

                # Pick up to 3 highest-priority eligible fleets needed for this planet
                is_rescue = (own_j > 0.5) and (pr8_j < -1.0)
                if not is_rescue and own_j > 0.5:
                    continue
                target_need = (-pr8_j + 2.0) if is_rescue else (need_j + 2.0)
                chosen_f: List[int] = []
                tot_sh = 0.0
                eta_sum = 0.0
                has_free_fleet = False
                for prio, sh_f, fi in avail_f[:3]:
                    chosen_f.append(max_p + fi)
                    tot_sh += sh_f
                    if prio >= 2:
                        has_free_fleet = True
                    d_f = math.hypot(px_j - float(fl_x_np[ei, fi]), py_j - float(fl_y_np[ei, fi]))
                    eta_sum += max(0.25, max(0.0, d_f - prad_j - 4.0) / spd)
                    if tot_sh >= target_need * 1.15:
                        break
                if not chosen_f:
                    continue
                mean_eta = eta_sum / len(chosen_f)
                if is_rescue:
                    if tot_sh + pr8_j < -3.0:
                        continue  # Cannot meaningfully save this planet
                    sc = 100.0 + (prod_j + 15.0) / (mean_eta + 1.5)
                else:
                    min_cov = 0.60 if has_free_fleet else 0.85
                    if target_need < 1.0 or tot_sh < target_need * min_cov:
                        continue
                    sc = (prod_j + 10.0) / ((target_need + 6.0) * (mean_eta + 1.5))
                    if has_free_fleet:
                        sc *= 1.5
                if sc > best_score:
                    best_score = sc
                    best_pj = pj
                    best_chosen = chosen_f

            if best_pj < 0 or not best_chosen:
                continue

            # Clear c6 slot and assemble legal redirect (standalone, co-redirect, or paired k=1)
            t0_pol = int(cand_tgt[ei, 1, 0])
            if t0_pol == best_pj:
                # Co-redirect: add divertable fleets onto policy's k=0 order toward best_pj (skipping any fleet already used in k>=0)
                added = False
                for tok_f in best_chosen:
                    if not cand_sel[ei, 6, :, tok_f].any():
                        cand_sel[ei, 6, 0, tok_f] = 1
                        added = True
                if not added:
                    continue
            else:
                cand_tgt[ei, 6].fill(-1)
                cand_pct[ei, 6].fill(9)
                cand_prim[ei, 6].fill(-1)
                cand_sel[ei, 6].fill(0)
                # Pair with policy's k=0 planet send when distinct and disjoint on fleets
                can_pair = (
                    (km >= 2)
                    and (t0_pol >= 0)
                    and (t0_pol != best_pj)
                    and not any(cand_sel[ei, 1, 0, tok_f] for tok_f in best_chosen)
                )
                if can_pair:
                    cand_tgt[ei, 6, 0] = t0_pol
                    cand_pct[ei, 6, 0] = cand_pct[ei, 1, 0]
                    cand_prim[ei, 6, 0] = cand_prim[ei, 1, 0]
                    cand_sel[ei, 6, 0] = cand_sel[ei, 1, 0]
                    rk = 1
                else:
                    rk = 0
                cand_tgt[ei, 6, rk] = best_pj
                cand_pct[ei, 6, rk] = GEN8_NUM_PCT_BUCKETS - 1
                cand_prim[ei, 6, rk] = best_chosen[0]
                for tok_f in best_chosen:
                    cand_sel[ei, 6, rk, tok_f] = 1

    return cand_tgt, cand_pct, cand_prim, cand_sel


@torch.inference_mode()
def _run_online_exit_step(
    env: Gen8VecEnv,
    model: GalconGen8Transformer,
    obs: Dict[str, np.ndarray],
    active_envs: np.ndarray,     # (K,) env indices
    exit_seat_rows: np.ndarray,  # rows into obs (0..2K-1) selected for ExIt
    exit_env_ids: np.ndarray,    # (E,) env indices corresponding to exit_seat_rows
    exit_players: np.ndarray,    # (E,) player IDs (1 or 2)
    exit_pol_pos: np.ndarray,    # (E,) positions into pol_out / cache arrays
    pol_out: Dict[str, Any],
    all_tgt: np.ndarray,         # (2K, km) int32 (mutated in-place with c* overrides)
    all_pct: np.ndarray,         # (2K, km) int32
    all_prim: np.ndarray,        # (2K, km) int32
    all_sel: np.ndarray,         # (2K, km, cur_t) uint8
    *,
    max_p: int,
    device: torch.device,
    exit_horizon_open: int = 16,
    exit_horizon_mid: int = 8,
    exit_val_weight_open: float = 0.72,
    exit_val_weight_mid: float = 0.85,
    exit_margin: float = 0.015,
    val_model: Optional[GalconGen8Transformer] = None,
    exit_soft_tau: float = 0.0,
    exit_opp_replies: int = 1,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Run vectorized C++ batch lookahead + GPU value scoring for ``E`` ExIt seats.

    Defaults reproduce hard ExIt: one opponent reply (the opponent's actual sampled move), argmax
    over candidate Q, and ``exit_val = max Q``. Soft ExIt options:
      * ``exit_opp_replies = R > 1`` scores each candidate against R opponent replies (the actual
        move plus R-1 extra samples from ``model`` at temperature 1) and averages, cutting rollout
        noise. Costs R x the lookahead.
      * ``exit_soft_tau > 0`` samples the override candidate from ``softmax(Q / tau)`` instead of
        taking the argmax, and uses the softmax-weighted value as ``exit_val``. This removes the
        max-over-noisy-estimates bias from both the policy target (in expectation) and the value
        target.
    """
    E = int(len(exit_seat_rows))
    K = int(len(active_envs))
    km = int(all_tgt.shape[1])
    cur_t = int(all_sel.shape[2])
    if E == 0:
        return {
            "has_exit": np.zeros(0, dtype=np.bool_),
            "has_exit_val": np.zeros(0, dtype=np.bool_),
            "exit_val": np.zeros(0, dtype=np.float32),
            "exit_weight": np.zeros(0, dtype=np.float32),
            "overridden": np.zeros(0, dtype=np.bool_),
            "c_star": np.zeros(0, dtype=np.int32),
            "q_gain": np.zeros(0, dtype=np.float32),
        }

    ticks = env.tick[exit_env_ids]
    cand_tgt, cand_pct, cand_prim, cand_sel = _build_exit_candidates_for_seats(
        model, pol_out["_cache"], exit_pol_pos,
        pol_out["k_tgt"], pol_out["k_pct"], pol_out["k_prim"], pol_out["k_sel"],
        ticks, max_p=max_p, device=device,
    )
    C = int(cand_tgt.shape[1])
    M = E * C

    # Flatten (E, C, ...) -> (M, ...)
    la_envs = np.repeat(exit_env_ids, C)
    la_players = np.repeat(exit_players, C)
    la_horizons = np.repeat(
        np.where(ticks < 40, int(exit_horizon_open), int(exit_horizon_mid)).astype(np.int32),
        C,
    )
    flat_c_tgt = cand_tgt.reshape(M, km)
    flat_c_pct = cand_pct.reshape(M, km)
    flat_c_sel = cand_sel.reshape(M, km, cur_t)
    flat_c_fids = np.repeat(obs["f_ids"][exit_seat_rows], C, axis=0)
    flat_c_fcnt = np.repeat(obs["f_cnts"][exit_seat_rows], C, axis=0)

    # Opponent row in obs (if seat row is pos < K, opp is pos + K; else pos - K)
    opp_rows = np.where(exit_seat_rows < K, exit_seat_rows + K, exit_seat_rows - K)
    replies = [(all_tgt[opp_rows], all_pct[opp_rows], all_sel[opp_rows])]
    for _ in range(max(1, int(exit_opp_replies)) - 1):
        ro = _batched_gen8_act(model, obs, opp_rows, device, max_p, temperature=1.0, need_value=False)
        if ro["k_tgt"].shape != replies[0][0].shape or ro["k_sel"].shape != replies[0][2].shape:
            raise ValueError(f"ExIt reply shape mismatch: {ro['k_tgt'].shape} vs {replies[0][0].shape}")
        replies.append((ro["k_tgt"], ro["k_pct"], ro["k_sel"]))
    R = len(replies)
    flat_o_fids = np.repeat(obs["f_ids"][opp_rows], C, axis=0)
    flat_o_fcnt = np.repeat(obs["f_cnts"][opp_rows], C, axis=0)

    # Stack R reply blocks of M rows each: row r*M + m pairs candidate m with reply r.
    la_envs = np.tile(la_envs, R)
    la_players = np.tile(la_players, R)
    la_horizons = np.tile(la_horizons, R)
    la = env.batch_lookahead(
        la_envs, la_players,
        np.tile(flat_c_tgt, (R, 1)), np.tile(flat_c_pct, (R, 1)), np.tile(flat_c_sel, (R, 1, 1)),
        np.tile(flat_c_fids, (R, 1)), np.tile(flat_c_fcnt, (R,) + (1,) * (flat_c_fcnt.ndim - 1)),
        np.concatenate([np.repeat(rt, C, axis=0) for rt, _, _ in replies]),
        np.concatenate([np.repeat(rp, C, axis=0) for _, rp, _ in replies]),
        np.concatenate([np.repeat(rs, C, axis=0) for _, _, rs in replies]),
        np.tile(flat_o_fids, (R, 1)), np.tile(flat_o_fcnt, (R,) + (1,) * (flat_o_fcnt.ndim - 1)),
        la_horizons,
        heur_horizon=24,
        trim_fleets=True,
    )

    scores = np.zeros(M * R, dtype=np.float32)
    done_mask = la["done"] != 0
    if np.any(done_mask):
        w_d = la["winner"][done_mask]
        p_d = la_players[done_mask]
        scores[done_mask] = np.where(w_d == p_d, 1.0, np.where(w_d == 0, 0.0, -1.0)).astype(np.float32)

    live_idx = np.flatnonzero(~done_mask)
    if live_idx.size > 0:
        l_bt = _obs_slice_to_tensors(la, live_idx, device)
        ltok8, lglob8, lpair = augment_gen8_batch(
            l_bt["tok"], l_bt["coords"], l_bt["ftgt"], l_bt["glob"],
            l_bt["tok_mask"], l_bt["planet_mask"], l_bt["raw_ships"],
            l_bt["raw_x"], l_bt["raw_y"], l_bt["raw_p_rad"], l_bt["raw_p_ships"],
            l_bt["raw_p_own_sign"], l_bt["map_diag"], l_bt["fleet_speed"],
        )
        v_net = val_model if val_model is not None else model
        with _amp_ctx(device):
            lh_cls, lh_ent = v_net.encode(ltok8, lpair, lglob8, l_bt["tok_mask"])
            v_leaf = v_net.decode_value_only(lh_cls, lh_ent, l_bt["tok_mask"]).float().cpu().numpy()
        is_open_l = np.tile(np.repeat(ticks < 40, C), R)[live_idx]
        vw = np.where(is_open_l, float(exit_val_weight_open), float(exit_val_weight_mid)).astype(np.float32)
        scores[live_idx] = vw * v_leaf + (1.0 - vw) * la["heur"][live_idx]

    q_mat = scores.reshape(R, E, C).mean(axis=0)
    # Tiny tie-break preference for policy c1 so noise doesn't randomly flip equal moves
    q_pick = q_mat.copy()
    q_pick[:, 1] += 0.002
    if float(exit_soft_tau) > 0.0:
        z = q_pick / float(exit_soft_tau)
        z -= z.max(axis=1, keepdims=True)
        p_soft = np.exp(z)
        p_soft /= p_soft.sum(axis=1, keepdims=True)
        u = np.array([(rng.random() if rng is not None else np.random.random()) for _ in range(E)])
        c_star = np.minimum((p_soft.cumsum(axis=1) < u[:, None]).sum(axis=1), C - 1).astype(np.int32)
        v_target = (p_soft * q_mat).sum(axis=1)
    else:
        c_star = np.argmax(q_pick, axis=1).astype(np.int32)
        v_target = q_mat[np.arange(E), c_star]
    q_best = q_mat[np.arange(E), c_star]
    q_pol = q_mat[:, 1]
    q_gain = (q_best - q_pol).astype(np.float32)

    has_exit = np.zeros(E, dtype=np.bool_)
    overridden = np.zeros(E, dtype=np.bool_)
    exit_weight = np.zeros(E, dtype=np.float32)

    for ei in range(E):
        cs = int(c_star[ei])
        # Check if c* actually differs from c1 (policy action)
        same_as_pol = (
            cs == 1
            or (
                np.array_equal(cand_tgt[ei, cs], cand_tgt[ei, 1])
                and np.array_equal(cand_pct[ei, cs], cand_pct[ei, 1])
                and np.array_equal(cand_sel[ei, cs], cand_sel[ei, 1])
            )
        )
        if not same_as_pol and float(q_gain[ei]) > float(exit_margin):
            r = int(exit_seat_rows[ei])
            all_tgt[r] = cand_tgt[ei, cs]
            all_pct[r] = cand_pct[ei, cs]
            all_prim[r] = cand_prim[ei, cs]
            all_sel[r] = cand_sel[ei, cs]
            overridden[ei] = True
            has_exit[ei] = True
            exit_weight[ei] = float(max(0.25, min(2.0, float(q_gain[ei]) / 0.05)))

    return {
        "has_exit": has_exit,
        "has_exit_val": np.ones(E, dtype=np.bool_),
        "exit_val": np.clip(v_target, -1.0, 1.0).astype(np.float32),
        "exit_weight": exit_weight,
        "overridden": overridden,
        "c_star": c_star,
        "q_gain": q_gain,
    }


# ---------------------------------------------------------------------------
# Compact Gen 8 Rollout Buffer (Recomputes pair_feat & sel_extra On-The-Fly on GPU)
# ---------------------------------------------------------------------------


class Gen8TensorBuffer:
    """Compact contiguous buffer for length-bucketed GPU PPO + ExIt + KataGo updates.

    Stores raw Gen 7 extracted tensors + AR sub-order actions + ExIt supervision targets;
    recomputes ``augment_gen8_batch`` and ``compute_gen8_sel_extra_batch`` on the fly per GPU
    minibatch so 60k-120k transitions use <0.6 GB RAM and zero wasted VRAM.
    """

    def __init__(
        self,
        *,
        max_p: int,
        max_t: int,
        k_max: int,
        tok: np.ndarray,             # (N, max_t, 40) float16
        coords: np.ndarray,          # (N, max_t, 2) float16
        ftgt: np.ndarray,            # (N, max_t) int16
        tok_mask: np.ndarray,        # (N, max_t) bool
        planet_mask: np.ndarray,     # (N, max_p) bool
        legal_tgt: np.ndarray,       # (N, max_p) bool
        sel_mask: np.ndarray,        # (N, max_t) bool
        glob: np.ndarray,            # (N, 12) float32
        raw_ships: np.ndarray,       # (N, max_t) float16
        raw_x: np.ndarray,           # (N, max_t) float16
        raw_y: np.ndarray,           # (N, max_t) float16
        raw_p_rad: np.ndarray,       # (N, max_p) float16
        raw_p_ships: np.ndarray,     # (N, max_p) float16
        raw_p_own_sign: np.ndarray,  # (N, max_p) int8
        map_diag: np.ndarray,        # (N,) float32
        fleet_speed: np.ndarray,     # (N,) float32
        k_tgt: np.ndarray,           # (N, k_max) int16
        k_pct: np.ndarray,           # (N, k_max) int8
        k_prim: np.ndarray,          # (N, k_max) int16
        k_sel: np.ndarray,           # (N, k_max, max_t) uint8
        old_lp_gate: np.ndarray,     # (N, k_max) float32
        old_lp_tgt: np.ndarray,      # (N, k_max) float32
        old_lp_prim: np.ndarray,     # (N, k_max) float32
        old_lp_pct: np.ndarray,      # (N, k_max) float32
        old_lp_sec: np.ndarray,      # (N, k_max, max_t) float32
        has_policy: np.ndarray,      # (N,) uint8
        has_exit: np.ndarray,        # (N,) uint8
        exit_weight: np.ndarray,     # (N,) float32
        has_exit_val: np.ndarray,    # (N,) uint8
        exit_val: np.ndarray,        # (N,) float32
        adv: np.ndarray,             # (N,) float32
        ret: np.ndarray,             # (N,) float32
        wdl: np.ndarray,             # (N,) int8
        has_wdl: np.ndarray,         # (N,) uint8
        group_id: np.ndarray,        # (N,) int32
        aux_own: np.ndarray,         # (N, max_p, 3) int8
        aux_prod: np.ndarray,        # (N, 3) float32
        aux_valid: np.ndarray,       # (N, 3) bool
        aux_margin: np.ndarray,      # (N, 4, 2) float32
        aux_margin_valid: np.ndarray,# (N, 4) bool
    ) -> None:
        self.max_p = int(max_p)
        self.max_t = int(max_t)
        self.k_max = int(k_max)
        self.tok = tok
        self.coords = coords
        self.ftgt = ftgt
        self.tok_mask = tok_mask
        self.planet_mask = planet_mask
        self.legal_tgt = legal_tgt
        self.sel_mask = sel_mask
        self.glob = glob
        self.raw_ships = raw_ships
        self.raw_x = raw_x
        self.raw_y = raw_y
        self.raw_p_rad = raw_p_rad
        self.raw_p_ships = raw_p_ships
        self.raw_p_own_sign = raw_p_own_sign
        self.map_diag = map_diag
        self.fleet_speed = fleet_speed
        self.k_tgt = k_tgt
        self.k_pct = k_pct
        self.k_prim = k_prim
        self.k_sel = k_sel
        self.old_lp_gate = old_lp_gate
        self.old_lp_tgt = old_lp_tgt
        self.old_lp_prim = old_lp_prim
        self.old_lp_pct = old_lp_pct
        self.old_lp_sec = old_lp_sec
        self.has_policy = has_policy
        self.has_exit = has_exit
        self.exit_weight = exit_weight
        self.has_exit_val = has_exit_val
        self.exit_val = exit_val
        self.adv = adv
        self.ret = ret
        self.wdl = wdl
        self.has_wdl = has_wdl
        self.group_id = group_id
        self.aux_own = aux_own
        self.aux_prod = aux_prod
        self.aux_valid = aux_valid
        self.aux_margin = aux_margin
        self.aux_margin_valid = aux_margin_valid

    def __len__(self) -> int:
        return int(self.adv.shape[0])

    @staticmethod
    def concat(buffers: Sequence["Gen8TensorBuffer"]) -> "Gen8TensorBuffer":
        non_empty = [b for b in buffers if len(b) > 0]
        if not non_empty:
            raise ValueError("Cannot concatenate empty Gen8TensorBuffer sequence")
        if len(non_empty) == 1:
            return non_empty[0]

        max_p = max(b.max_p for b in non_empty)
        max_f = max(b.max_t - b.max_p for b in non_empty)
        max_t = max_p + max_f
        k_max = max(b.k_max for b in non_empty)
        n_tot = sum(len(b) for b in non_empty)
        n_h = len(GEN8_AUX_HORIZONS)

        tok = np.zeros((n_tot, max_t, GEN7_TOKEN_DIM), dtype=np.float16)
        coords = np.zeros((n_tot, max_t, 2), dtype=np.float16)
        ftgt = np.full((n_tot, max_t), -1, dtype=np.int16)
        tok_mask = np.zeros((n_tot, max_t), dtype=np.bool_)
        planet_mask = np.zeros((n_tot, max_p), dtype=np.bool_)
        legal_tgt = np.zeros((n_tot, max_p), dtype=np.bool_)
        sel_mask = np.zeros((n_tot, max_t), dtype=np.bool_)
        raw_ships = np.zeros((n_tot, max_t), dtype=np.float32)
        raw_x = np.zeros((n_tot, max_t), dtype=np.float32)
        raw_y = np.zeros((n_tot, max_t), dtype=np.float32)
        raw_p_rad = np.zeros((n_tot, max_p), dtype=np.float32)
        raw_p_ships = np.zeros((n_tot, max_p), dtype=np.float32)
        raw_p_own_sign = np.zeros((n_tot, max_p), dtype=np.int8)

        k_tgt = np.full((n_tot, k_max), -1, dtype=np.int16)
        k_pct = np.full((n_tot, k_max), 9, dtype=np.int8)
        k_prim = np.full((n_tot, k_max), -1, dtype=np.int16)
        k_sel = np.zeros((n_tot, k_max, max_t), dtype=np.uint8)
        old_lp_gate = np.zeros((n_tot, k_max), dtype=np.float32)
        old_lp_tgt = np.zeros((n_tot, k_max), dtype=np.float32)
        old_lp_prim = np.zeros((n_tot, k_max), dtype=np.float32)
        old_lp_pct = np.zeros((n_tot, k_max), dtype=np.float32)
        old_lp_sec = np.zeros((n_tot, k_max, max_t), dtype=np.float32)
        aux_own = np.full((n_tot, max_p, n_h), -1, dtype=np.int8)

        row = 0
        gid_off = 0
        gids: List[np.ndarray] = []
        for b in non_empty:
            n = len(b)
            r1 = row + n
            bp = b.max_p
            bf = b.max_t - bp
            bk = b.k_max

            tok[row:r1, :bp] = b.tok[:, :bp]
            coords[row:r1, :bp] = b.coords[:, :bp]
            tok_mask[row:r1, :bp] = b.tok_mask[:, :bp]
            planet_mask[row:r1, :bp] = b.planet_mask[:, :bp]
            legal_tgt[row:r1, :bp] = b.legal_tgt[:, :bp]
            sel_mask[row:r1, :bp] = b.sel_mask[:, :bp]
            raw_ships[row:r1, :bp] = b.raw_ships[:, :bp]
            raw_x[row:r1, :bp] = b.raw_x[:, :bp]
            raw_y[row:r1, :bp] = b.raw_y[:, :bp]
            raw_p_rad[row:r1, :bp] = b.raw_p_rad[:, :bp]
            raw_p_ships[row:r1, :bp] = b.raw_p_ships[:, :bp]
            raw_p_own_sign[row:r1, :bp] = b.raw_p_own_sign[:, :bp]
            aux_own[row:r1, :bp] = b.aux_own[:, :bp]

            k_tgt[row:r1, :bk] = b.k_tgt
            k_pct[row:r1, :bk] = b.k_pct
            pr = b.k_prim.astype(np.int16, copy=True)
            if max_p > bp:
                fl_m = pr >= bp
                pr[fl_m] += (max_p - bp)
            k_prim[row:r1, :bk] = pr
            k_sel[row:r1, :bk, :bp] = b.k_sel[:, :, :bp]
            old_lp_gate[row:r1, :bk] = b.old_lp_gate
            old_lp_tgt[row:r1, :bk] = b.old_lp_tgt
            old_lp_prim[row:r1, :bk] = b.old_lp_prim
            old_lp_pct[row:r1, :bk] = b.old_lp_pct
            old_lp_sec[row:r1, :bk, :bp] = b.old_lp_sec[:, :, :bp]

            if bf > 0:
                tok[row:r1, max_p : max_p + bf] = b.tok[:, bp : bp + bf]
                coords[row:r1, max_p : max_p + bf] = b.coords[:, bp : bp + bf]
                ftgt[row:r1, max_p : max_p + bf] = b.ftgt[:, bp : bp + bf]
                tok_mask[row:r1, max_p : max_p + bf] = b.tok_mask[:, bp : bp + bf]
                sel_mask[row:r1, max_p : max_p + bf] = b.sel_mask[:, bp : bp + bf]
                raw_ships[row:r1, max_p : max_p + bf] = b.raw_ships[:, bp : bp + bf]
                raw_x[row:r1, max_p : max_p + bf] = b.raw_x[:, bp : bp + bf]
                raw_y[row:r1, max_p : max_p + bf] = b.raw_y[:, bp : bp + bf]
                k_sel[row:r1, :bk, max_p : max_p + bf] = b.k_sel[:, :, bp : bp + bf]
                old_lp_sec[row:r1, :bk, max_p : max_p + bf] = b.old_lp_sec[:, :, bp : bp + bf]

            gid = b.group_id.astype(np.int32, copy=False) + gid_off
            gids.append(gid)
            gid_off = int(gid.max()) + 1
            row = r1

        return Gen8TensorBuffer(
            max_p=max_p,
            max_t=max_t,
            k_max=k_max,
            tok=tok,
            coords=coords,
            ftgt=ftgt,
            tok_mask=tok_mask,
            planet_mask=planet_mask,
            legal_tgt=legal_tgt,
            sel_mask=sel_mask,
            glob=np.concatenate([b.glob for b in non_empty], axis=0),
            raw_ships=raw_ships,
            raw_x=raw_x,
            raw_y=raw_y,
            raw_p_rad=raw_p_rad,
            raw_p_ships=raw_p_ships,
            raw_p_own_sign=raw_p_own_sign,
            map_diag=np.concatenate([b.map_diag for b in non_empty], axis=0),
            fleet_speed=np.concatenate([b.fleet_speed for b in non_empty], axis=0),
            k_tgt=k_tgt,
            k_pct=k_pct,
            k_prim=k_prim,
            k_sel=k_sel,
            old_lp_gate=old_lp_gate,
            old_lp_tgt=old_lp_tgt,
            old_lp_prim=old_lp_prim,
            old_lp_pct=old_lp_pct,
            old_lp_sec=old_lp_sec,
            has_policy=np.concatenate([b.has_policy for b in non_empty], axis=0),
            has_exit=np.concatenate([b.has_exit for b in non_empty], axis=0),
            exit_weight=np.concatenate([b.exit_weight for b in non_empty], axis=0),
            has_exit_val=np.concatenate([b.has_exit_val for b in non_empty], axis=0),
            exit_val=np.concatenate([b.exit_val for b in non_empty], axis=0),
            adv=np.concatenate([b.adv for b in non_empty], axis=0),
            ret=np.concatenate([b.ret for b in non_empty], axis=0),
            wdl=np.concatenate([b.wdl for b in non_empty], axis=0),
            has_wdl=np.concatenate([b.has_wdl for b in non_empty], axis=0),
            group_id=np.concatenate(gids, axis=0),
            aux_own=aux_own,
            aux_prod=np.concatenate([b.aux_prod for b in non_empty], axis=0),
            aux_valid=np.concatenate([b.aux_valid for b in non_empty], axis=0),
            aux_margin=np.concatenate([b.aux_margin for b in non_empty], axis=0),
            aux_margin_valid=np.concatenate([b.aux_margin_valid for b in non_empty], axis=0),
        )


def _pack_episode_steps_to_buffer(
    steps: List[Dict[str, Any]],
    *,
    max_p: int = GEN8_MAX_PLANETS,
    k_max: int = GEN8_MAX_SUBORDERS,
) -> Optional[Gen8TensorBuffer]:
    """Pack a list of per-tick dicts (from anchor workers or bootstrap) into ``Gen8TensorBuffer``."""
    N = len(steps)
    if N == 0:
        return None
    max_f = max(int(s["f_cnt"]) for s in steps)
    max_t = max_p + max_f
    n_h = len(GEN8_AUX_HORIZONS)
    n_mh = len(GEN8_MARGIN_HORIZONS)

    tok = np.zeros((N, max_t, GEN7_TOKEN_DIM), dtype=np.float16)
    coords = np.zeros((N, max_t, 2), dtype=np.float16)
    ftgt = np.full((N, max_t), -1, dtype=np.int16)
    tok_mask = np.zeros((N, max_t), dtype=np.bool_)
    planet_mask = np.zeros((N, max_p), dtype=np.bool_)
    legal_tgt = np.zeros((N, max_p), dtype=np.bool_)
    sel_mask = np.zeros((N, max_t), dtype=np.bool_)
    glob = np.zeros((N, GEN7_GLOB_DIM), dtype=np.float32)
    raw_ships = np.zeros((N, max_t), dtype=np.float32)
    raw_x = np.zeros((N, max_t), dtype=np.float32)
    raw_y = np.zeros((N, max_t), dtype=np.float32)
    raw_p_rad = np.zeros((N, max_p), dtype=np.float32)
    raw_p_ships = np.zeros((N, max_p), dtype=np.float32)
    raw_p_own_sign = np.zeros((N, max_p), dtype=np.int8)
    map_diag = np.zeros(N, dtype=np.float32)
    fleet_speed = np.zeros(N, dtype=np.float32)

    k_tgt = np.full((N, k_max), -1, dtype=np.int16)
    k_pct = np.full((N, k_max), 9, dtype=np.int8)
    k_prim = np.full((N, k_max), -1, dtype=np.int16)
    k_sel = np.zeros((N, k_max, max_t), dtype=np.uint8)
    old_lp_gate = np.zeros((N, k_max), dtype=np.float32)
    old_lp_tgt = np.zeros((N, k_max), dtype=np.float32)
    old_lp_prim = np.zeros((N, k_max), dtype=np.float32)
    old_lp_pct = np.zeros((N, k_max), dtype=np.float32)
    old_lp_sec = np.zeros((N, k_max, max_t), dtype=np.float32)

    has_policy = np.zeros(N, dtype=np.uint8)
    has_exit = np.zeros(N, dtype=np.uint8)
    exit_weight = np.zeros(N, dtype=np.float32)
    has_exit_val = np.zeros(N, dtype=np.uint8)
    exit_val = np.zeros(N, dtype=np.float32)
    adv = np.zeros(N, dtype=np.float32)
    ret = np.zeros(N, dtype=np.float32)
    wdl = np.zeros(N, dtype=np.int8)
    has_wdl = np.zeros(N, dtype=np.uint8)
    group_id = np.zeros(N, dtype=np.int32)
    aux_own = np.full((N, max_p, n_h), -1, dtype=np.int8)
    aux_prod = np.zeros((N, n_h), dtype=np.float32)
    aux_valid = np.zeros((N, n_h), dtype=np.bool_)
    aux_margin = np.zeros((N, n_mh, 2), dtype=np.float32)
    aux_margin_valid = np.zeros((N, n_mh), dtype=np.bool_)

    gmap: Dict[str, int] = {}
    for i, s in enumerate(steps):
        pc = int(s["p_cnt"])
        fc = int(s["f_cnt"])
        tok[i, :pc] = s["tok"][:pc]
        coords[i, :pc] = s["coords"][:pc]
        tok_mask[i, :pc] = True
        planet_mask[i, :pc] = True
        legal_tgt[i, :pc] = s["legal_tgt"][:pc].astype(np.bool_)
        sel_mask[i, :pc] = s["sel_mask"][:pc].astype(np.bool_)
        raw_ships[i, :pc] = s["raw_ships"][:pc]
        raw_x[i, :pc] = s["raw_x"][:pc]
        raw_y[i, :pc] = s["raw_y"][:pc]
        raw_p_rad[i, :pc] = s["raw_p_rad"][:pc]
        raw_p_ships[i, :pc] = s["raw_p_ships"][:pc]
        raw_p_own_sign[i, :pc] = s["raw_p_own_sign"][:pc]
        glob[i] = s["glob"]
        map_diag[i] = float(s["map_diag"])
        fleet_speed[i] = float(s["fleet_speed"])

        bk = min(k_max, len(s["k_tgt"]))
        k_tgt[i, :bk] = s["k_tgt"][:bk]
        k_pct[i, :bk] = s["k_pct"][:bk]
        pr_s = np.asarray(s["k_prim"][:bk], dtype=np.int16).copy()
        if max_p > pc:
            fm = pr_s >= pc
            pr_s[fm] += (max_p - pc)
        k_prim[i, :bk] = pr_s
        k_sel[i, :bk, :pc] = s["k_sel"][:bk, :pc]
        old_lp_gate[i, :bk] = s["old_lp_gate"][:bk]
        old_lp_tgt[i, :bk] = s["old_lp_tgt"][:bk]
        old_lp_prim[i, :bk] = s["old_lp_prim"][:bk]
        old_lp_pct[i, :bk] = s["old_lp_pct"][:bk]
        old_lp_sec[i, :bk, :pc] = s["old_lp_sec"][:bk, :pc]

        if fc > 0:
            tok[i, max_p : max_p + fc] = s["tok"][pc : pc + fc]
            coords[i, max_p : max_p + fc] = s["coords"][pc : pc + fc]
            ftgt[i, max_p : max_p + fc] = s["ftgt"][pc : pc + fc]
            tok_mask[i, max_p : max_p + fc] = True
            sel_mask[i, max_p : max_p + fc] = s["sel_mask"][pc : pc + fc].astype(np.bool_)
            raw_ships[i, max_p : max_p + fc] = s["raw_ships"][pc : pc + fc]
            raw_x[i, max_p : max_p + fc] = s["raw_x"][pc : pc + fc]
            raw_y[i, max_p : max_p + fc] = s["raw_y"][pc : pc + fc]
            k_sel[i, :bk, max_p : max_p + fc] = s["k_sel"][:bk, pc : pc + fc]
            old_lp_sec[i, :bk, max_p : max_p + fc] = s["old_lp_sec"][:bk, pc : pc + fc]

        has_policy[i] = int(s["has_policy"])
        has_exit[i] = int(s.get("has_exit", 0))
        exit_weight[i] = float(s.get("exit_weight", 0.0))
        has_exit_val[i] = int(s.get("has_exit_val", 0))
        exit_val[i] = float(s.get("exit_val", 0.0))
        adv[i] = float(s["adv"])
        ret[i] = float(s["ret"])
        wdl[i] = int(s["wdl"])
        has_wdl[i] = int(s.get("has_wdl", 1))
        sg = str(s.get("stream_group", "anc"))
        if sg == "live":
            group_id[i] = 0
        elif sg.startswith("pfsp"):
            group_id[i] = 1
        elif sg.startswith("anc"):
            group_id[i] = 2
        else:
            group_id[i] = 3
        aux_own[i, :pc] = s["aux_own"]
        aux_prod[i] = s["aux_prod"]
        aux_valid[i] = s["aux_valid"]
        aux_margin[i] = s["aux_margin"]
        aux_margin_valid[i] = s["aux_margin_valid"]

    return Gen8TensorBuffer(
        max_p=max_p,
        max_t=max_t,
        k_max=k_max,
        tok=tok,
        coords=coords,
        ftgt=ftgt,
        tok_mask=tok_mask,
        planet_mask=planet_mask,
        legal_tgt=legal_tgt,
        sel_mask=sel_mask,
        glob=glob,
        raw_ships=raw_ships,
        raw_x=raw_x,
        raw_y=raw_y,
        raw_p_rad=raw_p_rad,
        raw_p_ships=raw_p_ships,
        raw_p_own_sign=raw_p_own_sign,
        map_diag=map_diag,
        fleet_speed=fleet_speed,
        k_tgt=k_tgt,
        k_pct=k_pct,
        k_prim=k_prim,
        k_sel=k_sel,
        old_lp_gate=old_lp_gate,
        old_lp_tgt=old_lp_tgt,
        old_lp_prim=old_lp_prim,
        old_lp_pct=old_lp_pct,
        old_lp_sec=old_lp_sec,
        has_policy=has_policy,
        has_exit=has_exit,
        exit_weight=exit_weight,
        has_exit_val=has_exit_val,
        exit_val=exit_val,
        adv=adv,
        ret=ret,
        wdl=wdl,
        has_wdl=has_wdl,
        group_id=group_id,
        aux_own=aux_own,
        aux_prod=aux_prod,
        aux_valid=aux_valid,
        aux_margin=aux_margin,
        aux_margin_valid=aux_margin_valid,
    )


# ---------------------------------------------------------------------------
# Async CPU Anchor Sparring Worker (Gen 8 AR Policy vs Classic / Own Anchors)
# ---------------------------------------------------------------------------


def _anchor_worker_gen8(payload: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    torch.set_num_threads(1)
    model_cfg = {k: v for k, v in payload["model_config"].items() if k != "model_class"}
    state_dict = payload["state_dict"]
    episodes = payload["episodes"]
    temperature = float(payload["temperature"])
    gamma = float(payload["gamma"])
    lam = float(payload["lam"])
    pbrs_coef = float(payload["pbrs_coef"])
    speed_bonus = float(payload["speed_bonus"])
    arena_root = Path(payload["arena_root"])

    model = GalconGen8Transformer(**model_cfg)
    load_gen8_state_dict(model, state_dict)
    model.eval()
    opening_only = bool(payload.get("opening_only", False))
    opening_swap_t = float(payload.get("opening_swap_t", GEN8_OPENING_SWAP_T))
    val_boot_blend = float(payload.get("val_boot_blend", 0.35))
    main_model: Optional[GalconGen8Transformer] = None
    if opening_only and payload.get("main_state_dict") is not None:
        mcfg_m = {k: v for k, v in payload["main_model_config"].items() if k != "model_class"}
        main_model = GalconGen8Transformer(**mcfg_m)
        load_gen8_state_dict(main_model, payload["main_state_dict"])
        main_model.eval()
    inv_t = 1.0 / max(0.1, temperature)
    dev = torch.device("cpu")
    km = GEN8_MAX_SUBORDERS
    swap_tick = max(1, int(round(opening_swap_t * 4.0)))
    max_aux_h = max(max(GEN8_AUX_HORIZONS), max(GEN8_MARGIN_HORIZONS))

    transitions: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "games": 0, "wins": 0, "draws": 0, "losses": 0,
        "by_opp": {}, "sends": 0, "redirs": 0, "holds": 0, "k2_ticks": 0, "ticks": 0,
    }

    for ep in episodes:
        opp_spec = str(ep["opp_spec"])
        opp_bot = _load_sparring_bot(opp_spec, arena_root=arena_root)
        opp_bot.reset()
        seat = int(ep["seat"])
        opp_seat = 2 if seat == 1 else 1
        p_raw = generate_galcon_map(
            seed=int(ep["seed"]),
            num_planets=int(ep["num_planets"]),
            width=float(ep["width"]),
            height=float(ep["height"]),
            symmetric=True,
            neutral_ships_max=int(ep.get("neutral_ships_max", NEUTRAL_SHIPS_MAX)),
        )
        sim = GalconSim(
            p_raw,
            [],
            width=float(ep["width"]),
            height=float(ep["height"]),
            max_ticks=int(ep["max_ticks"]),
            allow_redirect=bool(ep["allow_redirect"]),
        )
        # Lock initial mirror for player seat
        best_p, bx, by = -1.0, 0.0, 0.0
        for p in sim.planets.values():
            if p.owner == seat and p.production > best_p:
                best_p, bx, by = float(p.production), float(p.x), float(p.y)
        mx = bx > float(sim.width) * 0.5
        my = by > float(sim.height) * 0.5

        ep_steps: List[Dict[str, Any]] = []
        ep_own_cls: List[np.ndarray] = []
        ep_prod_share: List[float] = []
        ep_margin: List[np.ndarray] = []
        phi_prev = _pbrs_opening_weight(0) * gen7_potential(sim, seat) if pbrs_coef != 0.0 else 0.0
        v_swap_anchor: Optional[float] = None

        with torch.inference_mode():
            while not sim.done and sim.tick < sim.max_ticks:
                tick_now = int(sim.tick)
                enc = _extract_gen8_cpp_one(sim, seat, mx, my)
                opp_orders = opp_bot.act(sim, opp_seat)

                p_cnt = len(enc.planet_ids)
                f_cnt = len(enc.fleet_ids)
                tn = p_cnt + f_cnt
                in_open = (not opening_only) or (tick_now < swap_tick)
                act_net = model if in_open else (main_model if main_model is not None else model)
                act_inv_t = inv_t if in_open else (1.0 / 0.85)
                seat_km = GEN8_OPENING_K_MAX if (float(tick_now) * float(sim.tick_dt) < opening_swap_t) else GEN8_MIDGAME_K_MAX

                tok_t = torch.from_numpy(enc.tok).unsqueeze(0)
                coords_t = torch.from_numpy(enc.coords).unsqueeze(0)
                ftgt_t = torch.from_numpy(enc.ftgt.astype(np.int64)).unsqueeze(0)
                glob_t = torch.from_numpy(enc.glob).unsqueeze(0)
                tmask_t = torch.ones((1, tn), dtype=torch.bool)
                pmask_t = torch.ones((1, p_cnt), dtype=torch.bool)
                sel_mask_t = torch.from_numpy(enc.sel_mask).unsqueeze(0)
                raw_sh_t = torch.from_numpy(enc.raw_ships).unsqueeze(0)
                raw_x_t = torch.from_numpy(enc.raw_x).unsqueeze(0)
                raw_y_t = torch.from_numpy(enc.raw_y).unsqueeze(0)
                raw_pr_t = torch.from_numpy(enc.raw_p_rad).unsqueeze(0)
                raw_ps_t = torch.from_numpy(enc.raw_p_ships).unsqueeze(0)
                raw_po_t = torch.from_numpy(enc.raw_p_own_sign).unsqueeze(0)
                diag_t = torch.tensor([float(enc.map_diag)], dtype=torch.float32)
                spd_t = torch.tensor([float(enc.fleet_speed)], dtype=torch.float32)

                tok8, glob8, pair_feat = augment_gen8_batch(
                    tok_t, coords_t, ftgt_t, glob_t, tmask_t, pmask_t,
                    raw_sh_t, raw_x_t, raw_y_t, raw_pr_t, raw_ps_t, raw_po_t, diag_t, spd_t,
                )
                h_cls, h_ent = act_net.encode(tok8, pair_feat, glob8, tmask_t)
                if in_open:
                    val = float(act_net.decode_value_only(h_cls, h_ent, tmask_t)[0].item())
                elif tick_now == swap_tick and v_swap_anchor is None:
                    v_swap_anchor = float(act_net.decode_value_only(h_cls, h_ent, tmask_t)[0].item())
                    val = v_swap_anchor
                else:
                    val = 0.0

                rem_ships = raw_sh_t.clone()
                init_my = (raw_sh_t[:, :p_cnt] * (raw_po_t > 0.5).float()).sum(dim=1).clamp(min=1.0)
                used_t = torch.zeros((1, p_cnt), dtype=torch.bool)
                used_f = torch.zeros((1, tn), dtype=torch.bool)
                committed = torch.zeros((1, p_cnt), dtype=torch.float32)
                open_sm = torch.exp(-glob_t[:, 0] * 6.0)
                h_own_1 = act_net.sel_own_proj(h_ent)

                kt = np.full(km, -1, dtype=np.int16)
                kp = np.full(km, 9, dtype=np.int8)
                kpr = np.full(km, -1, dtype=np.int16)
                ksel = np.zeros((km, tn), dtype=np.uint8)
                lpg = np.zeros(km, dtype=np.float32)
                lpt = np.zeros(km, dtype=np.float32)
                lppr = np.zeros(km, dtype=np.float32)
                lpp = np.zeros(km, dtype=np.float32)
                lps = np.zeros((km, tn), dtype=np.float16)

                subs: List[Tuple[int, int, np.ndarray]] = []
                has_pol = 0
                for k in range(seat_km):
                    eff_lt = compute_dynamic_legal_targets(pmask_t, sel_mask_t, rem_ships, used_t, used_f, ftgt_t, p_cnt)
                    if not bool(eff_lt.any()):
                        break
                    if k == 0:
                        has_pol = 1
                    ss = _make_ar_step_summary(rem_ships, raw_po_t, init_my, committed, eff_lt, open_sm, p_cnt)
                    h_cls_k = act_net.make_step_cls(h_cls, k, ss)
                    gl_all, tl_all = act_net.decode_gate_and_target(
                        h_cls_k, h_ent, pmask_t, eff_lt, k, committed_to_tgt=committed, used_tgt=used_t
                    )
                    gl = gl_all[0]
                    gd = torch.distributions.Bernoulli(logits=gl * act_inv_t)
                    gs = gd.sample()
                    lpg[k] = float(gd.log_prob(gs).item())
                    if float(gs.item()) < 0.5:
                        break
                    tl = tl_all[0]
                    td = torch.distributions.Categorical(logits=tl * act_inv_t)
                    ts = int(td.sample().item())
                    lpt[k] = float(td.log_prob(torch.tensor(ts)).item())
                    ts_t = torch.tensor([ts], dtype=torch.long)

                    ex_k, leg_k = compute_gen8_sel_extra_batch(
                        ts_t, rem_ships, raw_sh_t, raw_x_t, raw_y_t,
                        raw_pr_t, raw_ps_t, raw_po_t, ftgt_t, sel_mask_t, used_f,
                        tok8, committed, diag_t, spd_t, p_cnt,
                    )
                    if not bool(leg_k.any()):
                        break
                    pr_l, sc_l = act_net.decode_sources(h_cls_k, h_ent, ts_t, ex_k, leg_k, p_cnt, h_own=h_own_1)
                    prd = torch.distributions.Categorical(logits=pr_l[0] * act_inv_t)
                    pr_i = int(prd.sample().item())
                    lppr[k] = float(prd.log_prob(torch.tensor(pr_i)).item())

                    sec_m = leg_k[0].clone()
                    sec_m[pr_i] = False
                    scd = torch.distributions.Bernoulli(logits=sc_l[0] * act_inv_t)
                    scs = scd.sample()
                    sb = sec_m & (scs > 0.5)
                    sb[pr_i] = True
                    lps[k] = torch.where(sec_m, scd.log_prob(scs), torch.zeros_like(sc_l[0])).numpy().astype(np.float16)

                    pct_l = act_net.decode_pct(h_cls_k, h_ent, ts_t, torch.tensor([pr_i]), ex_k)[0]
                    pcd = torch.distributions.Categorical(logits=pct_l * act_inv_t)
                    pb = int(pcd.sample().item())
                    if bool(sb[:p_cnt].any()):
                        lpp[k] = float(pcd.log_prob(torch.tensor(pb)).item())

                    kt[k] = ts
                    kp[k] = pb
                    kpr[k] = pr_i
                    sb_np = sb.numpy()
                    ksel[k] = sb_np.astype(np.uint8)
                    subs.append((ts, pb, sb_np))

                    _apply_sequential_deduction_batch(
                        rem_ships, used_t, used_f, committed,
                        torch.tensor([0]), ts_t, torch.tensor([pb]), sb.unsqueeze(0), max_p=p_cnt,
                    )

                my_orders = decode_gen8_suborders_to_orders(sim, enc, subs) if subs else []
                if in_open:
                    stats["ticks"] += 1
                    if not my_orders:
                        stats["holds"] += 1
                    if len(subs) >= 2:
                        stats["k2_ticks"] += 1
                    stats["sends"] += sum(1 for o in my_orders if isinstance(o, SendOrder))
                    stats["redirs"] += sum(1 for o in my_orders if isinstance(o, RedirOrder))

                sim.step({seat: my_orders, opp_seat: opp_orders})
                if pbrs_coef != 0.0 and in_open:
                    w_next = 0.0 if sim.done else _pbrs_opening_weight(int(sim.tick))
                    phi_next = w_next * gen7_potential(sim, seat) if w_next > 0.0 else 0.0
                    step_r = pbrs_coef * (gamma * phi_next - phi_prev)
                    phi_prev = phi_next
                else:
                    step_r = 0.0

                if (not opening_only) or (tick_now < swap_tick + max_aux_h):
                    own_c = np.where(enc.tok[:p_cnt, 2] > 0.5, 0, np.where(enc.tok[:p_cnt, 3] > 0.5, 1, 2)).astype(np.int8)
                    ep_own_cls.append(own_c)
                    ep_prod_share.append(float(enc.glob[10]))
                    ep_margin.append(_margin_from_glob(enc.glob))

                if in_open:
                    ep_steps.append(
                        {
                            "p_cnt": p_cnt,
                            "f_cnt": f_cnt,
                            "tok": enc.tok.astype(np.float16),
                            "coords": enc.coords.astype(np.float16),
                            "ftgt": enc.ftgt.astype(np.int16),
                            "legal_tgt": enc.legal_targets.astype(np.uint8),
                            "sel_mask": enc.sel_mask.astype(np.uint8),
                            "glob": enc.glob.astype(np.float32),
                            "raw_ships": enc.raw_ships.astype(np.float16),
                            "raw_x": enc.raw_x.astype(np.float16),
                            "raw_y": enc.raw_y.astype(np.float16),
                            "raw_p_rad": enc.raw_p_rad.astype(np.float16),
                            "raw_p_ships": enc.raw_p_ships.astype(np.float16),
                            "raw_p_own_sign": np.round(enc.raw_p_own_sign).astype(np.int8),
                            "map_diag": float(enc.map_diag),
                            "fleet_speed": float(enc.fleet_speed),
                            "k_tgt": kt,
                            "k_pct": kp,
                            "k_prim": kpr,
                            "k_sel": ksel,
                            "old_lp_gate": lpg,
                            "old_lp_tgt": lpt,
                            "old_lp_prim": lppr,
                            "old_lp_pct": lpp,
                            "old_lp_sec": lps,
                            "val": val,
                            "reward": step_r,
                            "has_policy": has_pol,
                            "stream_group": f"anc:{opp_spec}",
                        }
                    )

        win = sim.winner()
        stats["games"] += 1
        bo = stats["by_opp"].setdefault(opp_spec, [0, 0, 0])
        sp_fac = speed_bonus * max(0.0, 1.0 - float(sim.tick) / max(1.0, float(sim.max_ticks)))
        if win == seat:
            term_r, wdl_t, z_term = 1.0 + sp_fac, 2, 1.0
            stats["wins"] += 1
            bo[0] += 1
        elif win == 0:
            term_r, wdl_t, z_term = 0.0, 1, 0.0
            stats["draws"] += 1
            bo[1] += 1
        else:
            term_r, wdl_t, z_term = -1.0 - sp_fac, 0, -1.0
            stats["losses"] += 1
            bo[2] += 1

        if ep_steps:
            ep_len = len(ep_steps)
            aux_len = len(ep_own_cls)
            n_h = len(GEN8_AUX_HORIZONS)
            n_mh = len(GEN8_MARGIN_HORIZONS)
            if opening_only and int(sim.tick) > ep_len:
                rem_t = max(0, int(sim.tick) - ep_len)
                r_tail = float(term_r) * (float(gamma) ** rem_t)
                v_sw = float(v_swap_anchor) if v_swap_anchor is not None else r_tail
                next_v = (1.0 - val_boot_blend) * r_tail + val_boot_blend * v_sw
                next_vu = r_tail
                gae = 0.0
                gae_u = 0.0
                add_term_last = False
            else:
                ep_steps[-1]["reward"] += term_r
                gae, next_v = 0.0, 0.0
                gae_u, next_vu = 0.0, 0.0
                add_term_last = True
            for idx_s in range(ep_len - 1, -1, -1):
                st = ep_steps[idx_s]
                delta = st["reward"] + gamma * next_v - st["val"]
                gae = delta + gamma * lam * gae
                st["adv"] = float(gae)
                if pbrs_coef != 0.0 or (not add_term_last):
                    r_u = term_r if (add_term_last and idx_s == ep_len - 1) else 0.0
                    delta_u = r_u + gamma * next_vu - st["val"]
                    gae_u = delta_u + gamma * lam * gae_u
                    st["ret"] = float(gae_u + st["val"])
                    next_vu = st["val"]
                else:
                    st["ret"] = float(gae + st["val"])
                st["wdl"] = wdl_t
                st["has_wdl"] = 1
                next_v = st["val"]

                pc_s = int(st["p_cnt"])
                a_own = np.full((pc_s, n_h), -1, dtype=np.int8)
                a_prod = np.zeros(n_h, dtype=np.float32)
                a_val = np.zeros(n_h, dtype=np.bool_)
                for hi, dh in enumerate(GEN8_AUX_HORIZONS):
                    fi = idx_s + dh
                    if fi < aux_len and len(ep_own_cls[fi]) == pc_s:
                        a_own[:, hi] = ep_own_cls[fi]
                        a_prod[hi] = ep_prod_share[fi]
                        a_val[hi] = True
                a_mar = np.zeros((n_mh, 2), dtype=np.float32)
                a_mv = np.ones(n_mh, dtype=np.bool_)
                for mi, dh in enumerate(GEN8_MARGIN_HORIZONS):
                    fi = idx_s + dh
                    if fi < aux_len:
                        a_mar[mi] = ep_margin[fi]
                    else:
                        a_mar[mi] = np.array([z_term, z_term], dtype=np.float32)
                st["aux_own"] = a_own
                st["aux_prod"] = a_prod
                st["aux_valid"] = a_val
                st["aux_margin"] = a_mar
                st["aux_margin_valid"] = a_mv
            transitions.extend(ep_steps)

    return transitions, stats


# ---------------------------------------------------------------------------
# Differentiable Autoregressive Evaluator + PPO/ExIt/KataGo Minibatch Update
# ---------------------------------------------------------------------------


def _eval_gen8_ar_minibatch(
    model: GalconGen8Transformer,
    h_cls: torch.Tensor,          # (B, D)
    h_ent: torch.Tensor,          # (B, T, D)
    tok8: torch.Tensor,           # (B, T, 48)
    bt: Dict[str, torch.Tensor],
    k_tgt: torch.Tensor,          # (B, K) int64
    k_pct: torch.Tensor,          # (B, K) int64
    k_prim: torch.Tensor,         # (B, K) int64
    k_sel: torch.Tensor,          # (B, K, T) bool
    max_p: int,
    *,
    k_max_open: int = GEN8_OPENING_K_MAX,
    k_max_mid: Optional[int] = None,
    temperature: float = 1.0,
    sec_fleet_prior_p: float = 0.06,
) -> Dict[str, torch.Tensor]:
    """Differentiably replay multi-step AR actions ``(k_tgt, k_pct, k_prim, k_sel)`` on minibatch."""
    B, T, _ = h_ent.shape
    km = int(k_tgt.shape[1])
    dev = h_ent.device
    inv_t = 1.0 / max(0.1, float(temperature))
    eff_k_mid = int(model.config.get("midgame_k_max", GEN8_MIDGAME_K_MAX)) if k_max_mid is None else int(k_max_mid)

    is_open = bt["glob"][:, 1] > 0.5
    seat_k_max = torch.where(
        is_open,
        torch.full((B,), int(k_max_open), dtype=torch.long, device=dev),
        torch.full((B,), int(eff_k_mid), dtype=torch.long, device=dev),
    )

    rem_ships = bt["raw_ships"].clone()
    init_my_ships = (bt["raw_ships"][:, :max_p] * (bt["raw_p_own_sign"] > 0.5).float()).sum(dim=1).clamp(min=1.0)
    used_tgt = torch.zeros((B, max_p), dtype=torch.bool, device=dev)
    used_fleet = torch.zeros((B, T), dtype=torch.bool, device=dev)
    committed = torch.zeros((B, max_p), dtype=torch.float32, device=dev)
    open_smooth = torch.exp(-bt["glob"][:, 0] * 6.0)
    h_own = model.sel_own_proj(h_ent)
    alive = torch.ones(B, dtype=torch.bool, device=dev)

    new_lp_gate = torch.zeros((B, km), dtype=torch.float32, device=dev)
    new_lp_tgt = torch.zeros((B, km), dtype=torch.float32, device=dev)
    new_lp_prim = torch.zeros((B, km), dtype=torch.float32, device=dev)
    new_lp_pct = torch.zeros((B, km), dtype=torch.float32, device=dev)
    new_lp_sec = torch.zeros((B, km, T), dtype=torch.float32, device=dev)

    gate_mask = torch.zeros((B, km), dtype=torch.bool, device=dev)
    act_mask = torch.zeros((B, km), dtype=torch.bool, device=dev)
    pct_mask = torch.zeros((B, km), dtype=torch.bool, device=dev)
    sec_p_mask = torch.zeros((B, km, max_p), dtype=torch.bool, device=dev)
    sec_f_mask = torch.zeros((B, km, max(0, T - max_p)), dtype=torch.bool, device=dev)

    ent_gate_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    ent_tgt_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    ent_prim_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    ent_pct_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    ent_sec_p_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    ent_sec_f_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    kl_sec_f_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    sec_f_p_sum = torch.zeros((), dtype=torch.float32, device=dev)
    sec_f_p_cnt = torch.zeros((), dtype=torch.float32, device=dev)
    logit_reg = torch.zeros((), dtype=torch.float32, device=dev)

    for k in range(km):
        eff_lt = compute_dynamic_legal_targets(
            bt["planet_mask"], bt["sel_mask"], rem_ships, used_tgt, used_fleet, bt["ftgt"], max_p
        )
        can_k = alive & eff_lt.any(dim=-1) & (k < seat_k_max)
        if not bool(can_k.any()):
            break

        step_sum = _make_ar_step_summary(
            rem_ships, bt["raw_p_own_sign"], init_my_ships, committed, eff_lt, open_smooth, max_p
        )
        h_cls_k = model.make_step_cls(h_cls, k, step_sum)
        g_logit_raw, tgt_l_all_raw = model.decode_gate_and_target(
            h_cls_k, h_ent, bt["planet_mask"], eff_lt, k,
            committed_to_tgt=committed, used_tgt=used_tgt,
        )
        g_logit = g_logit_raw.float()
        tgt_l_all = tgt_l_all_raw.float()
        tgt_k_col = k_tgt[:, k]
        # Target action is ACT iff tgt_k >= 0 and that target is currently legal
        tgt_clamped = tgt_k_col.clamp(0, max_p - 1)
        tgt_legal_k = eff_lt[torch.arange(B, device=dev), tgt_clamped]
        acted_k = can_k & (tgt_k_col >= 0) & tgt_legal_k

        g_logit_s = g_logit * inv_t
        g_lp = -F.binary_cross_entropy_with_logits(g_logit_s, acted_k.float(), reduction="none")
        g_p = torch.sigmoid(g_logit_s).clamp(1e-6, 1.0 - 1e-6)
        g_ent = -(g_p * torch.log(g_p) + (1.0 - g_p) * torch.log(1.0 - g_p))

        new_lp_gate[:, k] = torch.where(can_k, g_lp, torch.zeros_like(g_lp))
        gate_mask[:, k] = can_k
        ent_gate_sum = ent_gate_sum + torch.where(can_k, g_ent, torch.zeros_like(g_ent))
        logit_reg = logit_reg + (F.relu(g_logit.abs() - 12.0).pow(2) * can_k.float()).mean()

        if not bool(acted_k.any()):
            alive = acted_k
            break

        a_pos = acted_k.nonzero(as_tuple=False).squeeze(-1)
        tslot_a = tgt_k_col[a_pos]
        tgt_l_a = tgt_l_all[a_pos]
        t_logp = F.log_softmax(tgt_l_a * inv_t, dim=-1)
        row_a = torch.arange(a_pos.numel(), device=dev)
        new_lp_tgt[a_pos, k] = t_logp[row_a, tslot_a]
        t_p = t_logp.exp()
        t_ent = -(t_p * torch.where(eff_lt[a_pos], t_logp, torch.zeros_like(t_logp))).sum(dim=-1)
        ent_tgt_sum[a_pos] = ent_tgt_sum[a_pos] + t_ent
        t_l_finite = torch.where(eff_lt[a_pos], tgt_l_a, torch.zeros_like(tgt_l_a))
        logit_reg = logit_reg + F.relu(t_l_finite.abs() - 12.0).pow(2).mean()

        ex_a, leg_a = compute_gen8_sel_extra_batch(
            tslot_a,
            rem_ships[a_pos],
            bt["raw_ships"][a_pos],
            bt["raw_x"][a_pos],
            bt["raw_y"][a_pos],
            bt["raw_p_rad"][a_pos],
            bt["raw_p_ships"][a_pos],
            bt["raw_p_own_sign"][a_pos],
            bt["ftgt"][a_pos],
            bt["sel_mask"][a_pos],
            used_fleet[a_pos],
            tok8[a_pos],
            committed[a_pos],
            bt["map_diag"][a_pos],
            bt["fleet_speed"][a_pos],
            max_p,
        )
        sb_a = k_sel[a_pos, k] & leg_a
        prim_raw = k_prim[a_pos, k]
        # Ensure primary is a valid legal index inside leg_a (fallback to first selected legal source)
        prim_in_bounds = (prim_raw >= 0) & (prim_raw < T)
        prim_cl = prim_raw.clamp(0, T - 1)
        prim_ok = prim_in_bounds & leg_a[row_a, prim_cl]
        has_sb = sb_a.any(dim=-1)
        has_leg = leg_a.any(dim=-1)
        fb_sb = sb_a.float().argmax(dim=-1)
        fb_leg = leg_a.float().argmax(dim=-1)
        prim_a = torch.where(prim_ok, prim_cl, torch.where(has_sb, fb_sb, fb_leg))
        valid_a = has_leg

        prim_l_a, sec_l_a = model.decode_sources(
            h_cls_k[a_pos], h_ent[a_pos], tslot_a, ex_a, leg_a, max_p, h_own=h_own[a_pos]
        )
        prim_l_a = prim_l_a.float()
        sec_l_a = sec_l_a.float()

        pr_logp = F.log_softmax(prim_l_a * inv_t, dim=-1)
        new_lp_prim[a_pos, k] = torch.where(valid_a, pr_logp[row_a, prim_a], torch.zeros_like(prim_a, dtype=torch.float32))
        pr_p = pr_logp.exp()
        pr_ent = -(pr_p * torch.where(leg_a, pr_logp, torch.zeros_like(pr_logp))).sum(dim=-1)
        ent_prim_sum[a_pos] = ent_prim_sum[a_pos] + torch.where(valid_a, pr_ent, torch.zeros_like(pr_ent))
        pr_fin = torch.where(leg_a, prim_l_a, torch.zeros_like(prim_l_a))
        logit_reg = logit_reg + F.relu(pr_fin.abs() - 12.0).pow(2).mean()

        sec_mask = leg_a.clone()
        sec_mask[row_a, prim_a] = False
        sec_mask = sec_mask & valid_a.unsqueeze(1)
        sec_l_s = sec_l_a * inv_t
        sec_lp_all = -F.binary_cross_entropy_with_logits(sec_l_s, sb_a.float(), reduction="none")
        new_lp_sec[a_pos, k] = torch.where(sec_mask, sec_lp_all, torch.zeros_like(sec_lp_all))
        s_p = torch.sigmoid(sec_l_s).clamp(1e-6, 1.0 - 1e-6)
        s_ent = -(s_p * torch.log(s_p) + (1.0 - s_p) * torch.log(1.0 - s_p))

        sm_p = sec_mask[:, :max_p]
        sec_p_mask[a_pos, k] = sm_p
        p_den = sm_p.float().sum(dim=-1).clamp_min(1.0)
        ent_sec_p_sum[a_pos] = ent_sec_p_sum[a_pos] + (s_ent[:, :max_p] * sm_p.float()).sum(dim=-1) / p_den
        if T > max_p:
            sm_f = sec_mask[:, max_p:]
            sec_f_mask[a_pos, k] = sm_f
            f_den = sm_f.float().sum(dim=-1).clamp_min(1.0)
            ent_sec_f_sum[a_pos] = ent_sec_f_sum[a_pos] + (s_ent[:, max_p:] * sm_f.float()).sum(dim=-1) / f_den
            rho_f = min(0.45, max(1e-4, float(sec_fleet_prior_p))) if float(sec_fleet_prior_p) > 0.0 else 0.06
            sf_p = s_p[:, max_p:]
            s_kl_f = sf_p * torch.log(sf_p / rho_f) + (1.0 - sf_p) * torch.log((1.0 - sf_p) / (1.0 - rho_f))
            kl_sec_f_sum[a_pos] = kl_sec_f_sum[a_pos] + (s_kl_f * sm_f.float()).sum(dim=-1) / f_den
            sec_f_p_sum = sec_f_p_sum + (sf_p * sm_f.float()).sum()
            sec_f_p_cnt = sec_f_p_cnt + sm_f.float().sum()
        sc_fin = torch.where(sec_mask, sec_l_a, torch.zeros_like(sec_l_a))
        logit_reg = logit_reg + F.relu(sc_fin.abs() - 12.0).pow(2).mean()

        # Primary+target conditioned pct head
        pct_l_a = model.decode_pct(h_cls_k[a_pos], h_ent[a_pos], tslot_a, prim_a, ex_a).float()
        pc_logp = F.log_softmax(pct_l_a * inv_t, dim=-1)
        pb_a = k_pct[a_pos, k].clamp(0, GEN8_NUM_PCT_BUCKETS - 1)
        sb_eff = sb_a.clone()
        sb_eff[row_a, prim_a] = valid_a
        hs_a = valid_a & sb_eff[:, :max_p].any(dim=-1)
        new_lp_pct[a_pos, k] = torch.where(hs_a, pc_logp[row_a, pb_a], torch.zeros_like(pb_a, dtype=torch.float32))
        pc_ent = -(pc_logp.exp() * pc_logp).sum(dim=-1)
        ent_pct_sum[a_pos] = ent_pct_sum[a_pos] + torch.where(hs_a, pc_ent, torch.zeros_like(pc_ent))
        logit_reg = logit_reg + F.relu(pct_l_a.abs() - 12.0).pow(2).mean()

        act_mask[a_pos, k] = valid_a
        pct_mask[a_pos, k] = hs_a

        alive = torch.zeros(B, dtype=torch.bool, device=dev)
        alive[a_pos] = valid_a

        if k + 1 < km:
            _apply_sequential_deduction_batch(
                rem_ships, used_tgt, used_fleet, committed,
                a_pos, tslot_a, pb_a, sb_eff, max_p=max_p,
            )

    return {
        "new_lp_gate": new_lp_gate,
        "new_lp_tgt": new_lp_tgt,
        "new_lp_prim": new_lp_prim,
        "new_lp_pct": new_lp_pct,
        "new_lp_sec": new_lp_sec,
        "gate_mask": gate_mask,
        "act_mask": act_mask,
        "pct_mask": pct_mask,
        "sec_p_mask": sec_p_mask,
        "sec_f_mask": sec_f_mask,
        "ent_gate": ent_gate_sum,
        "ent_tgt": ent_tgt_sum,
        "ent_prim": ent_prim_sum,
        "ent_pct": ent_pct_sum,
        "ent_sec_p": ent_sec_p_sum,
        "ent_sec_f": ent_sec_f_sum,
        "kl_sec_f": kl_sec_f_sum,
        "sec_f_p_mean": sec_f_p_sum / sec_f_p_cnt.clamp_min(1.0),
        "sec_f_p_has": sec_f_p_cnt > 0.5,
        "logit_reg": logit_reg,
    }


def _slice_buffer_to_gpu(
    buf: Gen8TensorBuffer,
    mb_idx: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Slice a length-bucketed minibatch from ``Gen8TensorBuffer``, trimming trailing empty fleets."""
    nb = device.type == "cuda"
    tmask_np = buf.tok_mask[mb_idx]
    max_p = buf.max_p
    if tmask_np.shape[1] > max_p:
        any_f = tmask_np[:, max_p:].any(axis=0)
        nz = np.flatnonzero(any_f)
        t_lim = max_p + (int(nz[-1]) + 1 if nz.size > 0 else 0)
    else:
        t_lim = max_p

    out = {
        "tok": torch.from_numpy(buf.tok[mb_idx, :t_lim].astype(np.float32)).to(device, non_blocking=nb),
        "coords": torch.from_numpy(buf.coords[mb_idx, :t_lim].astype(np.float32)).to(device, non_blocking=nb),
        "ftgt": torch.from_numpy(buf.ftgt[mb_idx, :t_lim].astype(np.int64)).to(device, non_blocking=nb),
        "tok_mask": torch.from_numpy(tmask_np[:, :t_lim]).to(device, non_blocking=nb),
        "planet_mask": torch.from_numpy(buf.planet_mask[mb_idx]).to(device, non_blocking=nb),
        "legal_tgt": torch.from_numpy(buf.legal_tgt[mb_idx]).to(device, non_blocking=nb),
        "sel_mask": torch.from_numpy(buf.sel_mask[mb_idx, :t_lim]).to(device, non_blocking=nb),
        "glob": torch.from_numpy(buf.glob[mb_idx]).to(device, non_blocking=nb),
        "raw_ships": torch.from_numpy(buf.raw_ships[mb_idx, :t_lim].astype(np.float32)).to(device, non_blocking=nb),
        "raw_x": torch.from_numpy(buf.raw_x[mb_idx, :t_lim].astype(np.float32)).to(device, non_blocking=nb),
        "raw_y": torch.from_numpy(buf.raw_y[mb_idx, :t_lim].astype(np.float32)).to(device, non_blocking=nb),
        "raw_p_rad": torch.from_numpy(buf.raw_p_rad[mb_idx].astype(np.float32)).to(device, non_blocking=nb),
        "raw_p_ships": torch.from_numpy(buf.raw_p_ships[mb_idx].astype(np.float32)).to(device, non_blocking=nb),
        "raw_p_own_sign": torch.from_numpy(buf.raw_p_own_sign[mb_idx].astype(np.float32)).to(device, non_blocking=nb),
        "map_diag": torch.from_numpy(buf.map_diag[mb_idx]).to(device, non_blocking=nb),
        "fleet_speed": torch.from_numpy(buf.fleet_speed[mb_idx]).to(device, non_blocking=nb),
        "k_tgt": torch.from_numpy(buf.k_tgt[mb_idx].astype(np.int64)).to(device, non_blocking=nb),
        "k_pct": torch.from_numpy(buf.k_pct[mb_idx].astype(np.int64)).to(device, non_blocking=nb),
        "k_prim": torch.from_numpy(buf.k_prim[mb_idx].astype(np.int64)).to(device, non_blocking=nb),
        "k_sel": torch.from_numpy(buf.k_sel[mb_idx, :, :t_lim].astype(np.bool_)).to(device, non_blocking=nb),
        "old_lp_gate": torch.from_numpy(buf.old_lp_gate[mb_idx]).to(device, non_blocking=nb),
        "old_lp_tgt": torch.from_numpy(buf.old_lp_tgt[mb_idx]).to(device, non_blocking=nb),
        "old_lp_prim": torch.from_numpy(buf.old_lp_prim[mb_idx]).to(device, non_blocking=nb),
        "old_lp_pct": torch.from_numpy(buf.old_lp_pct[mb_idx]).to(device, non_blocking=nb),
        "old_lp_sec": torch.from_numpy(buf.old_lp_sec[mb_idx, :, :t_lim].astype(np.float32)).to(device, non_blocking=nb),
        "has_policy": torch.from_numpy(buf.has_policy[mb_idx] > 0).to(device, non_blocking=nb),
        "has_exit": torch.from_numpy(buf.has_exit[mb_idx] > 0).to(device, non_blocking=nb),
        "exit_weight": torch.from_numpy(buf.exit_weight[mb_idx]).to(device, non_blocking=nb),
        "has_exit_val": torch.from_numpy(buf.has_exit_val[mb_idx] > 0).to(device, non_blocking=nb),
        "exit_val": torch.from_numpy(buf.exit_val[mb_idx]).to(device, non_blocking=nb),
        "adv": torch.from_numpy(buf.adv[mb_idx]).to(device, non_blocking=nb),
        "ret": torch.from_numpy(buf.ret[mb_idx]).to(device, non_blocking=nb),
        "wdl": torch.from_numpy(buf.wdl[mb_idx].astype(np.int64)).to(device, non_blocking=nb),
        "has_wdl": torch.from_numpy(buf.has_wdl[mb_idx] > 0).to(device, non_blocking=nb),
        "aux_own": torch.from_numpy(buf.aux_own[mb_idx].astype(np.int64)).to(device, non_blocking=nb),
        "aux_prod": torch.from_numpy(buf.aux_prod[mb_idx]).to(device, non_blocking=nb),
        "aux_valid": torch.from_numpy(buf.aux_valid[mb_idx]).to(device, non_blocking=nb),
        "aux_margin": torch.from_numpy(buf.aux_margin[mb_idx]).to(device, non_blocking=nb),
        "aux_margin_valid": torch.from_numpy(buf.aux_margin_valid[mb_idx]).to(device, non_blocking=nb),
    }
    return out, t_lim


def _v_to_soft_wdl(v: torch.Tensor) -> torch.Tensor:
    """Map scalar value ``v in [-1, 1]`` smoothly to ``[P(L), P(D), P(W)]`` for Bellman WDL blend."""
    vc = v.clamp(-1.0, 1.0)
    pw = 0.5 * (1.0 + vc)
    pl = 0.5 * (1.0 - vc)
    # Allocate small draw mass near 0 so WDL entropy stays calibrated
    pd = 0.08 * (1.0 - vc.abs())
    pw = pw * (1.0 - pd)
    pl = pl * (1.0 - pd)
    return torch.stack([pl, pd, pw], dim=-1)


def gen8_ppo_exit_update(
    model: GalconGen8Transformer,
    optimizer: torch.optim.Optimizer,
    buf: Gen8TensorBuffer,
    device: torch.device,
    *,
    epochs: int = 3,
    batch_size: int = 1024,
    clip_eps: float = 0.20,
    target_kl: float = 0.035,
    exit_pol_coef: float = 0.35,
    val_mse_coef: float = 0.45,
    val_wdl_coef: float = 0.35,
    exit_val_blend: float = 0.45,
    aux_own_coef: float = 0.15,
    aux_prod_coef: float = 0.10,
    aux_margin_coef: float = 0.15,
    aux_detach_trunk: bool = False,
    gate_ent_coef: float = 0.004,
    tgt_ent_coef: float = 0.0003,
    prim_ent_coef: float = 0.0005,
    pct_ent_coef: float = 0.0005,
    sec_planet_ent_coef: float = 0.015,
    sec_fleet_ent_coef: float = 0.002,
    sec_fleet_prior_p: float = 0.06,
    logit_reg_coef: float = 1.0e-4,
    temperature: float = 1.0,
    max_grad_norm: float = 1.0,
    supervised_only: bool = False,
    rng: Optional[random.Random] = None,
    ppo_ratio_mode: str = "per_head",
) -> Dict[str, float]:
    """Run length-bucketed GPU PPO + Advantage-Filtered ExIt + KataGo aux update.

    ``ppo_ratio_mode``:
      * ``"per_head"`` (default): separate clipped ratios per head, each the mean log-prob change
        over a tick's sub-orders.
      * ``"joint_scalar"``: one clipped ratio over the summed log-prob change of the 4 scalar heads
        (gate, target, primary, pct) across all sub-orders, i.e. the true joint ratio of those
        decisions. The secondary-source heads keep their mean-normalised per-head ratios, since a
        joint ratio over up to ~50 Bernoullis explodes variance.
    """
    if ppo_ratio_mode not in ("per_head", "joint_scalar"):
        raise ValueError(f"Unknown ppo_ratio_mode={ppo_ratio_mode!r}")
    N = len(buf)
    if N == 0:
        return {}

    # Global zero-mean, unit-variance advantage normalization across ALL policy rows together:
    # 1) Guarantees exact E[adv] = 0 so sparse Bernoulli heads (sec_fleet = 0, HOLD) never suffer
    #    spurious drift toward 50% redirect spam when win-rate vs anchors/PFSP dips below 50%.
    # 2) Preserves relative win/loss sign across live/PFSP/anchors (unlike per-opponent centering).
    adv_norm = buf.adv.astype(np.float32, copy=True)
    if not supervised_only:
        pol_m = buf.has_policy > 0
        if int(pol_m.sum()) >= 8:
            vals = adv_norm[pol_m]
            adv_norm[pol_m] = np.clip((vals - vals.mean()) / (vals.std() + 1e-6), -4.0, 4.0)
    buf_adv_orig = buf.adv
    buf.adv = adv_norm

    # Length-bucket indices by active fleet count for minimal attention padding
    lengths = buf.tok_mask.sum(axis=1).astype(np.int32)
    order = np.argsort(lengths, kind="mergesort")
    chunk = max(batch_size * 4, 256)
    py_rng = rng if rng is not None else random.Random(42)
    np_rng = np.random.default_rng(py_rng.getrandbits(63))

    model.train()
    metrics: Dict[str, float] = {
        "loss": 0.0, "ppo_loss": 0.0, "exit_loss": 0.0,
        "val_mse": 0.0, "val_wdl": 0.0, "aux_loss": 0.0,
        "approx_kl": 0.0, "ent_gate": 0.0, "ent_sec_p": 0.0, "ent_sec_f": 0.0,
        "steps": 0.0, "exit_rows": 0.0, "nonfinite_skips": 0.0,
    }
    early_stop = False

    try:
        for _ep in range(max(1, int(epochs))):
            if early_stop:
                break
            # Build length-bucketed shuffled minibatches
            batches: List[np.ndarray] = []
            for s in range(0, N, chunk):
                blk = order[s : s + chunk].copy()
                np_rng.shuffle(blk)
                for b0 in range(0, len(blk), batch_size):
                    mb = blk[b0 : b0 + batch_size]
                    if len(mb) >= 4:
                        batches.append(mb)
            py_rng.shuffle(batches)

            ep_kl_sum = 0.0
            ep_kl_n = 0

            for mb_idx in batches:
                mb, _ = _slice_buffer_to_gpu(buf, mb_idx, device)
                max_p = buf.max_p

                with _amp_ctx(device):
                    tok8, glob8, pair_feat = augment_gen8_batch(
                        mb["tok"], mb["coords"], mb["ftgt"], mb["glob"],
                        mb["tok_mask"], mb["planet_mask"], mb["raw_ships"],
                        mb["raw_x"], mb["raw_y"], mb["raw_p_rad"], mb["raw_p_ships"],
                        mb["raw_p_own_sign"], mb["map_diag"], mb["fleet_speed"],
                    )
                    h_cls, h_ent = model.encode(tok8, pair_feat, glob8, mb["tok_mask"])
                    wdl_logits = model.decode_wdl_logits(h_cls, h_ent, mb["tok_mask"]).float()
                    aux_own_l, aux_prod_p, aux_margin_p = model.decode_aux(
                        h_cls, h_ent, max_p, detach_trunk=aux_detach_trunk
                    )
                    ev = _eval_gen8_ar_minibatch(
                        model, h_cls, h_ent, tok8, mb,
                        mb["k_tgt"], mb["k_pct"], mb["k_prim"], mb["k_sel"],
                        max_p=max_p,
                        temperature=1.0 if supervised_only else float(temperature),
                        sec_fleet_prior_p=float(sec_fleet_prior_p),
                    )

                zero = torch.zeros((), dtype=torch.float32, device=device)

                # --- 1. Value losses (Bellman-blended WDL + unshaped GAE MSE) ---
                wdl_p = F.softmax(wdl_logits, dim=-1)
                v_pred = (wdl_p[:, 2] - wdl_p[:, 0]).clamp(-1.0, 1.0)
                has_ev = mb["has_exit_val"]
                b_w = float(exit_val_blend)
                ret_tgt = torch.where(has_ev, (1.0 - b_w) * mb["ret"] + b_w * mb["exit_val"], mb["ret"]).clamp(-1.25, 1.25)
                val_mse = F.mse_loss(v_pred, ret_tgt)

                if bool(mb["has_wdl"].any()):
                    hm = mb["has_wdl"]
                    z_oh = F.one_hot(mb["wdl"][hm].clamp(0, 2), num_classes=3).float()
                    ev_soft = _v_to_soft_wdl(mb["exit_val"][hm])
                    w_tgt = torch.where(has_ev[hm].unsqueeze(1), (1.0 - b_w) * z_oh + b_w * ev_soft, z_oh)
                    val_wdl = -(w_tgt * F.log_softmax(wdl_logits[hm], dim=-1)).sum(dim=-1).mean()
                else:
                    val_wdl = zero

                # --- 2. KataGo Foresight & Continuous Margin Aux Losses ---
                aux_loss = zero
                if aux_own_coef > 0.0 or aux_prod_coef > 0.0:
                    av = mb["aux_valid"]  # (B, 3)
                    if bool(av.any()):
                        if aux_own_coef > 0.0:
                            own_t = mb["aux_own"]  # (B, P, 3) in {-1, 0, 1, 2}
                            own_valid = (own_t >= 0) & av.unsqueeze(1)
                            if bool(own_valid.any()):
                                own_ce = F.cross_entropy(
                                    aux_own_l.float()[own_valid],
                                    own_t[own_valid],
                                )
                                aux_loss = aux_loss + float(aux_own_coef) * own_ce
                        if aux_prod_coef > 0.0:
                            prod_mse = F.mse_loss(torch.sigmoid(aux_prod_p.float())[av], mb["aux_prod"][av])
                            aux_loss = aux_loss + float(aux_prod_coef) * prod_mse
                if aux_margin_coef > 0.0 and bool(mb["aux_margin_valid"].any()):
                    amv = mb["aux_margin_valid"]
                    m_loss = F.smooth_l1_loss(aux_margin_p.float()[amv], mb["aux_margin"][amv], beta=0.25)
                    aux_loss = aux_loss + float(aux_margin_coef) * m_loss

                # --- 3. Policy Losses (Supervised Bootstrap OR Online PPO + ExIt CE) ---
                ppo_loss = zero
                exit_loss = zero
                ent_bonus = zero
                mb_kl = 0.0

                gm = ev["gate_mask"]
                am = ev["act_mask"]
                pm = ev["pct_mask"]
                sec_m = torch.cat([ev["sec_p_mask"], ev["sec_f_mask"]], dim=-1) if ev["sec_f_mask"].shape[-1] > 0 else ev["sec_p_mask"]

                if supervised_only:
                    # Pure multi-step AR negative log-likelihood (Stage 0 self-bootstrap)
                    nll_gate = -(ev["new_lp_gate"] * gm.float()).sum(dim=-1) / gm.float().sum(dim=-1).clamp_min(1.0)
                    has_g = gm.any(dim=-1)
                    l_g = nll_gate[has_g].mean() if bool(has_g.any()) else zero

                    has_a = am.any(dim=-1)
                    if bool(has_a.any()):
                        a_den = am.float().sum(dim=-1).clamp_min(1.0)
                        nll_t = -(ev["new_lp_tgt"] * am.float()).sum(dim=-1) / a_den
                        nll_pr = -(ev["new_lp_prim"] * am.float()).sum(dim=-1) / a_den
                        s_den = sec_m.float().sum(dim=(-2, -1)).clamp_min(1.0)
                        nll_s = -(ev["new_lp_sec"] * sec_m.float()).sum(dim=(-2, -1)) / s_den
                        l_sub = nll_t[has_a].mean() + 0.65 * nll_pr[has_a].mean() + 0.65 * nll_s[has_a].mean()
                        if bool(pm.any()):
                            p_den = pm.float().sum(dim=-1).clamp_min(1.0)
                            nll_pc = -(ev["new_lp_pct"] * pm.float()).sum(dim=-1) / p_den
                            l_sub = l_sub + 0.55 * nll_pc[pm.any(dim=-1)].mean()
                    else:
                        l_sub = zero
                    exit_loss = l_g + l_sub
                else:
                    # --- 3a. On-Policy PPO (strictly rows with has_policy == True) ---
                    pol_r = mb["has_policy"]
                    if bool(pol_r.any()):
                        adv_r = mb["adv"]

                        # Gate PPO (balanced across BOTH HOLD and ACT ticks!)
                        gm_p = gm & pol_r.unsqueeze(1)
                        if bool(gm_p.any()):
                            d_g = (ev["new_lp_gate"] - mb["old_lp_gate"]) * gm_p.float()
                            d_g_row = d_g.sum(dim=-1).clamp(-10.0, 10.0)
                            r_g = torch.exp(d_g_row)
                            g_rows = gm_p.any(dim=-1)
                            s1 = r_g[g_rows] * adv_r[g_rows]
                            s2 = r_g[g_rows].clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_r[g_rows]
                            ppo_g = -torch.minimum(s1, s2).mean()
                            kl_g = ((r_g[g_rows] - 1.0) - d_g_row[g_rows]).mean()
                        else:
                            ppo_g, kl_g = zero, zero

                        # Sub-head PPO (target, primary, pct, secondary)
                        am_p = am & pol_r.unsqueeze(1)
                        kl_sp = kl_sf = zero
                        if bool(am_p.any()):
                            a_rows = am_p.any(dim=-1)
                            a_cnt = am_p.float().sum(dim=-1).clamp_min(1.0)

                            d_t = ((ev["new_lp_tgt"] - mb["old_lp_tgt"]) * am_p.float()).sum(dim=-1) / a_cnt
                            d_t = d_t.clamp(-10.0, 10.0)
                            r_t = torch.exp(d_t)
                            ppo_t = -torch.minimum(r_t[a_rows] * adv_r[a_rows], r_t[a_rows].clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_r[a_rows]).mean()

                            d_pr = ((ev["new_lp_prim"] - mb["old_lp_prim"]) * am_p.float()).sum(dim=-1) / a_cnt
                            d_pr = d_pr.clamp(-10.0, 10.0)
                            r_pr = torch.exp(d_pr)
                            ppo_pr = -torch.minimum(r_pr[a_rows] * adv_r[a_rows], r_pr[a_rows].clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_r[a_rows]).mean()

                            # Decoupled secondary planet vs fleet PPO so large fleet counts never dilute
                            # multi-planet attack coordination or bounce sec_fleet_bias back up.
                            sp_p = ev["sec_p_mask"] & pol_r.unsqueeze(1).unsqueeze(2)
                            sp_rows = sp_p.any(dim=(-2, -1))
                            if bool(sp_rows.any()):
                                sp_cnt = sp_p.float().sum(dim=(-2, -1)).clamp_min(1.0)
                                d_sp = ((ev["new_lp_sec"][:, :, :max_p] - mb["old_lp_sec"][:, :, :max_p]) * sp_p.float()).sum(dim=(-2, -1)) / sp_cnt
                                d_sp = d_sp.clamp(-10.0, 10.0)
                                r_sp = torch.exp(d_sp)
                                ppo_sp = -torch.minimum(r_sp[sp_rows] * adv_r[sp_rows], r_sp[sp_rows].clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_r[sp_rows]).mean()
                                kl_sp = ((r_sp[sp_rows] - 1.0) - d_sp[sp_rows]).mean()
                            else:
                                ppo_sp, kl_sp = zero, zero

                            if ev["sec_f_mask"].shape[-1] > 0:
                                sf_p = ev["sec_f_mask"] & pol_r.unsqueeze(1).unsqueeze(2)
                                sf_rows = sf_p.any(dim=(-2, -1))
                                if bool(sf_rows.any()):
                                    sf_cnt = sf_p.float().sum(dim=(-2, -1)).clamp_min(1.0)
                                    d_sf = ((ev["new_lp_sec"][:, :, max_p:] - mb["old_lp_sec"][:, :, max_p:]) * sf_p.float()).sum(dim=(-2, -1)) / sf_cnt
                                    d_sf = d_sf.clamp(-10.0, 10.0)
                                    r_sf = torch.exp(d_sf)
                                    ppo_sf = -torch.minimum(r_sf[sf_rows] * adv_r[sf_rows], r_sf[sf_rows].clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_r[sf_rows]).mean()
                                    kl_sf = ((r_sf[sf_rows] - 1.0) - d_sf[sf_rows]).mean()
                                else:
                                    ppo_sf, kl_sf = zero, zero
                            else:
                                ppo_sf, kl_sf = zero, zero

                            pm_p = pm & pol_r.unsqueeze(1)
                            pc_rows = pm_p.any(dim=-1)
                            if bool(pc_rows.any()):
                                pc_cnt = pm_p.float().sum(dim=-1).clamp_min(1.0)
                                d_pc = ((ev["new_lp_pct"] - mb["old_lp_pct"]) * pm_p.float()).sum(dim=-1) / pc_cnt
                                d_pc = d_pc.clamp(-10.0, 10.0)
                                r_pc = torch.exp(d_pc)
                                ppo_pc = -torch.minimum(r_pc[pc_rows] * adv_r[pc_rows], r_pc[pc_rows].clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_r[pc_rows]).mean()
                                kl_pc = ((r_pc[pc_rows] - 1.0) - d_pc[pc_rows]).mean()
                            else:
                                ppo_pc, kl_pc = zero, zero

                            kl_t = ((r_t[a_rows] - 1.0) - d_t[a_rows]).mean()
                            kl_pr = ((r_pr[a_rows] - 1.0) - d_pr[a_rows]).mean()
                            kl_sub = 0.40 * kl_t + 0.20 * kl_pr + 0.15 * kl_pc + 0.15 * kl_sp + 0.10 * kl_sf
                        else:
                            ppo_t = ppo_pr = ppo_sp = ppo_sf = ppo_pc = kl_sub = zero

                        if ppo_ratio_mode == "joint_scalar":
                            pm_p = pm & pol_r.unsqueeze(1)
                            d_j = (
                                ((ev["new_lp_gate"] - mb["old_lp_gate"]) * gm_p.float()).sum(dim=-1)
                                + ((ev["new_lp_tgt"] - mb["old_lp_tgt"]) * am_p.float()).sum(dim=-1)
                                + ((ev["new_lp_prim"] - mb["old_lp_prim"]) * am_p.float()).sum(dim=-1)
                                + ((ev["new_lp_pct"] - mb["old_lp_pct"]) * pm_p.float()).sum(dim=-1)
                            ).clamp(-10.0, 10.0)
                            j_rows = gm_p.any(dim=-1) | am_p.any(dim=-1)
                            if bool(j_rows.any()):
                                r_j = torch.exp(d_j[j_rows])
                                a_j = adv_r[j_rows]
                                ppo_j = -torch.minimum(r_j * a_j, r_j.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a_j).mean()
                                kl_j = ((r_j - 1.0) - d_j[j_rows]).mean()
                            else:
                                ppo_j, kl_j = zero, zero
                            ppo_loss = ppo_j + 0.30 * ppo_sp + 0.15 * ppo_sf
                            mb_kl = float(0.75 * kl_j.item() + 0.15 * kl_sp.item() + 0.10 * kl_sf.item())
                        else:
                            ppo_loss = ppo_g + 0.50 * ppo_t + 0.35 * ppo_pr + 0.30 * ppo_pc + 0.30 * ppo_sp + 0.15 * ppo_sf
                            mb_kl = float(0.45 * kl_g.item() + 0.55 * kl_sub.item())

                        # Decoupled entropy bonuses + KL-to-prior fleet regularizer (avoids 0.50 greedy knife-edge!)
                        pf = pol_r.float()
                        p_den = pf.sum().clamp_min(1.0)
                        eg_m = (ev["ent_gate"] * pf).sum() / p_den
                        et_m = (ev["ent_tgt"] * pf).sum() / p_den
                        epr_m = (ev["ent_prim"] * pf).sum() / p_den
                        epc_m = (ev["ent_pct"] * pf).sum() / p_den
                        esp_m = (ev["ent_sec_p"] * pf).sum() / p_den
                        esf_m = (ev["ent_sec_f"] * pf).sum() / p_den
                        ksf_m = (ev["kl_sec_f"] * pf).sum() / p_den
                        sec_f_term = (
                            -float(sec_fleet_ent_coef) * ksf_m
                            if float(sec_fleet_prior_p) > 0.0
                            else float(sec_fleet_ent_coef) * esf_m
                        )
                        ent_bonus = (
                            float(gate_ent_coef) * eg_m
                            + float(tgt_ent_coef) * et_m
                            + float(prim_ent_coef) * epr_m
                            + float(pct_ent_coef) * epc_m
                            + float(sec_planet_ent_coef) * esp_m
                            + sec_f_term
                        )
                        metrics["ent_gate"] += float(eg_m.item())
                        metrics["ent_sec_p"] += float(esp_m.item())
                        metrics["ent_sec_f"] += float(esf_m.item())

                    # --- 3b. Advantage-Filtered Online ExIt CE (strictly rows with has_exit == True) ---
                    ex_r = mb["has_exit"] & (mb["exit_weight"] > 0.0)
                    if bool(ex_r.any()) and exit_pol_coef > 0.0:
                        w_e = mb["exit_weight"][ex_r]
                        w_sum = w_e.sum().clamp_min(1e-6)
                        gm_e = gm[ex_r]
                        am_e = am[ex_r]
                        pm_e = pm[ex_r]
                        sm_e = sec_m[ex_r]

                        nll_ge = -(ev["new_lp_gate"][ex_r] * gm_e.float()).sum(dim=-1) / gm_e.float().sum(dim=-1).clamp_min(1.0)
                        ex_g = (nll_ge * w_e).sum() / w_sum

                        has_ae = am_e.any(dim=-1)
                        if bool(has_ae.any()):
                            ad_e = am_e.float().sum(dim=-1).clamp_min(1.0)
                            nll_te = -(ev["new_lp_tgt"][ex_r] * am_e.float()).sum(dim=-1) / ad_e
                            nll_pre = -(ev["new_lp_prim"][ex_r] * am_e.float()).sum(dim=-1) / ad_e
                            smp_e = ev["sec_p_mask"][ex_r]
                            sdp_e = smp_e.float().sum(dim=(-2, -1)).clamp_min(1.0)
                            nll_sep = -(ev["new_lp_sec"][ex_r, :, :max_p] * smp_e.float()).sum(dim=(-2, -1)) / sdp_e
                            if ev["sec_f_mask"].shape[-1] > 0:
                                smf_e = ev["sec_f_mask"][ex_r]
                                sdf_e = smf_e.float().sum(dim=(-2, -1)).clamp_min(1.0)
                                nll_sef = -(ev["new_lp_sec"][ex_r, :, max_p:] * smf_e.float()).sum(dim=(-2, -1)) / sdf_e
                            else:
                                nll_sef = torch.zeros_like(nll_sep)
                            nll_pce = -(ev["new_lp_pct"][ex_r] * pm_e.float()).sum(dim=-1) / pm_e.float().sum(dim=-1).clamp_min(1.0)
                            ex_sub = ((nll_te + 0.6 * nll_pre + 0.5 * nll_pce + 0.45 * nll_sep + 0.15 * nll_sef) * has_ae.float() * w_e).sum() / w_sum
                        else:
                            ex_sub = zero
                        # Scale ExIt policy CE by minibatch fraction so small ExIt ratios never swamp PPO gradients
                        ex_frac = ex_r.float().mean()
                        exit_loss = float(exit_pol_coef) * ex_frac * (ex_g + ex_sub)
                        metrics["exit_rows"] += float(ex_r.sum().item())

                l_reg = float(logit_reg_coef) * (ev["logit_reg"] + F.relu(wdl_logits.abs() - 12.0).pow(2).mean())
                # Soft redirect-spam hinge guardrail: identically 0 whenever fleet redirect fire rate <= 10%;
                # firmly pulls pathological >10% redirect spam back down without disturbing selective redirects.
                redir_reg = (
                    4.0 * F.relu(ev["sec_f_p_mean"] - 0.10).pow(2)
                    if (not supervised_only) and bool(ev["sec_f_p_has"].item())
                    else zero
                )
                total_loss = (
                    ppo_loss
                    + exit_loss
                    - ent_bonus
                    + float(val_mse_coef) * val_mse
                    + float(val_wdl_coef) * val_wdl
                    + aux_loss
                    + l_reg
                    + redir_reg
                )

                if not torch.isfinite(total_loss):
                    optimizer.zero_grad(set_to_none=True)
                    metrics["nonfinite_skips"] += 1.0
                    continue

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
                optimizer.step()

                metrics["loss"] += float(total_loss.item())
                metrics["ppo_loss"] += float(ppo_loss.item())
                metrics["exit_loss"] += float(exit_loss.item())
                metrics["val_mse"] += float(val_mse.item())
                metrics["val_wdl"] += float(val_wdl.item())
                metrics["aux_loss"] += float(aux_loss.item())
                metrics["approx_kl"] += mb_kl
                metrics["steps"] += 1.0
                ep_kl_sum += mb_kl
                ep_kl_n += 1

            if not supervised_only and target_kl > 0.0 and ep_kl_n > 0 and (ep_kl_sum / ep_kl_n) > target_kl:
                early_stop = True
    finally:
        buf.adv = buf_adv_orig

    n_skip = metrics["nonfinite_skips"]
    metrics["nonfinite_frac"] = n_skip / max(1.0, n_skip + metrics["steps"])
    if metrics["nonfinite_frac"] > 0.01:
        print(f"[gen8_ppo_exit_update] WARNING: skipped {int(n_skip)} minibatches ({metrics['nonfinite_frac']:.1%}) with non-finite loss", flush=True)
    steps_n = max(1.0, metrics["steps"])
    for k in ("loss", "ppo_loss", "exit_loss", "val_mse", "val_wdl", "aux_loss", "approx_kl", "ent_gate", "ent_sec_p", "ent_sec_f"):
        metrics[k] /= steps_n
    return metrics


# ---------------------------------------------------------------------------
# Stage 0 Fast Self-Bootstrap from Our OWN Gen 7 Champion (Zero wafflenn!)
# ---------------------------------------------------------------------------


def bootstrap_from_gen7(
    *,
    teacher_ckpt: str | Path,
    save_path: str | Path,
    d_model: int = 160,
    n_heads: int = 5,
    n_layers: int = 5,
    dim_ff: int = 320,
    pair_dim: int = GEN8_PAIR_DIM,
    per_layer_pair_bias: bool = False,
    midgame_k_max: int = GEN8_MIDGAME_K_MAX,
    n_games: int = 256,
    n_envs: int = 48,
    max_ticks: int = 240,
    s16_frac: float = 0.25,
    s20_frac: float = 0.0,
    epochs: int = 6,
    batch_size: int = 768,
    lr: float = 6.0e-4,
    cpp_threads: int = 8,
    use_lookahead: bool = True,
    seed: int = 80001,
    device_str: str = "auto",
) -> Dict[str, Any]:
    """Generate pure self-play trajectories from OUR OWN Gen 7 champion + C++ lookahead and warm-start Gen 8.

    Strictly uses only our own ``checkpoints/galcon_gen7_pure.pt`` (zero ``wafflenn`` / external NNs).
    """
    t0 = time.time()
    device = _resolve_device(device_str)
    teacher_path = Path(teacher_ckpt)
    if "wafflenn" in str(teacher_path).lower():
        raise RuntimeError(f"External NN teacher {teacher_path!r} is strictly forbidden in Gen 8 bootstrap.")
    if not teacher_path.is_file():
        raise FileNotFoundError(f"Self-play teacher checkpoint not found: {teacher_path}")

    teacher_is_gen8 = is_gen8_checkpoint(teacher_path)
    if teacher_is_gen8:
        g8_t_main, g8_t_open, g8_t_swap, g7_meta = load_gen8_full_bundle(teacher_path, device=device)
        g8_t_main.eval()
        for p in g8_t_main.parameters():
            p.requires_grad_(False)
        if g8_t_open is not None:
            g8_t_open.eval()
            for p in g8_t_open.parameters():
                p.requires_grad_(False)
        g7_model = None
    else:
        g7_model, _, _, _, g7_meta = load_gen7_bundle(teacher_path, device=device)
        g7_model.eval()
        for p in g7_model.parameters():
            p.requires_grad_(False)
        g8_t_main = None
        g8_t_open = None
        g8_t_swap = GEN8_OPENING_SWAP_T

    model = build_galcon_gen8_transformer(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dim_ff=dim_ff,
        pair_dim=pair_dim,
        per_layer_pair_bias=per_layer_pair_bias,
        midgame_k_max=midgame_k_max,
    ).to(device)

    rng = random.Random(int(seed))
    km = GEN8_MAX_SUBORDERS
    max_p = GEN8_MAX_PLANETS
    n_env_eff = max(2, min(int(n_envs), int(n_games)))
    n_rounds = max(1, math.ceil(int(n_games) / float(n_env_eff)))
    n_h = len(GEN8_AUX_HORIZONS)
    n_mh = len(GEN8_MARGIN_HORIZONS)

    all_bufs: List[Gen8TensorBuffer] = []
    tot_games = 0
    tot_la_overrides = 0
    tot_la_checks = 0

    with Gen8VecEnv(n_env_eff, max_p=max_p, max_f=GEN8_MAX_FLEETS, n_threads=cpp_threads) as env:
        for rnd in range(n_rounds):
            cur_n = min(n_env_eff, int(n_games) - tot_games)
            if cur_n <= 0:
                break
            specs = [
                _sample_gen8_env_spec(rng, s16_frac=s16_frac, s20_frac=s20_frac, max_ticks=int(max_ticks))
                for _ in range(n_env_eff)
            ]
            env.reset_all(specs)
            active = np.arange(cur_n, dtype=np.int64)
            # Mark extra env slots done
            if cur_n < n_env_eff:
                env.done[cur_n:] = 1

            # Per-env per-seat transition accumulators
            ep_records: List[List[Dict[str, Any]]] = [[] for _ in range(2 * cur_n)]
            ep_own: List[List[np.ndarray]] = [[] for _ in range(2 * cur_n)]
            ep_ps: List[List[float]] = [[] for _ in range(2 * cur_n)]
            ep_mar: List[List[np.ndarray]] = [[] for _ in range(2 * cur_n)]

            while active.size > 0:
                obs = env.extract_both_seats(trim_fleets=True, active_indices=active)
                K = int(active.size)
                cur_t = int(obs["cur_t"])
                rows_all = np.arange(2 * K, dtype=np.int64)

                if teacher_is_gen8:
                    assert g8_t_main is not None
                    # Use teacher's opening specialist on t < swap_t if bundled
                    if g8_t_open is not None and bool(np.all(env.tick[active] < int(round(g8_t_swap * 4.0)))):
                        t_net = g8_t_open
                    else:
                        t_net = g8_t_main
                    g8_act = _batched_gen8_act(
                        t_net, obs, rows_all, device, max_p,
                        temperature=0.85, greedy=False, need_value=True,
                    )
                    k_tgt = g8_act["k_tgt"].copy()
                    k_pct = g8_act["k_pct"].copy()
                    k_prim = g8_act["k_prim"].copy()
                    k_sel = g8_act["k_sel"].copy()
                    exit_val = g8_act["val"].astype(np.float32, copy=True)
                else:
                    assert g7_model is not None
                    # Gen 7 teacher acts for both seats in one GPU batch
                    g7_act = _batched_gen7_act(
                        g7_model, obs, rows_all, device, max_p,
                        temperature=0.85, greedy=False, need_value=True,
                    )

                    # Lift Gen 7 single-target actions into Gen 8 (2K, km) arrays
                    k_tgt = np.full((2 * K, km), -1, dtype=np.int32)
                    k_pct = np.full((2 * K, km), 9, dtype=np.int32)
                    k_prim = np.full((2 * K, km), -1, dtype=np.int32)
                    k_sel = np.zeros((2 * K, km, cur_t), dtype=np.uint8)

                    acted = g7_act["tgt_slot"] >= 0
                    k_tgt[acted, 0] = g7_act["tgt_slot"][acted]
                    k_pct[acted, 0] = g7_act["pct_bucket"][acted]
                    k_prim[acted, 0] = g7_act["prim_idx"][acted]
                    k_sel[acted, 0] = g7_act["sel_bits"][acted]

                    exit_val = g7_act["val"].astype(np.float32, copy=True)
                has_ev = np.zeros(2 * K, dtype=np.uint8)

                # Upgrade opening ticks (t in {0, 1, 2, 4, 6, 8, 12, 16, 24, 32}) with exact C++ lookahead
                # comparing HOLD, Gen 7 action, redirect-stripped, and vectorized tick-0 multi-neutral split!
                ticks_k = env.tick[active]
                open_la_pos = np.flatnonzero(np.isin(ticks_k, [0, 1, 2, 4, 6, 8, 12, 16, 24, 32]))
                if use_lookahead and open_la_pos.size > 0:
                    # Run on both seats for those envs (4 candidates: HOLD, g7, redir-strip, opening-split)
                    la_seats = np.concatenate([open_la_pos, open_la_pos + K])
                    la_eids = np.concatenate([active[open_la_pos], active[open_la_pos]])
                    la_pls = np.concatenate([
                        np.ones(open_la_pos.size, dtype=np.int32),
                        np.full(open_la_pos.size, 2, dtype=np.int32),
                    ])
                    E = int(la_seats.size)
                    C = 4
                    c_tgt = np.full((E, C, km), -1, dtype=np.int32)
                    c_pct = np.full((E, C, km), 9, dtype=np.int32)
                    c_prim = np.full((E, C, km), -1, dtype=np.int32)
                    c_sel = np.zeros((E, C, km, cur_t), dtype=np.uint8)
                    # c0 = HOLD; c1 = Gen 7 action
                    c_tgt[:, 1] = k_tgt[la_seats]
                    c_pct[:, 1] = k_pct[la_seats]
                    c_prim[:, 1] = k_prim[la_seats]
                    c_sel[:, 1] = k_sel[la_seats]
                    # c2 = redirect-stripped Gen 7
                    for ei in range(E):
                        if c_tgt[ei, 1, 0] >= 0 and c_sel[ei, 1, 0, :max_p].any():
                            c_tgt[ei, 2, 0] = c_tgt[ei, 1, 0]
                            c_pct[ei, 2, 0] = c_pct[ei, 1, 0]
                            c_sel[ei, 2, 0, :max_p] = c_sel[ei, 1, 0, :max_p]
                            pr0 = int(c_prim[ei, 1, 0])
                            c_prim[ei, 2, 0] = pr0 if (0 <= pr0 < max_p and c_sel[ei, 2, 0, pr0]) else int(np.flatnonzero(c_sel[ei, 2, 0, :max_p])[0])
                    # c3 = vectorized opening multi-neutral split
                    for ei, sr in enumerate(la_seats):
                        pm_e = obs["planet_mask"][sr]
                        po_e = obs["raw_p_own_sign"][sr]
                        rs_e = obs["raw_ships"][sr, :max_p]
                        rx_e = obs["raw_x"][sr, :max_p]
                        ry_e = obs["raw_y"][sr, :max_p]
                        pr_e = obs["raw_p_rad"][sr]
                        prod_e = obs["tok"][sr, :max_p, 7] * 100.0
                        inc0_e = obs["tok"][sr, :max_p, 11] * 100.0
                        inc1_e = obs["tok"][sr, :max_p, 12] * 100.0
                        spd = max(1.0, float(obs["fleet_speed"][sr]))
                        mine_i = np.flatnonzero(pm_e & (po_e > 0.5) & (rs_e >= 4.0))
                        if mine_i.size == 0:
                            continue
                        si = int(mine_i[np.argmax(rs_e[mine_i])])
                        avail = float(rs_e[si])
                        cands_p: List[Tuple[float, int, float]] = []
                        for pj in range(max_p):
                            if not pm_e[pj] or pj == si or abs(float(po_e[pj])) > 0.5:
                                continue
                            d = math.hypot(float(rx_e[pj]) - float(rx_e[si]), float(ry_e[pj]) - float(ry_e[si]))
                            eta = max(0.25, max(0.0, d - float(pr_e[si]) - float(pr_e[pj]) - 12.0) / spd)
                            need = float(rs_e[pj]) + float(inc1_e[pj]) - float(inc0_e[pj]) + 1.5
                            if 1.0 <= need <= avail * 0.90:
                                cands_p.append(((float(prod_e[pj]) + 10.0) / ((need + 6.0) * (eta + 1.5)), pj, need))
                        cands_p.sort(key=lambda x: -x[0])
                        rem_a = avail
                        ok = 0
                        for _, pj, need in cands_p:
                            if ok >= min(km, 2) or rem_a < 2.0:
                                break
                            if need > rem_a * 0.92:
                                continue
                            pct_req = max(5, min(95, int(math.ceil((need / max(1.0, rem_a)) * 20.0)) * 5))
                            s_est = min(rem_a, math.floor(rem_a * pct_req / 100.0 + 0.5))
                            if s_est < 1.0:
                                continue
                            c_tgt[ei, 3, ok] = pj
                            c_pct[ei, 3, ok] = max(0, min(GEN8_NUM_PCT_BUCKETS - 1, pct_req // 5 - 1))
                            c_prim[ei, 3, ok] = si
                            c_sel[ei, 3, ok, si] = 1
                            rem_a = max(0.0, rem_a - s_est)
                            ok += 1

                    M_la = E * C
                    opp_s = np.where(la_seats < K, la_seats + K, la_seats - K)
                    la = env.batch_lookahead(
                        np.repeat(la_eids, C),
                        np.repeat(la_pls, C),
                        c_tgt.reshape(M_la, km), c_pct.reshape(M_la, km), c_sel.reshape(M_la, km, cur_t),
                        np.repeat(obs["f_ids"][la_seats], C, axis=0), np.repeat(obs["f_cnts"][la_seats], C, axis=0),
                        np.repeat(k_tgt[opp_s], C, axis=0), np.repeat(k_pct[opp_s], C, axis=0), np.repeat(k_sel[opp_s], C, axis=0),
                        np.repeat(obs["f_ids"][opp_s], C, axis=0), np.repeat(obs["f_cnts"][opp_s], C, axis=0),
                        np.full(M_la, 14, dtype=np.int32),
                        heur_horizon=24,
                        trim_fleets=True,
                    )
                    sc = np.zeros(M_la, dtype=np.float32)
                    dm = la["done"] != 0
                    if np.any(dm):
                        w_d = la["winner"][dm]
                        p_d = np.repeat(la_pls, C)[dm]
                        sc[dm] = np.where(w_d == p_d, 1.0, np.where(w_d == 0, 0.0, -1.0))
                    lv = np.flatnonzero(~dm)
                    if lv.size > 0:
                        nb = device.type == "cuda"
                        with torch.inference_mode(), _amp_ctx(device):
                            if teacher_is_gen8:
                                assert g8_t_main is not None
                                l_bt = _obs_slice_to_tensors(la, lv, device)
                                ltok8, lglob8, lpair = augment_gen8_batch(
                                    l_bt["tok"], l_bt["coords"], l_bt["ftgt"], l_bt["glob"],
                                    l_bt["tok_mask"], l_bt["planet_mask"], l_bt["raw_ships"],
                                    l_bt["raw_x"], l_bt["raw_y"], l_bt["raw_p_rad"], l_bt["raw_p_ships"],
                                    l_bt["raw_p_own_sign"], l_bt["map_diag"], l_bt["fleet_speed"],
                                )
                                lh_c, lh_e = g8_t_main.encode(ltok8, lpair, lglob8, l_bt["tok_mask"])
                                v_g7 = g8_t_main.decode_value_only(lh_c, lh_e, l_bt["tok_mask"]).float().cpu().numpy()
                            else:
                                assert g7_model is not None
                                lh_c, lh_e = g7_model.encode(
                                    torch.from_numpy(la["tok"][lv]).to(device, non_blocking=nb),
                                    torch.from_numpy(la["coords"][lv]).to(device, non_blocking=nb),
                                    torch.from_numpy(la["ftgt"][lv].astype(np.int64)).to(device, non_blocking=nb),
                                    torch.from_numpy(la["glob"][lv]).to(device, non_blocking=nb),
                                    torch.from_numpy(la["tok_mask"][lv]).to(device, non_blocking=nb),
                                )
                                v_g7 = g7_model.decode_value_only(
                                    lh_c, lh_e, torch.from_numpy(la["tok_mask"][lv]).to(device, non_blocking=nb)
                                ).float().cpu().numpy()
                        sc[lv] = 0.72 * v_g7 + 0.28 * la["heur"][lv]

                    qm = sc.reshape(E, C)
                    qp = qm.copy()
                    qp[:, 1] += 0.004
                    best_c = np.argmax(qp, axis=1)
                    tot_la_checks += E
                    for ei, sr in enumerate(la_seats):
                        bc = int(best_c[ei])
                        exit_val[sr] = float(np.clip(qm[ei, bc], -1.0, 1.0))
                        has_ev[sr] = 1
                        if bc != 1 and float(qm[ei, bc] - qm[ei, 1]) > 0.015:
                            k_tgt[sr] = c_tgt[ei, bc]
                            k_pct[sr] = c_pct[ei, bc]
                            k_prim[sr] = c_prim[ei, bc]
                            k_sel[sr] = c_sel[ei, bc]
                            tot_la_overrides += 1

                # Record both seats before stepping
                for pos, e_raw in enumerate(active):
                    e = int(e_raw)
                    for seat_i in (0, 1):
                        r = pos + seat_i * K
                        acc_idx = e + seat_i * cur_n
                        pc = int(obs["p_cnts"][r])
                        fc = int(obs["f_cnts"][r])
                        t_row = obs["tok"][r]
                        own_c = np.where(t_row[:pc, 2] > 0.5, 0, np.where(t_row[:pc, 3] > 0.5, 1, 2)).astype(np.int8)
                        ep_own[acc_idx].append(own_c)
                        ep_ps[acc_idx].append(float(obs["glob"][r, 10]))
                        ep_mar[acc_idx].append(_margin_from_glob(obs["glob"][r]))

                        # Compact planet + fleet slice for this row
                        p_sl = slice(0, pc)
                        f_sl = slice(max_p, max_p + fc)
                        tok_c = np.concatenate([t_row[p_sl], t_row[f_sl]], axis=0).astype(np.float16) if fc > 0 else t_row[p_sl].astype(np.float16)
                        coo_c = np.concatenate([obs["coords"][r, p_sl], obs["coords"][r, f_sl]], axis=0).astype(np.float16) if fc > 0 else obs["coords"][r, p_sl].astype(np.float16)
                        ft_c = np.concatenate([obs["ftgt"][r, p_sl], obs["ftgt"][r, f_sl]], axis=0).astype(np.int16) if fc > 0 else obs["ftgt"][r, p_sl].astype(np.int16)
                        sm_c = np.concatenate([obs["sel_mask"][r, p_sl], obs["sel_mask"][r, f_sl]], axis=0).astype(np.uint8) if fc > 0 else obs["sel_mask"][r, p_sl].astype(np.uint8)
                        rsh_c = np.concatenate([obs["raw_ships"][r, p_sl], obs["raw_ships"][r, f_sl]], axis=0).astype(np.float32) if fc > 0 else obs["raw_ships"][r, p_sl].astype(np.float32)
                        rx_c = np.concatenate([obs["raw_x"][r, p_sl], obs["raw_x"][r, f_sl]], axis=0).astype(np.float32) if fc > 0 else obs["raw_x"][r, p_sl].astype(np.float32)
                        ry_c = np.concatenate([obs["raw_y"][r, p_sl], obs["raw_y"][r, f_sl]], axis=0).astype(np.float32) if fc > 0 else obs["raw_y"][r, p_sl].astype(np.float32)
                        ks_c = np.concatenate([k_sel[r, :, p_sl], k_sel[r, :, f_sl]], axis=1).astype(np.uint8) if fc > 0 else k_sel[r, :, p_sl].astype(np.uint8)
                        kpr_c = k_prim[r].astype(np.int16, copy=True)
                        if max_p > pc:
                            fm = kpr_c >= max_p
                            kpr_c[fm] -= (max_p - pc)

                        ep_records[acc_idx].append(
                            {
                                "p_cnt": pc,
                                "f_cnt": fc,
                                "tok": tok_c,
                                "coords": coo_c,
                                "ftgt": ft_c,
                                "legal_tgt": obs["legal_tgt"][r, :pc].astype(np.uint8),
                                "sel_mask": sm_c,
                                "glob": obs["glob"][r].astype(np.float32),
                                "raw_ships": rsh_c,
                                "raw_x": rx_c,
                                "raw_y": ry_c,
                                "raw_p_rad": obs["raw_p_rad"][r, :pc].astype(np.float32),
                                "raw_p_ships": obs["raw_p_ships"][r, :pc].astype(np.float32),
                                "raw_p_own_sign": np.round(obs["raw_p_own_sign"][r, :pc]).astype(np.int8),
                                "map_diag": float(obs["map_diag"][r]),
                                "fleet_speed": float(obs["fleet_speed"][r]),
                                "k_tgt": k_tgt[r].astype(np.int16),
                                "k_pct": k_pct[r].astype(np.int8),
                                "k_prim": kpr_c,
                                "k_sel": ks_c,
                                "old_lp_gate": np.zeros(km, dtype=np.float32),
                                "old_lp_tgt": np.zeros(km, dtype=np.float32),
                                "old_lp_prim": np.zeros(km, dtype=np.float32),
                                "old_lp_pct": np.zeros(km, dtype=np.float32),
                                "old_lp_sec": np.zeros((km, pc + fc), dtype=np.float32),
                                "has_policy": 1,
                                "has_exit": 1,
                                "exit_weight": 1.0,
                                "has_exit_val": int(has_ev[r]),
                                "exit_val": float(exit_val[r]),
                                "adv": 0.0,
                                "stream_group": "bootstrap",
                            }
                        )

                step_res = env.step_both_seats_multi(
                    k_tgt[:K], k_pct[:K], k_sel[:K], obs["f_ids"][:K], obs["f_cnts"][:K],
                    k_tgt[K:], k_pct[K:], k_sel[K:], obs["f_ids"][K:], obs["f_cnts"][K:],
                    active_indices=active,
                )
                active = active[step_res["done"] == 0]

            # Finalize returns, WDL, and KataGo aux targets for this round's completed games
            rnd_steps: List[Dict[str, Any]] = []
            for e in range(cur_n):
                w = int(env.winner[e])
                for seat_i, pl in ((0, 1), (1, 2)):
                    acc_idx = e + seat_i * cur_n
                    recs = ep_records[acc_idx]
                    ep_len = len(recs)
                    if ep_len == 0:
                        continue
                    z_term = 1.0 if w == pl else (0.0 if w == 0 else -1.0)
                    wdl_t = 2 if w == pl else (1 if w == 0 else 0)
                    for idx_s, st in enumerate(recs):
                        # Discounted terminal outcome
                        st["ret"] = float(z_term * (0.995 ** (ep_len - 1 - idx_s)))
                        st["wdl"] = wdl_t
                        st["has_wdl"] = 1
                        pc_s = int(st["p_cnt"])
                        a_own = np.full((pc_s, n_h), -1, dtype=np.int8)
                        a_prod = np.zeros(n_h, dtype=np.float32)
                        a_val = np.zeros(n_h, dtype=np.bool_)
                        for hi, dh in enumerate(GEN8_AUX_HORIZONS):
                            fi = idx_s + dh
                            if fi < ep_len and len(ep_own[acc_idx][fi]) == pc_s:
                                a_own[:, hi] = ep_own[acc_idx][fi]
                                a_prod[hi] = ep_ps[acc_idx][fi]
                                a_val[hi] = True
                        a_mar = np.zeros((n_mh, 2), dtype=np.float32)
                        a_mv = np.ones(n_mh, dtype=np.bool_)
                        for mi, dh in enumerate(GEN8_MARGIN_HORIZONS):
                            fi = idx_s + dh
                            a_mar[mi] = ep_mar[acc_idx][fi] if fi < ep_len else np.array([z_term, z_term], dtype=np.float32)
                        st["aux_own"] = a_own
                        st["aux_prod"] = a_prod
                        st["aux_valid"] = a_val
                        st["aux_margin"] = a_mar
                        st["aux_margin_valid"] = a_mv
                    rnd_steps.extend(recs)
            buf_r = _pack_episode_steps_to_buffer(rnd_steps, max_p=max_p, k_max=km)
            if buf_r is not None:
                all_bufs.append(buf_r)
            tot_games += cur_n

    full_buf = Gen8TensorBuffer.concat(all_bufs)
    gen_sec = time.time() - t0
    print(
        f"[gen8 bootstrap] Generated {tot_games} self-play games ({len(full_buf):,} transitions) from "
        f"{teacher_path.name} in {gen_sec:.1f}s (open lookahead overrides={tot_la_overrides}/{tot_la_checks})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.15)
    last_m: Dict[str, float] = {}
    for ep in range(max(1, int(epochs))):
        last_m = gen8_ppo_exit_update(
            model, optimizer, full_buf, device,
            epochs=1,
            batch_size=int(batch_size),
            val_mse_coef=0.50,
            val_wdl_coef=0.45,
            exit_val_blend=0.35,
            aux_own_coef=0.15,
            aux_prod_coef=0.10,
            aux_margin_coef=0.15,
            aux_detach_trunk=False,
            logit_reg_coef=1.0e-4,
            supervised_only=True,
            rng=rng,
        )
        sched.step()
        print(
            f"[gen8 bootstrap] ep={ep+1}/{epochs} lr={optimizer.param_groups[0]['lr']:.2e} "
            f"loss={last_m.get('loss', 0):.4f} ce={last_m.get('exit_loss', 0):.4f} "
            f"wdl={last_m.get('val_wdl', 0):.4f} mse={last_m.get('val_mse', 0):.4f} "
            f"aux={last_m.get('aux_loss', 0):.4f}",
            flush=True,
        )

    meta = {
        "stage": "gen8_bootstrap_from_gen7",
        "teacher_ckpt": str(teacher_path),
        "teacher_meta_games": g7_meta.get("total_games", 0),
        "bootstrap_games": tot_games,
        "bootstrap_transitions": len(full_buf),
        "bootstrap_la_overrides": tot_la_overrides,
        "bootstrap_epochs": int(epochs),
        "bootstrap_loss": round(float(last_m.get("loss", 0.0)), 4),
    }
    save_gen8_checkpoint(save_path, model, meta=meta, fp16=False, include_aux=True)
    print(f"[gen8 bootstrap] Saved warm-start checkpoint -> {save_path} ({time.time() - t0:.1f}s total)", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Stage 1: Full Online Playout-Cap ExIt + Multi-Step AR PPO + PFSP Self-Play
# ---------------------------------------------------------------------------


def _run_exploiter_phase(
    main_model: GalconGen8Transformer,
    pool: Gen8LeaguePool,
    base_kwargs: Dict[str, Any],
    *,
    it: int,
    lr_now: float,
    n_iters: int,
    n_envs: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Train a main exploiter (a fork of ``main_model``) purely against the frozen main, then pin it in ``pool``.

    Reuses ``train_selfplay_gen8`` in a throwaway directory: its pool holds only the frozen main, so
    with ``live_frac=0`` nearly every env is exploiter vs. main. ExIt, anchors and snapshots are off.
    """
    import tempfile

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="gen8_exploiter_") as td_s:
        td = Path(td_s)
        main_ckpt = td / "main_frozen.pt"
        save_gen8_checkpoint(main_ckpt, main_model, meta={"tag": f"exploit_target_i{it}"}, fp16=False, include_aux=True)
        kw = dict(base_kwargs)
        kw.update(
            save_path=td / "exploiter.pt",
            init_ckpt=main_ckpt,
            state_path=td / "exploiter_state.pt",
            pool_dir=td / "pool",
            tb_logdir=None,
            iters=max(1, int(n_iters)),
            n_envs=max(2, int(n_envs)),
            live_frac=0.0,
            exit_envs=0,
            anchor_episodes=0,
            include_own_anchors=False,
            include_arena_anchors=False,
            snap_every=0,
            lr=float(lr_now),
            lr_end=float(lr_now),
            lr_iter_offset=0,
            exploiter_every=0,
            seed=int(base_kwargs.get("seed", 81001)) + 7919 * (int(it) + 1),
        )
        meta = train_selfplay_gen8(**kw)
        exp_model, _ = load_gen8_bundle(td / "exploiter.pt", device=device)
        entry = pool.add_snapshot(exp_model, step=int(it), tag=f"exploiter_i{it}", pinned=True)
    print(
        f"[gen8 exploiter] i{it}: trained {kw['iters']} iters x {kw['n_envs']} envs vs frozen main, "
        f"added pool snap #{entry['id']} ({time.time() - t0:.1f}s) {pool.summary_str()}",
        flush=True,
    )
    return {"entry": entry, "meta": meta}


def train_selfplay_gen8(
    *,
    save_path: str | Path,
    init_ckpt: Optional[str | Path] = None,
    state_path: Optional[str | Path] = None,
    pool_dir: Optional[str | Path] = None,
    tb_logdir: Optional[str | Path] = None,
    d_model: int = 160,
    n_heads: int = 5,
    n_layers: int = 5,
    dim_ff: int = 320,
    pair_dim: int = GEN8_PAIR_DIM,
    per_layer_pair_bias: bool = False,
    midgame_k_max: int = GEN8_MIDGAME_K_MAX,
    iters: int = 35,
    n_envs: int = 128,
    exit_envs: int = 24,
    exit_mid_prob: float = 0.15,
    exit_horizon_open: int = 16,
    exit_horizon_mid: int = 8,
    exit_val_weight_open: float = 0.72,
    exit_val_weight_mid: float = 0.85,
    exit_margin: float = 0.015,
    exit_pol_coef: float = 0.35,
    exit_val_blend: float = 0.45,
    max_ticks: int = 240,
    s16_frac: float = 0.25,
    s20_frac: float = 0.0,
    live_frac: float = 0.55,
    anchor_episodes: int = 16,
    anchor_every: int = 2,
    anchor_workers: int = 6,
    include_own_anchors: bool = True,
    include_arena_anchors: bool = False,
    ppo_epochs: int = 3,
    batch_size: int = 1024,
    lr: float = 8.0e-5,
    lr_end: float = 1.5e-5,
    total_iters_sched: int = 600,
    lr_iter_offset: int = 0,
    clip_eps: float = 0.20,
    target_kl: float = 0.035,
    gamma: float = 0.995,
    lam: float = 0.95,
    pbrs_coef: float = 0.12,
    speed_bonus: float = 0.08,
    val_mse_coef: float = 0.45,
    val_wdl_coef: float = 0.35,
    aux_own_coef: float = 0.15,
    aux_prod_coef: float = 0.10,
    aux_margin_coef: float = 0.15,
    aux_warmup_iters: int = 5,
    gate_ent_coef: float = 0.004,
    tgt_ent_coef: float = 0.0003,
    prim_ent_coef: float = 0.0005,
    pct_ent_coef: float = 0.0005,
    sec_planet_ent_coef: float = 0.015,
    sec_fleet_ent_coef: float = 0.002,
    sec_fleet_prior_p: float = 0.06,
    logit_reg_coef: float = 1.0e-4,
    temperature: float = 1.0,
    snap_every: int = 25,
    max_pool: int = 24,
    cpp_threads: int = 8,
    arena_root: Path = DEFAULT_ARENA_ROOT,
    seed: int = 81001,
    device_str: str = "auto",
    ppo_ratio_mode: str = "per_head",
    exit_soft_tau: float = 0.0,
    exit_opp_replies: int = 1,
    torch_compile: bool = False,
    exploiter_every: int = 0,
    exploiter_iters: int = 4,
    exploiter_envs: int = 64,
) -> Dict[str, Any]:
    """Run Stage 1 Gen 8 online Playout-Cap ExIt + multi-step AR PPO + PFSP league training.

    Opt-in upgrades (all off by default, so runs reproduce the previous behaviour):
      * ``ppo_ratio_mode="joint_scalar"``: see ``gen8_ppo_exit_update``.
      * ``exit_soft_tau`` / ``exit_opp_replies``: soft ExIt targets, see ``_run_online_exit_step``.
      * ``torch_compile``: compile the trunk in place on CUDA, see ``maybe_compile_gen8``.
      * ``exploiter_every = N > 0``: every N iterations, fork the current main, train it for
        ``exploiter_iters`` iterations purely against the frozen main (``exploiter_envs`` envs, no
        ExIt/anchors), and add it to the PFSP pool as a pinned ``exploiter_i*`` snapshot.
    """
    _call_kwargs = dict(locals())
    t_start = time.time()
    device = _resolve_device(device_str)
    save_p = Path(save_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)
    st_p = Path(state_path) if state_path is not None else save_p.with_name(f"{save_p.stem}_trainer_state.pt")
    p_dir = Path(pool_dir) if pool_dir is not None else save_p.parent / "gen8_league_pool"

    pool = Gen8LeaguePool(p_dir, max_snaps=max_pool)
    start_iter = 0
    total_games = 0
    total_transitions = 0
    loaded_aux = False

    if st_p.is_file():
        st_blob = torch.load(str(st_p), map_location="cpu", weights_only=False)
        mcfg = {k: v for k, v in dict(st_blob["model_config"]).items() if k != "model_class"}
        model = GalconGen8Transformer(**mcfg).to(device)
        loaded_aux = load_gen8_state_dict(model, st_blob["model_state_dict"])
        optimizer = _build_gen8_optimizer(model, lr=float(lr))
        if "optimizer_state_dict" in st_blob:
            try:
                optimizer.load_state_dict(st_blob["optimizer_state_dict"])
            except Exception:
                pass
        if "league_pool" in st_blob:
            pool.load_state_dict(st_blob["league_pool"])
        start_iter = int(st_blob.get("iter", 0))
        total_games = int(st_blob.get("total_games", 0))
        total_transitions = int(st_blob.get("total_transitions", 0))
        print(
            f"[gen8] Resumed trainer_state from {st_p.name} @ iter={start_iter} "
            f"games={total_games:,} {pool.summary_str()} loaded_aux={loaded_aux}",
            flush=True,
        )
    elif init_ckpt is not None and Path(init_ckpt).is_file():
        model, imeta = load_gen8_bundle(init_ckpt, device=device)
        # Check whether aux keys were present in init_ckpt
        raw_blob = torch.load(str(init_ckpt), map_location="cpu", weights_only=False)
        loaded_aux = any(k.startswith("aux_own_head.") for k in raw_blob.get("model_state_dict", {}).keys())
        optimizer = _build_gen8_optimizer(model, lr=float(lr))
        total_games = int(imeta.get("total_games", 0))
        print(
            f"[gen8] Warm-started from {Path(init_ckpt).name} (loaded_aux={loaded_aux}) on {device}",
            flush=True,
        )
    else:
        model = build_galcon_gen8_transformer(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, dim_ff=dim_ff
        ).to(device)
        optimizer = _build_gen8_optimizer(model, lr=float(lr))
        print(f"[gen8] Initialized fresh GalconGen8Transformer ({model.config}) on {device}", flush=True)

    maybe_compile_gen8(model, device, bool(torch_compile))

    # Seed initial snapshot if pool empty
    if not pool.entries:
        pool.add_snapshot(model, step=start_iter, tag="seed", pinned=True)

    anchors = _resolve_gen8_anchors(
        arena_root=arena_root,
        include_own_models=include_own_anchors,
        include_arena_anchors=include_arena_anchors,
    )
    tb_writer = None
    if tb_logdir is not None:
        try:
            from torch.utils.tensorboard import SummaryWriter

            Path(tb_logdir).mkdir(parents=True, exist_ok=True)
            tb_writer = SummaryWriter(log_dir=str(tb_logdir))
        except Exception:
            tb_writer = None

    rng = random.Random(int(seed) + start_iter * 997)
    max_p = GEN8_MAX_PLANETS
    km = GEN8_MAX_SUBORDERS
    n_h = len(GEN8_AUX_HORIZONS)
    n_mh = len(GEN8_MARGIN_HORIZONS)
    n_env_eff = max(2, int(n_envs))
    exit_n = max(0, min(n_env_eff, int(exit_envs)))
    end_iter = start_iter + max(1, int(iters))

    anchor_exec: Optional[ProcessPoolExecutor] = None
    if anchors and anchor_episodes > 0 and anchor_workers > 0:
        anchor_exec = ProcessPoolExecutor(
            max_workers=max(1, int(anchor_workers)),
            mp_context=_mp_context_for_workers(),
        )

    last_iter_summary: Dict[str, Any] = {}
    try:
        with Gen8VecEnv(n_env_eff, max_p=max_p, max_f=GEN8_MAX_FLEETS, n_threads=cpp_threads) as env:
            for it in range(start_iter, end_iter):
                it_t0 = time.time()
                # Cosine LR schedule across total_iters_sched (supports clean warm restarts via lr_iter_offset)
                eff_it = max(0, int(it) - int(lr_iter_offset))
                prog = min(1.0, float(eff_it) / max(1.0, float(total_iters_sched)))
                cur_lr = float(lr_end) + 0.5 * (float(lr) - float(lr_end)) * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

                # Decide live self-play vs PFSP league env assignment
                n_live = max(1, int(round(n_env_eff * float(live_frac))))
                if not pool.entries:
                    n_live = n_env_eff
                n_pfsp = n_env_eff - n_live
                env_opp_snap: List[Optional[Dict[str, Any]]] = [None] * n_env_eff
                env_learner_seat = np.ones(n_env_eff, dtype=np.int32)  # used for PFSP envs (1 or 2)
                if n_pfsp > 0:
                    snaps = pool.sample_opponents(min(4, len(pool.entries)), rng)
                    for e in range(n_live, n_env_eff):
                        env_opp_snap[e] = snaps[(e - n_live) % len(snaps)]
                        env_learner_seat[e] = 1 if (e % 2 == 0) else 2

                # Launch async CPU anchor sparring concurrently with GPU rollout
                anchor_futs = []
                if anchor_exec is not None and (it % max(1, int(anchor_every)) == 0):
                    anc_eps: List[Dict[str, Any]] = []
                    for a_i in range(int(anchor_episodes)):
                        sp = _sample_gen8_env_spec(rng, s16_frac=s16_frac, s20_frac=s20_frac, max_ticks=int(max_ticks))
                        anc_eps.append(
                            {
                                "opp_spec": anchors[rng.randrange(len(anchors))],
                                "seat": 1 if (a_i % 2 == 0) else 2,
                                "seed": sp.seed,
                                "num_planets": sp.num_planets,
                                "width": sp.width,
                                "height": sp.height,
                                "max_ticks": sp.max_ticks,
                                "neutral_ships_max": sp.neutral_ships_max,
                                "allow_redirect": sp.allow_redirect,
                            }
                        )
                    cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    for ch in _pack_anchor_chunks(anc_eps, int(anchor_workers)):
                        anchor_futs.append(
                            anchor_exec.submit(
                                _anchor_worker_gen8,
                                {
                                    "model_config": dict(model.config),
                                    "state_dict": cpu_sd,
                                    "episodes": ch,
                                    "temperature": float(temperature),
                                    "gamma": float(gamma),
                                    "lam": float(lam),
                                    "pbrs_coef": float(pbrs_coef),
                                    "speed_bonus": float(speed_bonus),
                                    "arena_root": str(arena_root),
                                },
                            )
                        )

                # Reset lockstep vectorized envs
                specs = [
                    make_env_spec(
                        rng.randint(1, 2_000_000_000),
                        is_s16=(rng.random() < float(s16_frac)),
                        allow_redirect=True,
                        max_ticks=int(max_ticks),
                    )
                    for _ in range(n_env_eff)
                ]
                env.reset_all(specs)
                phi_prev_p1 = np.array([
                    _pbrs_opening_weight(0) * float(env.phi_p1[e]) if pbrs_coef != 0.0 else 0.0
                    for e in range(n_env_eff)
                ], dtype=np.float64)

                # Per-(env, seat) trajectory accumulators for learner seats only
                is_learner = np.zeros((n_env_eff, 2), dtype=np.bool_)
                is_learner[:n_live, :] = True
                for e in range(n_live, n_env_eff):
                    is_learner[e, int(env_learner_seat[e]) - 1] = True

                ep_steps: List[List[Dict[str, Any]]] = [[] for _ in range(2 * n_env_eff)]
                ep_own: List[List[np.ndarray]] = [[] for _ in range(2 * n_env_eff)]
                ep_ps: List[List[float]] = [[] for _ in range(2 * n_env_eff)]
                ep_mar: List[List[np.ndarray]] = [[] for _ in range(2 * n_env_eff)]

                roll_holds = 0
                roll_k2 = 0
                roll_ticks = 0
                roll_sends = 0
                roll_redirs = 0
                roll_exit_checks = 0
                roll_exit_overrides = 0
                roll_exit_c_counts = np.zeros(7, dtype=np.int64)
                roll_gate0_sum = 0.0
                roll_gate0_open_sum = 0.0
                roll_gate0_open_n = 0
                roll_gate0_mid_sum = 0.0
                roll_gate0_mid_n = 0

                model.eval()
                active = np.arange(n_env_eff, dtype=np.int64)

                while active.size > 0:
                    obs = env.extract_both_seats(trim_fleets=True, active_indices=active)
                    K = int(active.size)
                    cur_t = int(obs["cur_t"])
                    ticks_now = env.tick[active]

                    # Partition 2K rows into learner rows vs PFSP snapshot groups
                    learner_rows_l: List[int] = []
                    opp_groups: Dict[int, Tuple[Dict[str, Any], List[int]]] = {}
                    for pos, e_raw in enumerate(active):
                        e = int(e_raw)
                        for s_i in (0, 1):
                            r = pos + s_i * K
                            if is_learner[e, s_i]:
                                learner_rows_l.append(r)
                            else:
                                snap = env_opp_snap[e]
                                assert snap is not None
                                sid = int(snap["id"])
                                if sid not in opp_groups:
                                    opp_groups[sid] = (snap, [])
                                opp_groups[sid][1].append(r)

                    learner_rows = np.asarray(learner_rows_l, dtype=np.int64)
                    # Determine which learner rows will run online Playout-Cap ExIt on this tick
                    exit_sel_mask = np.zeros(len(learner_rows), dtype=np.bool_)
                    if exit_n > 0 and len(learner_rows) > 0:
                        for li, r in enumerate(learner_rows):
                            pos = int(r % K)
                            e = int(active[pos])
                            if e >= min(exit_n, n_live):
                                continue
                            tk = int(ticks_now[pos])
                            if tk in GEN8_EXIT_OPENING_TICKS:
                                exit_sel_mask[li] = True
                            elif tk >= 40 and rng.random() < float(exit_mid_prob):
                                exit_sel_mask[li] = True

                    need_cache = bool(exit_sel_mask.any())
                    pol_out = _batched_gen8_act(
                        model, obs, learner_rows, device, max_p,
                        temperature=float(temperature), greedy=False, need_value=True,
                        return_cache=need_cache,
                    )

                    all_tgt = np.full((2 * K, km), -1, dtype=np.int32)
                    all_pct = np.full((2 * K, km), 9, dtype=np.int32)
                    all_prim = np.full((2 * K, km), -1, dtype=np.int32)
                    all_sel = np.zeros((2 * K, km, cur_t), dtype=np.uint8)

                    if learner_rows.size > 0:
                        all_tgt[learner_rows] = pol_out["k_tgt"]
                        all_pct[learner_rows] = pol_out["k_pct"]
                        all_prim[learner_rows] = pol_out["k_prim"]
                        all_sel[learner_rows] = pol_out["k_sel"]

                    # Run grouped PFSP opponent snapshots
                    for _sid, (snap, o_rows_l) in opp_groups.items():
                        o_rows = np.asarray(o_rows_l, dtype=np.int64)
                        opp_m = pool.get_model(snap, device)
                        opp_out = _batched_gen8_act(
                            opp_m, obs, o_rows, device, max_p,
                            temperature=0.85, greedy=False, need_value=False,
                        )
                        all_tgt[o_rows] = opp_out["k_tgt"]
                        all_pct[o_rows] = opp_out["k_pct"]
                        all_prim[o_rows] = opp_out["k_prim"]
                        all_sel[o_rows] = opp_out["k_sel"]

                    # Online Playout-Cap ExIt on selected learner seats
                    row_has_policy = pol_out["has_policy"].copy()
                    row_has_exit = np.zeros(len(learner_rows), dtype=np.uint8)
                    row_exit_w = np.zeros(len(learner_rows), dtype=np.float32)
                    row_has_ev = np.zeros(len(learner_rows), dtype=np.uint8)
                    row_ev = np.zeros(len(learner_rows), dtype=np.float32)

                    if need_cache:
                        ex_pos = np.flatnonzero(exit_sel_mask)
                        ex_rows = learner_rows[ex_pos]
                        ex_eids = active[ex_rows % K]
                        ex_pls = np.where(ex_rows < K, 1, 2).astype(np.int32)
                        ex_res = _run_online_exit_step(
                            env, model, obs, active,
                            ex_rows, ex_eids, ex_pls, ex_pos, pol_out,
                            all_tgt, all_pct, all_prim, all_sel,
                            max_p=max_p,
                            device=device,
                            exit_horizon_open=int(exit_horizon_open),
                            exit_horizon_mid=int(exit_horizon_mid),
                            exit_val_weight_open=float(exit_val_weight_open),
                            exit_val_weight_mid=float(exit_val_weight_mid),
                            exit_margin=float(exit_margin),
                            exit_soft_tau=float(exit_soft_tau),
                            exit_opp_replies=int(exit_opp_replies),
                            rng=rng,
                        )
                        roll_exit_checks += len(ex_pos)
                        roll_exit_overrides += int(ex_res["overridden"].sum())
                        for ci_v in ex_res["c_star"]:
                            if 0 <= int(ci_v) < 7:
                                roll_exit_c_counts[int(ci_v)] += 1
                        for j, li in enumerate(ex_pos):
                            row_has_ev[li] = 1 if ex_res["has_exit_val"][j] else 0
                            row_ev[li] = float(ex_res["exit_val"][j])
                            if ex_res["overridden"][j]:
                                # CRITICAL: disable PPO on overridden ticks -> zero off-policy ratio bias!
                                row_has_policy[li] = 0
                                row_has_exit[li] = 1 if ex_res["has_exit"][j] else 0
                                row_exit_w[li] = float(ex_res["exit_weight"][j])

                    # Step environment with final multi-orders
                    step_res = env.step_both_seats_multi(
                        all_tgt[:K], all_pct[:K], all_sel[:K], obs["f_ids"][:K], obs["f_cnts"][:K],
                        all_tgt[K:], all_pct[K:], all_sel[K:], obs["f_ids"][K:], obs["f_cnts"][K:],
                        active_indices=active,
                    )

                    # Compute opening-only policy-invariant PBRS step rewards
                    step_r_p1 = np.zeros(K, dtype=np.float64)
                    if pbrs_coef != 0.0:
                        for pos, e_raw in enumerate(active):
                            e = int(e_raw)
                            w_next = 0.0 if step_res["done"][pos] else _pbrs_opening_weight(int(step_res["tick"][pos]))
                            phi_next = w_next * float(step_res["phi_p1"][pos]) if w_next > 0.0 else 0.0
                            step_r_p1[pos] = float(pbrs_coef) * (float(gamma) * phi_next - phi_prev_p1[e])
                            phi_prev_p1[e] = phi_next

                    # Record learner transitions
                    for li, r in enumerate(learner_rows):
                        pos = int(r % K)
                        s_i = 0 if r < K else 1
                        e = int(active[pos])
                        acc_idx = e + s_i * n_env_eff
                        pc = int(obs["p_cnts"][r])
                        fc = int(obs["f_cnts"][r])

                        g0p = float(pol_out["gate0_prob"][li])
                        roll_gate0_sum += g0p
                        if int(ticks_now[pos]) < 40:
                            roll_gate0_open_sum += g0p
                            roll_gate0_open_n += 1
                        else:
                            roll_gate0_mid_sum += g0p
                            roll_gate0_mid_n += 1

                        roll_ticks += 1
                        if int(all_tgt[r, 0]) < 0:
                            roll_holds += 1
                        if km >= 2 and int(all_tgt[r, 1]) >= 0:
                            roll_k2 += 1
                        if s_i == 0:
                            roll_sends += int(step_res["sends_p1"][pos])
                            roll_redirs += int(step_res["redirs_p1"][pos])
                        else:
                            roll_sends += int(step_res["sends_p2"][pos])
                            roll_redirs += int(step_res["redirs_p2"][pos])

                        t_row = obs["tok"][r]
                        own_c = np.where(t_row[:pc, 2] > 0.5, 0, np.where(t_row[:pc, 3] > 0.5, 1, 2)).astype(np.int8)
                        ep_own[acc_idx].append(own_c)
                        ep_ps[acc_idx].append(float(obs["glob"][r, 10]))
                        ep_mar[acc_idx].append(_margin_from_glob(obs["glob"][r]))

                        p_sl = slice(0, pc)
                        f_sl = slice(max_p, max_p + fc)
                        tok_c = np.concatenate([t_row[p_sl], t_row[f_sl]], axis=0).astype(np.float16) if fc > 0 else t_row[p_sl].astype(np.float16)
                        coo_c = np.concatenate([obs["coords"][r, p_sl], obs["coords"][r, f_sl]], axis=0).astype(np.float16) if fc > 0 else obs["coords"][r, p_sl].astype(np.float16)
                        ft_c = np.concatenate([obs["ftgt"][r, p_sl], obs["ftgt"][r, f_sl]], axis=0).astype(np.int16) if fc > 0 else obs["ftgt"][r, p_sl].astype(np.int16)
                        sm_c = np.concatenate([obs["sel_mask"][r, p_sl], obs["sel_mask"][r, f_sl]], axis=0).astype(np.uint8) if fc > 0 else obs["sel_mask"][r, p_sl].astype(np.uint8)
                        rsh_c = np.concatenate([obs["raw_ships"][r, p_sl], obs["raw_ships"][r, f_sl]], axis=0).astype(np.float32) if fc > 0 else obs["raw_ships"][r, p_sl].astype(np.float32)
                        rx_c = np.concatenate([obs["raw_x"][r, p_sl], obs["raw_x"][r, f_sl]], axis=0).astype(np.float32) if fc > 0 else obs["raw_x"][r, p_sl].astype(np.float32)
                        ry_c = np.concatenate([obs["raw_y"][r, p_sl], obs["raw_y"][r, f_sl]], axis=0).astype(np.float32) if fc > 0 else obs["raw_y"][r, p_sl].astype(np.float32)
                        ks_c = np.concatenate([all_sel[r, :, p_sl], all_sel[r, :, f_sl]], axis=1).astype(np.uint8) if fc > 0 else all_sel[r, :, p_sl].astype(np.uint8)
                        lps_c = np.concatenate([pol_out["lp_sec"][li, :, p_sl], pol_out["lp_sec"][li, :, f_sl]], axis=1).astype(np.float32) if fc > 0 else pol_out["lp_sec"][li, :, p_sl].astype(np.float32)
                        kpr_c = all_prim[r].astype(np.int16, copy=True)
                        if max_p > pc:
                            fm = kpr_c >= max_p
                            kpr_c[fm] -= (max_p - pc)

                        sr_val = float(step_r_p1[pos]) if s_i == 0 else float(-step_r_p1[pos])
                        sg = "live" if e < n_live else f"pfsp:{int(env_opp_snap[e]['id'])}"
                        ep_steps[acc_idx].append(
                            {
                                "p_cnt": pc,
                                "f_cnt": fc,
                                "tok": tok_c,
                                "coords": coo_c,
                                "ftgt": ft_c,
                                "legal_tgt": obs["legal_tgt"][r, :pc].astype(np.uint8),
                                "sel_mask": sm_c,
                                "glob": obs["glob"][r].astype(np.float32),
                                "raw_ships": rsh_c,
                                "raw_x": rx_c,
                                "raw_y": ry_c,
                                "raw_p_rad": obs["raw_p_rad"][r, :pc].astype(np.float32),
                                "raw_p_ships": obs["raw_p_ships"][r, :pc].astype(np.float32),
                                "raw_p_own_sign": np.round(obs["raw_p_own_sign"][r, :pc]).astype(np.int8),
                                "map_diag": float(obs["map_diag"][r]),
                                "fleet_speed": float(obs["fleet_speed"][r]),
                                "k_tgt": all_tgt[r].astype(np.int16),
                                "k_pct": all_pct[r].astype(np.int8),
                                "k_prim": kpr_c,
                                "k_sel": ks_c,
                                "old_lp_gate": pol_out["lp_gate"][li].astype(np.float32),
                                "old_lp_tgt": pol_out["lp_tgt"][li].astype(np.float32),
                                "old_lp_prim": pol_out["lp_prim"][li].astype(np.float32),
                                "old_lp_pct": pol_out["lp_pct"][li].astype(np.float32),
                                "old_lp_sec": lps_c,
                                "val": float(pol_out["val"][li]),
                                "reward": sr_val,
                                "has_policy": int(row_has_policy[li]),
                                "has_exit": int(row_has_exit[li]),
                                "exit_weight": float(row_exit_w[li]),
                                "has_exit_val": int(row_has_ev[li]),
                                "exit_val": float(row_ev[li]),
                                "stream_group": sg,
                            }
                        )

                    active = active[step_res["done"] == 0]

                # Finalize GAE, unshaped returns, WDL, aux targets, and PFSP WR stats
                pfsp_wdl: Dict[int, List[int]] = {}
                all_vec_steps: List[Dict[str, Any]] = []
                for e in range(n_env_eff):
                    w = int(env.winner[e])
                    t_end = int(env.tick[e])
                    sp_fac = float(speed_bonus) * max(0.0, 1.0 - float(t_end) / max(1.0, float(specs[e].max_ticks)))
                    for s_i, pl in ((0, 1), (1, 2)):
                        if not is_learner[e, s_i]:
                            continue
                        acc_idx = e + s_i * n_env_eff
                        recs = ep_steps[acc_idx]
                        ep_len = len(recs)
                        if ep_len == 0:
                            continue
                        if w == pl:
                            term_r, wdl_t, z_term = 1.0 + sp_fac, 2, 1.0
                            pf_idx = 0
                        elif w == 0:
                            term_r, wdl_t, z_term = 0.0, 1, 0.0
                            pf_idx = 1
                        else:
                            term_r, wdl_t, z_term = -1.0 - sp_fac, 0, -1.0
                            pf_idx = 2
                        if e >= n_live and env_opp_snap[e] is not None:
                            sid = int(env_opp_snap[e]["id"])
                            pfsp_wdl.setdefault(sid, [0, 0, 0])[pf_idx] += 1

                        recs[-1]["reward"] += term_r
                        gae, next_v = 0.0, 0.0
                        gae_u, next_vu = 0.0, 0.0
                        for idx_s in range(ep_len - 1, -1, -1):
                            st = recs[idx_s]
                            delta = st["reward"] + float(gamma) * next_v - st["val"]
                            gae = delta + float(gamma) * float(lam) * gae
                            st["adv"] = float(gae)
                            if pbrs_coef != 0.0:
                                r_u = term_r if idx_s == ep_len - 1 else 0.0
                                delta_u = r_u + float(gamma) * next_vu - st["val"]
                                gae_u = delta_u + float(gamma) * float(lam) * gae_u
                                st["ret"] = float(gae_u + st["val"])
                                next_vu = st["val"]
                            else:
                                st["ret"] = float(gae + st["val"])
                            st["wdl"] = wdl_t
                            st["has_wdl"] = 1
                            next_v = st["val"]

                            pc_s = int(st["p_cnt"])
                            a_own = np.full((pc_s, n_h), -1, dtype=np.int8)
                            a_prod = np.zeros(n_h, dtype=np.float32)
                            a_val = np.zeros(n_h, dtype=np.bool_)
                            for hi, dh in enumerate(GEN8_AUX_HORIZONS):
                                fi = idx_s + dh
                                if fi < ep_len and len(ep_own[acc_idx][fi]) == pc_s:
                                    a_own[:, hi] = ep_own[acc_idx][fi]
                                    a_prod[hi] = ep_ps[acc_idx][fi]
                                    a_val[hi] = True
                            a_mar = np.zeros((n_mh, 2), dtype=np.float32)
                            a_mv = np.ones(n_mh, dtype=np.bool_)
                            for mi, dh in enumerate(GEN8_MARGIN_HORIZONS):
                                fi = idx_s + dh
                                a_mar[mi] = ep_mar[acc_idx][fi] if fi < ep_len else np.array([z_term, z_term], dtype=np.float32)
                            st["aux_own"] = a_own
                            st["aux_prod"] = a_prod
                            st["aux_valid"] = a_val
                            st["aux_margin"] = a_mar
                            st["aux_margin_valid"] = a_mv
                        all_vec_steps.extend(recs)

                for sid, (w_c, d_c, l_c) in pfsp_wdl.items():
                    pool.update_wr(sid, w_c, d_c, l_c)

                # Collect async CPU anchor games
                anc_steps: List[Dict[str, Any]] = []
                anc_games = 0
                anc_w = anc_d = anc_l = 0
                anc_by_opp: Dict[str, List[int]] = {}
                for fut in as_completed(anchor_futs):
                    tr_c, st_c = fut.result()
                    anc_steps.extend(tr_c)
                    anc_games += int(st_c["games"])
                    anc_w += int(st_c["wins"])
                    anc_d += int(st_c["draws"])
                    anc_l += int(st_c["losses"])
                    for k_opp, wdl_v in st_c.get("by_opp", {}).items():
                        cur = anc_by_opp.setdefault(k_opp, [0, 0, 0])
                        cur[0] += wdl_v[0]
                        cur[1] += wdl_v[1]
                        cur[2] += wdl_v[2]

                bufs: List[Gen8TensorBuffer] = []
                vec_buf = _pack_episode_steps_to_buffer(all_vec_steps, max_p=max_p, k_max=km)
                if vec_buf is not None:
                    bufs.append(vec_buf)
                anc_buf = _pack_episode_steps_to_buffer(anc_steps, max_p=max_p, k_max=km)
                if anc_buf is not None:
                    bufs.append(anc_buf)
                if not bufs:
                    continue
                full_buf = Gen8TensorBuffer.concat(bufs)

                # Detach aux trunk only during fresh-head warmup (if aux wasn't already loaded)
                detach_aux = (not loaded_aux) and ((it - start_iter) < int(aux_warmup_iters))

                upd = gen8_ppo_exit_update(
                    model, optimizer, full_buf, device,
                    epochs=int(ppo_epochs),
                    batch_size=int(batch_size),
                    clip_eps=float(clip_eps),
                    target_kl=float(target_kl),
                    exit_pol_coef=float(exit_pol_coef),
                    val_mse_coef=float(val_mse_coef),
                    val_wdl_coef=float(val_wdl_coef),
                    exit_val_blend=float(exit_val_blend),
                    aux_own_coef=float(aux_own_coef),
                    aux_prod_coef=float(aux_prod_coef),
                    aux_margin_coef=float(aux_margin_coef),
                    aux_detach_trunk=detach_aux,
                    gate_ent_coef=float(gate_ent_coef),
                    tgt_ent_coef=float(tgt_ent_coef),
                    prim_ent_coef=float(prim_ent_coef),
                    pct_ent_coef=float(pct_ent_coef),
                    sec_planet_ent_coef=float(sec_planet_ent_coef),
                    sec_fleet_ent_coef=float(sec_fleet_ent_coef),
                    sec_fleet_prior_p=float(sec_fleet_prior_p),
                    logit_reg_coef=float(logit_reg_coef),
                    temperature=float(temperature),
                    rng=rng,
                    ppo_ratio_mode=str(ppo_ratio_mode),
                )

                total_games += n_env_eff + anc_games
                total_transitions += len(full_buf)

                if snap_every > 0 and ((it + 1) % int(snap_every) == 0):
                    pool.add_snapshot(model, step=it + 1, tag=f"i{it+1}")

                if int(exploiter_every) > 0 and ((it + 1) % int(exploiter_every) == 0):
                    model.eval()
                    _run_exploiter_phase(
                        model, pool, _call_kwargs,
                        it=it + 1, lr_now=cur_lr,
                        n_iters=int(exploiter_iters), n_envs=int(exploiter_envs),
                        device=device,
                    )

                hold_pct = 100.0 * roll_holds / max(1, roll_ticks)
                k2_pct = 100.0 * roll_k2 / max(1, roll_ticks)
                s_pt = roll_sends / max(1, roll_ticks)
                r_pt = roll_redirs / max(1, roll_ticks)
                ph_open = 100.0 * (1.0 - roll_gate0_open_sum / roll_gate0_open_n) if roll_gate0_open_n > 0 else 0.0
                ph_mid = 100.0 * (1.0 - roll_gate0_mid_sum / roll_gate0_mid_n) if roll_gate0_mid_n > 0 else 0.0
                ex_ovr_pct = 100.0 * roll_exit_overrides / max(1, roll_exit_checks)
                dt_it = time.time() - it_t0
                anc_str = f" anc={anc_w}-{anc_d}-{anc_l}" if anc_games > 0 else ""
                print(
                    f"[gen8 it={it+1:04d}] g={total_games:,} tr={len(full_buf):,} lr={cur_lr:.2e} "
                    f"loss={upd.get('loss',0):.3f} ppo={upd.get('ppo_loss',0):.3f} exit={upd.get('exit_loss',0):.3f} "
                    f"wdl={upd.get('val_wdl',0):.3f} mse={upd.get('val_mse',0):.3f} aux={upd.get('aux_loss',0):.3f} "
                    f"kl={upd.get('approx_kl',0):.4f} hold={hold_pct:.1f}% (P0={ph_open:.0f}%/{ph_mid:.0f}%) "
                    f"k2={k2_pct:.1f}% s/r={s_pt:.2f}/{r_pt:.2f} exOvr={roll_exit_overrides}/{roll_exit_checks}({ex_ovr_pct:.0f}%) "
                    f"{pool.summary_str()}{anc_str} ({dt_it:.1f}s)",
                    flush=True,
                )

                if tb_writer is not None:
                    step_g = total_games
                    tb_writer.add_scalar("train/loss", upd.get("loss", 0.0), step_g)
                    tb_writer.add_scalar("train/ppo_loss", upd.get("ppo_loss", 0.0), step_g)
                    tb_writer.add_scalar("train/exit_loss", upd.get("exit_loss", 0.0), step_g)
                    tb_writer.add_scalar("train/val_wdl", upd.get("val_wdl", 0.0), step_g)
                    tb_writer.add_scalar("train/val_mse", upd.get("val_mse", 0.0), step_g)
                    tb_writer.add_scalar("train/aux_loss", upd.get("aux_loss", 0.0), step_g)
                    tb_writer.add_scalar("train/approx_kl", upd.get("approx_kl", 0.0), step_g)
                    tb_writer.add_scalar("train/nonfinite_frac", upd.get("nonfinite_frac", 0.0), step_g)
                    tb_writer.add_scalar("train/lr", cur_lr, step_g)
                    tb_writer.add_scalar("policy/hold_pct", hold_pct, step_g)
                    tb_writer.add_scalar("policy/p_hold_open", ph_open, step_g)
                    tb_writer.add_scalar("policy/p_hold_mid", ph_mid, step_g)
                    tb_writer.add_scalar("policy/k2_pct", k2_pct, step_g)
                    tb_writer.add_scalar("policy/sends_per_tick", s_pt, step_g)
                    tb_writer.add_scalar("policy/redirs_per_tick", r_pt, step_g)
                    tb_writer.add_scalar("policy/ent_gate", upd.get("ent_gate", 0.0), step_g)
                    tb_writer.add_scalar("policy/ent_sec_planet", upd.get("ent_sec_p", 0.0), step_g)
                    tb_writer.add_scalar("policy/ent_sec_fleet", upd.get("ent_sec_f", 0.0), step_g)
                    tb_writer.add_scalar("exit/override_pct", ex_ovr_pct, step_g)
                    tb_writer.add_scalar("exit/overrides", roll_exit_overrides, step_g)
                    if anc_games > 0:
                        tb_writer.add_scalar("anchors/wr", (anc_w + 0.5 * anc_d) / anc_games, step_g)

                last_iter_summary = {
                    "iter": it + 1,
                    "lr": float(cur_lr),
                    "total_games": total_games,
                    "total_transitions": total_transitions,
                    "hold_pct": round(hold_pct, 2),
                    "p_hold_open": round(ph_open, 2),
                    "p_hold_mid": round(ph_mid, 2),
                    "k2_pct": round(k2_pct, 2),
                    "sends_per_tick": round(s_pt, 3),
                    "redirs_per_tick": round(r_pt, 3),
                    "exit_overrides": int(roll_exit_overrides),
                    "exit_checks": int(roll_exit_checks),
                    "exit_c_counts": [int(x) for x in roll_exit_c_counts],
                    "loss": round(float(upd.get("loss", 0.0)), 4),
                    "val_wdl": round(float(upd.get("val_wdl", 0.0)), 4),
                    "val_mse": round(float(upd.get("val_mse", 0.0)), 4),
                    "approx_kl": round(float(upd.get("approx_kl", 0.0)), 5),
                    "pool": pool.summary_str(),
                }
    finally:
        if anchor_exec is not None:
            anchor_exec.shutdown(wait=True)
        if tb_writer is not None:
            tb_writer.flush()
            tb_writer.close()

    # Save inference checkpoint + atomic trainer_state.pt
    meta = {
        "stage": "gen8_selfplay_exit_ppo",
        "iter": end_iter,
        "total_games": total_games,
        "total_transitions": total_transitions,
        "last_iter": last_iter_summary,
    }
    save_gen8_checkpoint(save_p, model, meta=meta, fp16=False, include_aux=False)

    st_tmp = st_p.with_name(f".{st_p.name}.{os.getpid()}.tmp")
    st_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "galcon_gen8_trainer_v1",
            "model_config": dict(model.config),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "league_pool": pool.state_dict(),
            "iter": end_iter,
            "total_games": total_games,
            "total_transitions": total_transitions,
            "meta": meta,
        },
        str(st_tmp),
    )
    st_tmp.replace(st_p)
    print(
        f"[gen8] Saved ckpt={save_p.name} & trainer_state={st_p.name} @ iter={end_iter} "
        f"games={total_games:,} ({time.time() - t_start:.1f}s)",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# Stage 2: Dedicated t < 10s Opening Specialist Trainer (Freezes Main Net!)
# ---------------------------------------------------------------------------


def train_opening_gen8(
    *,
    main_ckpt: str | Path,
    save_path: str | Path,
    init_ckpt: Optional[str | Path] = None,
    state_path: Optional[str | Path] = None,
    pool_dir: Optional[str | Path] = None,
    tb_logdir: Optional[str | Path] = None,
    opening_swap_t: float = GEN8_OPENING_SWAP_T,
    val_boot_blend: float = 0.30,
    iters: int = 40,
    n_envs: int = 160,
    exit_envs: int = 0,
    exit_horizon_open: int = 10,
    exit_val_weight_open: float = 0.90,
    exit_margin: float = 0.02,
    exit_pol_coef: float = 0.20,
    max_ticks: int = 240,
    s16_frac: float = 0.25,
    s20_frac: float = 0.0,
    live_frac: float = 0.55,
    anchor_episodes: int = 16,
    anchor_every: int = 2,
    anchor_workers: int = 6,
    include_own_anchors: bool = True,
    include_arena_anchors: bool = False,
    ppo_epochs: int = 3,
    batch_size: int = 1024,
    lr: float = 6.0e-5,
    lr_end: float = 1.0e-5,
    total_iters_sched: int = 400,
    lr_iter_offset: int = 0,
    clip_eps: float = 0.20,
    target_kl: float = 0.035,
    gamma: float = 0.995,
    lam: float = 0.95,
    pbrs_coef: float = 0.05,
    speed_bonus: float = 0.08,
    val_mse_coef: float = 0.45,
    val_wdl_coef: float = 0.35,
    aux_own_coef: float = 0.15,
    aux_prod_coef: float = 0.10,
    aux_margin_coef: float = 0.15,
    aux_warmup_iters: int = 3,
    gate_ent_coef: float = 0.004,
    tgt_ent_coef: float = 0.0004,
    prim_ent_coef: float = 0.0005,
    pct_ent_coef: float = 0.0005,
    sec_planet_ent_coef: float = 0.005,
    sec_fleet_ent_coef: float = 0.0002,
    sec_fleet_prior_p: float = 0.06,
    logit_reg_coef: float = 1.0e-4,
    temperature: float = 1.0,
    snap_every: int = 20,
    max_pool: int = 24,
    cpp_threads: int = 8,
    arena_root: Path = DEFAULT_ARENA_ROOT,
    seed: int = 82001,
    device_str: str = "auto",
    ppo_ratio_mode: str = "per_head",
    exit_soft_tau: float = 0.0,
    exit_opp_replies: int = 1,
    torch_compile: bool = False,
) -> Dict[str, Any]:
    """Train a dedicated ``t < opening_swap_t`` Opening Specialist against frozen ``main_model``.

    Every full game is played out to completion with frozen ``main_model`` after ``t = opening_swap_t``,
    while 100% of PPO/WDL/KataGo-foresight gradient updates focus strictly on ticks ``0..swap_tick-1``
    of ``opening_model``, saving a bundled ``galcon_gen8_v2`` dual-net checkpoint.
    """
    t_start = time.time()
    device = _resolve_device(device_str)
    main_p = Path(main_ckpt)
    if not main_p.is_file():
        raise FileNotFoundError(f"Main Gen 8 checkpoint not found: {main_p}")

    save_p = Path(save_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)
    st_p = Path(state_path) if state_path is not None else save_p.with_name(f"{save_p.stem}_opening_state.pt")
    p_dir = Path(pool_dir) if pool_dir is not None else save_p.parent / "gen8_opening_pool"

    main_model, bundled_open, bundled_swap, main_meta = load_gen8_full_bundle(main_p, device=device)
    main_model.eval()
    for p in main_model.parameters():
        p.requires_grad_(False)

    pool = Gen8LeaguePool(p_dir, max_snaps=max_pool)
    start_iter = 0
    total_games = 0
    total_transitions = 0
    loaded_aux = False

    if st_p.is_file():
        st_blob = torch.load(str(st_p), map_location="cpu", weights_only=False)
        ocfg = {k: v for k, v in dict(st_blob["model_config"]).items() if k != "model_class"}
        opening_model = GalconGen8Transformer(**ocfg).to(device)
        loaded_aux = load_gen8_state_dict(opening_model, st_blob["model_state_dict"])
        optimizer = _build_gen8_optimizer(opening_model, lr=float(lr))
        if "optimizer_state_dict" in st_blob:
            try:
                optimizer.load_state_dict(st_blob["optimizer_state_dict"])
            except Exception:
                pass
        if "league_pool" in st_blob:
            pool.load_state_dict(st_blob["league_pool"])
        start_iter = int(st_blob.get("iter", 0))
        total_games = int(st_blob.get("total_games", 0))
        total_transitions = int(st_blob.get("total_transitions", 0))
        print(
            f"[gen8 opening] Resumed {st_p.name} @ iter={start_iter} games={total_games:,} {pool.summary_str()}",
            flush=True,
        )
    elif init_ckpt is not None and Path(init_ckpt).is_file():
        im, io, _, _ = load_gen8_full_bundle(init_ckpt, device=device)
        opening_model = (io if io is not None else im).to(device)
        for p in opening_model.parameters():
            p.requires_grad_(True)
        optimizer = _build_gen8_optimizer(opening_model, lr=float(lr))
        print(f"[gen8 opening] Warm-started opening net from {Path(init_ckpt).name} on {device}", flush=True)
    elif bundled_open is not None:
        opening_model = bundled_open.to(device)
        for p in opening_model.parameters():
            p.requires_grad_(True)
        optimizer = _build_gen8_optimizer(opening_model, lr=float(lr))
        print(f"[gen8 opening] Warm-started opening net from bundled opening in {main_p.name}", flush=True)
    else:
        opening_model = copy.deepcopy(main_model).to(device)
        for p in opening_model.parameters():
            p.requires_grad_(True)
        optimizer = _build_gen8_optimizer(opening_model, lr=float(lr))
        print(f"[gen8 opening] Cloned main_model ({main_p.name}) as Stage 2 opening specialist on {device}", flush=True)

    maybe_compile_gen8(opening_model, device, bool(torch_compile))

    if not pool.entries:
        pool.add_snapshot(opening_model, step=start_iter, tag="seed_main", pinned=True)

    anchors = _resolve_gen8_anchors(
        arena_root=arena_root,
        include_own_models=include_own_anchors,
        include_arena_anchors=include_arena_anchors,
    )
    tb_writer = None
    if tb_logdir is not None:
        try:
            from torch.utils.tensorboard import SummaryWriter

            Path(tb_logdir).mkdir(parents=True, exist_ok=True)
            tb_writer = SummaryWriter(log_dir=str(tb_logdir))
        except Exception:
            tb_writer = None

    rng = random.Random(int(seed) + start_iter * 997)
    max_p = GEN8_MAX_PLANETS
    km = GEN8_MAX_SUBORDERS
    n_h = len(GEN8_AUX_HORIZONS)
    n_mh = len(GEN8_MARGIN_HORIZONS)
    n_env_eff = max(2, int(n_envs))
    swap_tick = max(1, int(round(float(opening_swap_t) * 4.0)))
    max_aux_h = max(max(GEN8_AUX_HORIZONS), max(GEN8_MARGIN_HORIZONS))
    end_iter = start_iter + max(1, int(iters))
    main_cpu_sd = {k: v.detach().cpu() for k, v in main_model.state_dict().items()}

    anchor_exec: Optional[ProcessPoolExecutor] = None
    if anchors and anchor_episodes > 0 and anchor_workers > 0:
        anchor_exec = ProcessPoolExecutor(
            max_workers=max(1, int(anchor_workers)),
            mp_context=_mp_context_for_workers(),
        )

    last_iter_summary: Dict[str, Any] = {}
    try:
        with Gen8VecEnv(n_env_eff, max_p=max_p, max_f=GEN8_MAX_FLEETS, n_threads=cpp_threads) as env:
            for it in range(start_iter, end_iter):
                it_t0 = time.time()
                eff_it = max(0, int(it) - int(lr_iter_offset))
                prog = min(1.0, float(eff_it) / max(1.0, float(total_iters_sched)))
                cur_lr = float(lr_end) + 0.5 * (float(lr) - float(lr_end)) * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

                n_live = max(1, int(round(n_env_eff * float(live_frac))))
                if not pool.entries:
                    n_live = n_env_eff
                n_pfsp = n_env_eff - n_live
                env_opp_snap: List[Optional[Dict[str, Any]]] = [None] * n_env_eff
                env_learner_seat = np.ones(n_env_eff, dtype=np.int32)
                if n_pfsp > 0:
                    snaps = pool.sample_opponents(min(4, len(pool.entries)), rng)
                    for e in range(n_live, n_env_eff):
                        env_opp_snap[e] = snaps[(e - n_live) % len(snaps)]
                        env_learner_seat[e] = 1 if (e % 2 == 0) else 2

                anchor_futs = []
                if anchor_exec is not None and (it % max(1, int(anchor_every)) == 0):
                    anc_eps: List[Dict[str, Any]] = []
                    for a_i in range(int(anchor_episodes)):
                        sp = _sample_gen8_env_spec(rng, s16_frac=s16_frac, s20_frac=s20_frac, max_ticks=int(max_ticks))
                        anc_eps.append(
                            {
                                "opp_spec": anchors[rng.randrange(len(anchors))],
                                "seat": 1 if (a_i % 2 == 0) else 2,
                                "seed": sp.seed,
                                "num_planets": sp.num_planets,
                                "width": sp.width,
                                "height": sp.height,
                                "max_ticks": sp.max_ticks,
                                "neutral_ships_max": sp.neutral_ships_max,
                                "allow_redirect": sp.allow_redirect,
                            }
                        )
                    open_cpu_sd = {k: v.detach().cpu() for k, v in opening_model.state_dict().items()}
                    for ch in _pack_anchor_chunks(anc_eps, int(anchor_workers)):
                        anchor_futs.append(
                            anchor_exec.submit(
                                _anchor_worker_gen8,
                                {
                                    "model_config": dict(opening_model.config),
                                    "state_dict": open_cpu_sd,
                                    "main_model_config": dict(main_model.config),
                                    "main_state_dict": main_cpu_sd,
                                    "opening_only": True,
                                    "opening_swap_t": float(opening_swap_t),
                                    "val_boot_blend": float(val_boot_blend),
                                    "episodes": ch,
                                    "temperature": float(temperature),
                                    "gamma": float(gamma),
                                    "lam": float(lam),
                                    "pbrs_coef": float(pbrs_coef),
                                    "speed_bonus": float(speed_bonus),
                                    "arena_root": str(arena_root),
                                },
                            )
                        )

                specs = [
                    make_env_spec(
                        rng.randint(1, 2_000_000_000),
                        is_s16=(rng.random() < float(s16_frac)),
                        allow_redirect=True,
                        max_ticks=int(max_ticks),
                    )
                    for _ in range(n_env_eff)
                ]
                env.reset_all(specs)
                phi_prev_p1 = np.array([
                    _pbrs_opening_weight(0) * float(env.phi_p1[e]) if pbrs_coef != 0.0 else 0.0
                    for e in range(n_env_eff)
                ], dtype=np.float64)

                is_learner = np.zeros((n_env_eff, 2), dtype=np.bool_)
                is_learner[:n_live, :] = True
                for e in range(n_live, n_env_eff):
                    is_learner[e, int(env_learner_seat[e]) - 1] = True

                ep_steps: List[List[Dict[str, Any]]] = [[] for _ in range(2 * n_env_eff)]
                ep_own: List[List[np.ndarray]] = [[] for _ in range(2 * n_env_eff)]
                ep_ps: List[List[float]] = [[] for _ in range(2 * n_env_eff)]
                ep_mar: List[List[np.ndarray]] = [[] for _ in range(2 * n_env_eff)]
                v_swap = np.zeros((n_env_eff, 2), dtype=np.float32)
                has_v_swap = np.zeros((n_env_eff, 2), dtype=np.bool_)

                roll_holds = 0
                roll_k2 = 0
                roll_ticks = 0
                roll_sends = 0
                roll_redirs = 0
                roll_exit_checks = 0
                roll_exit_overrides = 0
                roll_gate0_sum = 0.0
                exit_n = max(0, min(int(exit_envs), n_live))

                opening_model.eval()
                active = np.arange(n_env_eff, dtype=np.int64)

                while active.size > 0:
                    obs = env.extract_both_seats(trim_fleets=True, active_indices=active)
                    K = int(active.size)
                    cur_t = int(obs["cur_t"])
                    # All envs reset together -> lockstep identical tick across all surviving envs!
                    cur_tick = int(env.tick[active[0]])

                    all_tgt = np.full((2 * K, km), -1, dtype=np.int32)
                    all_pct = np.full((2 * K, km), 9, dtype=np.int32)
                    all_prim = np.full((2 * K, km), -1, dtype=np.int32)
                    all_sel = np.zeros((2 * K, km, cur_t), dtype=np.uint8)
                    row_has_policy = np.zeros(0, dtype=np.uint8)
                    row_has_exit = np.zeros(0, dtype=np.uint8)
                    row_exit_w = np.zeros(0, dtype=np.float32)
                    row_has_ev = np.zeros(0, dtype=np.uint8)
                    row_ev = np.zeros(0, dtype=np.float32)

                    if cur_tick < swap_tick:
                        learner_rows_l: List[int] = []
                        opp_groups: Dict[int, Tuple[Dict[str, Any], List[int]]] = {}
                        for pos, e_raw in enumerate(active):
                            e = int(e_raw)
                            for s_i in (0, 1):
                                r = pos + s_i * K
                                if is_learner[e, s_i]:
                                    learner_rows_l.append(r)
                                else:
                                    snap = env_opp_snap[e]
                                    assert snap is not None
                                    sid = int(snap["id"])
                                    if sid not in opp_groups:
                                        opp_groups[sid] = (snap, [])
                                    opp_groups[sid][1].append(r)

                        learner_rows = np.asarray(learner_rows_l, dtype=np.int64)
                        exit_sel_mask = np.zeros(len(learner_rows), dtype=np.bool_)
                        if exit_n > 0 and len(learner_rows) > 0 and (cur_tick in GEN8_EXIT_OPENING_TICKS):
                            for li, r in enumerate(learner_rows):
                                pos = int(r % K)
                                if int(active[pos]) < exit_n:
                                    exit_sel_mask[li] = True

                        need_cache = bool(exit_sel_mask.any())
                        pol_out = _batched_gen8_act(
                            opening_model, obs, learner_rows, device, max_p,
                            temperature=float(temperature), greedy=False, need_value=True,
                            return_cache=need_cache,
                        )
                        if learner_rows.size > 0:
                            all_tgt[learner_rows] = pol_out["k_tgt"]
                            all_pct[learner_rows] = pol_out["k_pct"]
                            all_prim[learner_rows] = pol_out["k_prim"]
                            all_sel[learner_rows] = pol_out["k_sel"]

                        for _sid, (snap, o_rows_l) in opp_groups.items():
                            o_rows = np.asarray(o_rows_l, dtype=np.int64)
                            opp_m = pool.get_model(snap, device)
                            opp_out = _batched_gen8_act(
                                opp_m, obs, o_rows, device, max_p,
                                temperature=0.85, greedy=False, need_value=False,
                            )
                            all_tgt[o_rows] = opp_out["k_tgt"]
                            all_pct[o_rows] = opp_out["k_pct"]
                            all_prim[o_rows] = opp_out["k_prim"]
                            all_sel[o_rows] = opp_out["k_sel"]

                        row_has_policy = pol_out["has_policy"].copy()
                        row_has_exit = np.zeros(len(learner_rows), dtype=np.uint8)
                        row_exit_w = np.zeros(len(learner_rows), dtype=np.float32)
                        row_has_ev = np.zeros(len(learner_rows), dtype=np.uint8)
                        row_ev = np.zeros(len(learner_rows), dtype=np.float32)

                        if need_cache:
                            ex_pos = np.flatnonzero(exit_sel_mask)
                            ex_rows = learner_rows[ex_pos]
                            ex_eids = active[ex_rows % K]
                            ex_pls = np.where(ex_rows < K, 1, 2).astype(np.int32)
                            ex_res = _run_online_exit_step(
                                env, opening_model, obs, active,
                                ex_rows, ex_eids, ex_pls, ex_pos, pol_out,
                                all_tgt, all_pct, all_prim, all_sel,
                                max_p=max_p,
                                device=device,
                                exit_horizon_open=int(exit_horizon_open),
                                exit_horizon_mid=int(exit_horizon_open),
                                exit_val_weight_open=float(exit_val_weight_open),
                                exit_val_weight_mid=float(exit_val_weight_open),
                                exit_margin=float(exit_margin),
                                val_model=main_model,
                                exit_soft_tau=float(exit_soft_tau),
                                exit_opp_replies=int(exit_opp_replies),
                                rng=rng,
                            )
                            roll_exit_checks += len(ex_pos)
                            roll_exit_overrides += int(ex_res["overridden"].sum())
                            for j, li in enumerate(ex_pos):
                                row_has_ev[li] = 1 if ex_res["has_exit_val"][j] else 0
                                row_ev[li] = float(ex_res["exit_val"][j])
                                if ex_res["overridden"][j]:
                                    row_has_policy[li] = 0
                                    row_has_exit[li] = 1 if ex_res["has_exit"][j] else 0
                                    row_exit_w[li] = float(ex_res["exit_weight"][j])
                    else:
                        # Frozen main_model plays out t >= opening_swap_t for ALL seats in one fast GPU batch!
                        rows_all = np.arange(2 * K, dtype=np.int64)
                        need_v_sw = (cur_tick == swap_tick)
                        main_out = _batched_gen8_act(
                            main_model, obs, rows_all, device, max_p,
                            temperature=0.85, greedy=False, need_value=need_v_sw,
                        )
                        all_tgt[:] = main_out["k_tgt"]
                        all_pct[:] = main_out["k_pct"]
                        all_prim[:] = main_out["k_prim"]
                        all_sel[:] = main_out["k_sel"]
                        if need_v_sw:
                            for pos, e_raw in enumerate(active):
                                e = int(e_raw)
                                v_swap[e, 0] = float(main_out["val"][pos])
                                v_swap[e, 1] = float(main_out["val"][pos + K])
                                has_v_swap[e, :] = True
                        learner_rows = np.zeros(0, dtype=np.int64)
                        pol_out = {}

                    step_res = env.step_both_seats_multi(
                        all_tgt[:K], all_pct[:K], all_sel[:K], obs["f_ids"][:K], obs["f_cnts"][:K],
                        all_tgt[K:], all_pct[K:], all_sel[K:], obs["f_ids"][K:], obs["f_cnts"][K:],
                        active_indices=active,
                    )

                    # Record lightweight foresight arrays across t=0..swap_tick+max_aux_h
                    if cur_tick < swap_tick + max_aux_h:
                        for pos, e_raw in enumerate(active):
                            e = int(e_raw)
                            for s_i in (0, 1):
                                if not is_learner[e, s_i]:
                                    continue
                                r = pos + s_i * K
                                acc_idx = e + s_i * n_env_eff
                                pc = int(obs["p_cnts"][r])
                                t_row = obs["tok"][r]
                                own_c = np.where(t_row[:pc, 2] > 0.5, 0, np.where(t_row[:pc, 3] > 0.5, 1, 2)).astype(np.int8)
                                ep_own[acc_idx].append(own_c)
                                ep_ps[acc_idx].append(float(obs["glob"][r, 10]))
                                ep_mar[acc_idx].append(_margin_from_glob(obs["glob"][r]))

                    if cur_tick < swap_tick:
                        step_r_p1 = np.zeros(K, dtype=np.float64)
                        if pbrs_coef != 0.0:
                            for pos, e_raw in enumerate(active):
                                e = int(e_raw)
                                w_next = 0.0 if step_res["done"][pos] else _pbrs_opening_weight(int(step_res["tick"][pos]))
                                phi_next = w_next * float(step_res["phi_p1"][pos]) if w_next > 0.0 else 0.0
                                step_r_p1[pos] = float(pbrs_coef) * (float(gamma) * phi_next - phi_prev_p1[e])
                                phi_prev_p1[e] = phi_next

                        for li, r in enumerate(learner_rows):
                            pos = int(r % K)
                            s_i = 0 if r < K else 1
                            e = int(active[pos])
                            acc_idx = e + s_i * n_env_eff
                            pc = int(obs["p_cnts"][r])
                            fc = int(obs["f_cnts"][r])

                            roll_gate0_sum += float(pol_out["gate0_prob"][li])
                            roll_ticks += 1
                            if int(all_tgt[r, 0]) < 0:
                                roll_holds += 1
                            if km >= 2 and int(all_tgt[r, 1]) >= 0:
                                roll_k2 += 1
                            if s_i == 0:
                                roll_sends += int(step_res["sends_p1"][pos])
                                roll_redirs += int(step_res["redirs_p1"][pos])
                            else:
                                roll_sends += int(step_res["sends_p2"][pos])
                                roll_redirs += int(step_res["redirs_p2"][pos])

                            t_row = obs["tok"][r]
                            p_sl = slice(0, pc)
                            f_sl = slice(max_p, max_p + fc)
                            tok_c = np.concatenate([t_row[p_sl], t_row[f_sl]], axis=0).astype(np.float16) if fc > 0 else t_row[p_sl].astype(np.float16)
                            coo_c = np.concatenate([obs["coords"][r, p_sl], obs["coords"][r, f_sl]], axis=0).astype(np.float16) if fc > 0 else obs["coords"][r, p_sl].astype(np.float16)
                            ft_c = np.concatenate([obs["ftgt"][r, p_sl], obs["ftgt"][r, f_sl]], axis=0).astype(np.int16) if fc > 0 else obs["ftgt"][r, p_sl].astype(np.int16)
                            sm_c = np.concatenate([obs["sel_mask"][r, p_sl], obs["sel_mask"][r, f_sl]], axis=0).astype(np.uint8) if fc > 0 else obs["sel_mask"][r, p_sl].astype(np.uint8)
                            rsh_c = np.concatenate([obs["raw_ships"][r, p_sl], obs["raw_ships"][r, f_sl]], axis=0).astype(np.float16) if fc > 0 else obs["raw_ships"][r, p_sl].astype(np.float16)
                            rx_c = np.concatenate([obs["raw_x"][r, p_sl], obs["raw_x"][r, f_sl]], axis=0).astype(np.float16) if fc > 0 else obs["raw_x"][r, p_sl].astype(np.float16)
                            ry_c = np.concatenate([obs["raw_y"][r, p_sl], obs["raw_y"][r, f_sl]], axis=0).astype(np.float16) if fc > 0 else obs["raw_y"][r, p_sl].astype(np.float16)
                            ks_c = np.concatenate([all_sel[r, :, p_sl], all_sel[r, :, f_sl]], axis=1).astype(np.uint8) if fc > 0 else all_sel[r, :, p_sl].astype(np.uint8)
                            lps_c = np.concatenate([pol_out["lp_sec"][li, :, p_sl], pol_out["lp_sec"][li, :, f_sl]], axis=1).astype(np.float32) if fc > 0 else pol_out["lp_sec"][li, :, p_sl].astype(np.float32)
                            kpr_c = all_prim[r].astype(np.int16, copy=True)
                            if max_p > pc:
                                fm = kpr_c >= max_p
                                kpr_c[fm] -= (max_p - pc)

                            sr_val = float(step_r_p1[pos]) if s_i == 0 else float(-step_r_p1[pos])
                            sg = "live" if e < n_live else f"pfsp:{int(env_opp_snap[e]['id'])}"
                            ep_steps[acc_idx].append(
                                {
                                    "p_cnt": pc,
                                    "f_cnt": fc,
                                    "tok": tok_c,
                                    "coords": coo_c,
                                    "ftgt": ft_c,
                                    "legal_tgt": obs["legal_tgt"][r, :pc].astype(np.uint8),
                                    "sel_mask": sm_c,
                                    "glob": obs["glob"][r].astype(np.float32),
                                    "raw_ships": rsh_c,
                                    "raw_x": rx_c,
                                    "raw_y": ry_c,
                                    "raw_p_rad": obs["raw_p_rad"][r, :pc].astype(np.float16),
                                    "raw_p_ships": obs["raw_p_ships"][r, :pc].astype(np.float16),
                                    "raw_p_own_sign": np.round(obs["raw_p_own_sign"][r, :pc]).astype(np.int8),
                                    "map_diag": float(obs["map_diag"][r]),
                                    "fleet_speed": float(obs["fleet_speed"][r]),
                                    "k_tgt": all_tgt[r].astype(np.int16),
                                    "k_pct": all_pct[r].astype(np.int8),
                                    "k_prim": kpr_c,
                                    "k_sel": ks_c,
                                    "old_lp_gate": pol_out["lp_gate"][li].astype(np.float32),
                                    "old_lp_tgt": pol_out["lp_tgt"][li].astype(np.float32),
                                    "old_lp_prim": pol_out["lp_prim"][li].astype(np.float32),
                                    "old_lp_pct": pol_out["lp_pct"][li].astype(np.float32),
                                    "old_lp_sec": lps_c,
                                    "val": float(pol_out["val"][li]),
                                    "reward": sr_val,
                                    "has_policy": int(row_has_policy[li]),
                                    "has_exit": int(row_has_exit[li]),
                                    "exit_weight": float(row_exit_w[li]),
                                    "has_exit_val": int(row_has_ev[li]),
                                    "exit_val": float(row_ev[li]),
                                    "stream_group": sg,
                                }
                            )

                    active = active[step_res["done"] == 0]

                # Finalize opening-only GAE with exact full-game outcome + t=10s V_main boundary bootstrap
                pfsp_wdl: Dict[int, List[int]] = {}
                all_vec_steps: List[Dict[str, Any]] = []
                for e in range(n_env_eff):
                    w = int(env.winner[e])
                    t_end = int(env.tick[e])
                    sp_fac = float(speed_bonus) * max(0.0, 1.0 - float(t_end) / max(1.0, float(specs[e].max_ticks)))
                    for s_i, pl in ((0, 1), (1, 2)):
                        if not is_learner[e, s_i]:
                            continue
                        acc_idx = e + s_i * n_env_eff
                        recs = ep_steps[acc_idx]
                        ep_len = len(recs)
                        aux_len = len(ep_own[acc_idx])
                        if ep_len == 0:
                            continue
                        if w == pl:
                            term_r, wdl_t, z_term = 1.0 + sp_fac, 2, 1.0
                            pf_idx = 0
                        elif w == 0:
                            term_r, wdl_t, z_term = 0.0, 1, 0.0
                            pf_idx = 1
                        else:
                            term_r, wdl_t, z_term = -1.0 - sp_fac, 0, -1.0
                            pf_idx = 2
                        if e >= n_live and env_opp_snap[e] is not None:
                            sid = int(env_opp_snap[e]["id"])
                            pfsp_wdl.setdefault(sid, [0, 0, 0])[pf_idx] += 1

                        if t_end > ep_len:
                            rem_t = max(0, t_end - ep_len)
                            r_tail = float(term_r) * (float(gamma) ** rem_t)
                            v_sw = float(v_swap[e, s_i]) if has_v_swap[e, s_i] else r_tail
                            next_v = (1.0 - float(val_boot_blend)) * r_tail + float(val_boot_blend) * v_sw
                            next_vu = r_tail
                            gae = 0.0
                            gae_u = 0.0
                            add_term_last = False
                        else:
                            recs[-1]["reward"] += term_r
                            gae, next_v = 0.0, 0.0
                            gae_u, next_vu = 0.0, 0.0
                            add_term_last = True

                        for idx_s in range(ep_len - 1, -1, -1):
                            st = recs[idx_s]
                            delta = st["reward"] + float(gamma) * next_v - st["val"]
                            gae = delta + float(gamma) * float(lam) * gae
                            st["adv"] = float(gae)
                            if pbrs_coef != 0.0 or (not add_term_last):
                                r_u = term_r if (add_term_last and idx_s == ep_len - 1) else 0.0
                                delta_u = r_u + float(gamma) * next_vu - st["val"]
                                gae_u = delta_u + float(gamma) * float(lam) * gae_u
                                st["ret"] = float(gae_u + st["val"])
                                next_vu = st["val"]
                            else:
                                st["ret"] = float(gae + st["val"])
                            st["wdl"] = wdl_t
                            st["has_wdl"] = 1
                            next_v = st["val"]

                            pc_s = int(st["p_cnt"])
                            a_own = np.full((pc_s, n_h), -1, dtype=np.int8)
                            a_prod = np.zeros(n_h, dtype=np.float32)
                            a_val = np.zeros(n_h, dtype=np.bool_)
                            for hi, dh in enumerate(GEN8_AUX_HORIZONS):
                                fi = idx_s + dh
                                if fi < aux_len and len(ep_own[acc_idx][fi]) == pc_s:
                                    a_own[:, hi] = ep_own[acc_idx][fi]
                                    a_prod[hi] = ep_ps[acc_idx][fi]
                                    a_val[hi] = True
                            a_mar = np.zeros((n_mh, 2), dtype=np.float32)
                            a_mv = np.ones(n_mh, dtype=np.bool_)
                            for mi, dh in enumerate(GEN8_MARGIN_HORIZONS):
                                fi = idx_s + dh
                                a_mar[mi] = ep_mar[acc_idx][fi] if fi < aux_len else np.array([z_term, z_term], dtype=np.float32)
                            st["aux_own"] = a_own
                            st["aux_prod"] = a_prod
                            st["aux_valid"] = a_val
                            st["aux_margin"] = a_mar
                            st["aux_margin_valid"] = a_mv
                        all_vec_steps.extend(recs)

                for sid, (w_c, d_c, l_c) in pfsp_wdl.items():
                    pool.update_wr(sid, w_c, d_c, l_c)

                anc_steps: List[Dict[str, Any]] = []
                anc_games = 0
                anc_w = anc_d = anc_l = 0
                for fut in as_completed(anchor_futs):
                    tr_c, st_c = fut.result()
                    anc_steps.extend(tr_c)
                    anc_games += int(st_c["games"])
                    anc_w += int(st_c["wins"])
                    anc_d += int(st_c["draws"])
                    anc_l += int(st_c["losses"])

                bufs: List[Gen8TensorBuffer] = []
                vec_buf = _pack_episode_steps_to_buffer(all_vec_steps, max_p=max_p, k_max=km)
                if vec_buf is not None:
                    bufs.append(vec_buf)
                anc_buf = _pack_episode_steps_to_buffer(anc_steps, max_p=max_p, k_max=km)
                if anc_buf is not None:
                    bufs.append(anc_buf)
                if not bufs:
                    continue
                full_buf = Gen8TensorBuffer.concat(bufs)

                detach_aux = (not loaded_aux) and ((it - start_iter) < int(aux_warmup_iters))
                upd = gen8_ppo_exit_update(
                    opening_model, optimizer, full_buf, device,
                    epochs=int(ppo_epochs),
                    batch_size=int(batch_size),
                    clip_eps=float(clip_eps),
                    target_kl=float(target_kl),
                    exit_pol_coef=float(exit_pol_coef) if exit_n > 0 else 0.0,
                    val_mse_coef=float(val_mse_coef),
                    val_wdl_coef=float(val_wdl_coef),
                    exit_val_blend=0.0,
                    aux_own_coef=float(aux_own_coef),
                    aux_prod_coef=float(aux_prod_coef),
                    aux_margin_coef=float(aux_margin_coef),
                    aux_detach_trunk=detach_aux,
                    gate_ent_coef=float(gate_ent_coef),
                    tgt_ent_coef=float(tgt_ent_coef),
                    prim_ent_coef=float(prim_ent_coef),
                    pct_ent_coef=float(pct_ent_coef),
                    sec_planet_ent_coef=float(sec_planet_ent_coef),
                    sec_fleet_ent_coef=float(sec_fleet_ent_coef),
                    sec_fleet_prior_p=float(sec_fleet_prior_p),
                    logit_reg_coef=float(logit_reg_coef),
                    temperature=float(temperature),
                    rng=rng,
                    ppo_ratio_mode=str(ppo_ratio_mode),
                )

                total_games += n_env_eff + anc_games
                total_transitions += len(full_buf)
                if snap_every > 0 and ((it + 1) % int(snap_every) == 0):
                    pool.add_snapshot(opening_model, step=it + 1, tag=f"op_i{it+1}")

                hold_pct = 100.0 * roll_holds / max(1, roll_ticks)
                k2_pct = 100.0 * roll_k2 / max(1, roll_ticks)
                s_pt = roll_sends / max(1, roll_ticks)
                r_pt = roll_redirs / max(1, roll_ticks)
                ph_open = 100.0 * (1.0 - roll_gate0_sum / max(1, roll_ticks))
                dt_it = time.time() - it_t0
                ex_str = (
                    f" exOvr={roll_exit_overrides}/{roll_exit_checks}({100.0*roll_exit_overrides/max(1,roll_exit_checks):.0f}%)"
                    if roll_exit_checks > 0
                    else ""
                )
                anc_str = f" anc={anc_w}-{anc_d}-{anc_l}" if anc_games > 0 else ""
                print(
                    f"[gen8 open it={it+1:04d}] g={total_games:,} tr={len(full_buf):,} lr={cur_lr:.2e} "
                    f"loss={upd.get('loss',0):.3f} ppo={upd.get('ppo_loss',0):.3f} exit={upd.get('exit_pol',0):.3f} "
                    f"wdl={upd.get('val_wdl',0):.3f} mse={upd.get('val_mse',0):.3f} kl={upd.get('approx_kl',0):.4f} "
                    f"hold={hold_pct:.1f}% (P0={ph_open:.0f}%) k2={k2_pct:.1f}% s/r={s_pt:.2f}/{r_pt:.2f}{ex_str} "
                    f"{pool.summary_str()}{anc_str} ({dt_it:.1f}s)",
                    flush=True,
                )
                if tb_writer is not None:
                    tb_writer.add_scalar("opening/loss", upd.get("loss", 0.0), total_games)
                    tb_writer.add_scalar("opening/ppo_loss", upd.get("ppo_loss", 0.0), total_games)
                    tb_writer.add_scalar("opening/val_wdl", upd.get("val_wdl", 0.0), total_games)
                    tb_writer.add_scalar("opening/approx_kl", upd.get("approx_kl", 0.0), total_games)
                    tb_writer.add_scalar("opening/hold_pct", hold_pct, total_games)
                    tb_writer.add_scalar("opening/k2_pct", k2_pct, total_games)
                    if anc_games > 0:
                        tb_writer.add_scalar("opening/anc_wr", (anc_w + 0.5 * anc_d) / anc_games, total_games)

                last_iter_summary = {
                    "iter": it + 1,
                    "lr": float(cur_lr),
                    "total_games": total_games,
                    "total_transitions": total_transitions,
                    "hold_pct": round(hold_pct, 2),
                    "k2_pct": round(k2_pct, 2),
                    "sends_per_tick": round(s_pt, 3),
                    "redirs_per_tick": round(r_pt, 3),
                    "loss": round(float(upd.get("loss", 0.0)), 4),
                    "approx_kl": round(float(upd.get("approx_kl", 0.0)), 5),
                    "pool": pool.summary_str(),
                }
    finally:
        if anchor_exec is not None:
            anchor_exec.shutdown(wait=True)
        if tb_writer is not None:
            tb_writer.flush()
            tb_writer.close()

    meta = {
        "stage": "gen8_opening_specialist",
        "main_ckpt": str(main_p),
        "main_games": int(main_meta.get("total_games", 0)),
        "opening_swap_t": float(opening_swap_t),
        "iter": end_iter,
        "total_games": total_games,
        "total_transitions": total_transitions,
        "last_iter": last_iter_summary,
    }
    save_gen8_checkpoint(
        save_p,
        main_model,
        opening_model=opening_model,
        opening_swap_t=float(opening_swap_t),
        meta=meta,
        fp16=False,
        include_aux=False,
    )

    st_tmp = st_p.with_name(f".{st_p.name}.{os.getpid()}.tmp")
    st_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "galcon_gen8_opening_trainer_v1",
            "model_config": dict(opening_model.config),
            "model_state_dict": {k: v.detach().cpu() for k, v in opening_model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "league_pool": pool.state_dict(),
            "opening_swap_t": float(opening_swap_t),
            "iter": end_iter,
            "total_games": total_games,
            "total_transitions": total_transitions,
            "meta": meta,
        },
        str(st_tmp),
    )
    st_tmp.replace(st_p)
    print(
        f"[gen8 opening] Saved dual-net v2 ckpt={save_p.name} & state={st_p.name} @ iter={end_iter} "
        f"games={total_games:,} ({time.time() - t_start:.1f}s)",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Galcon Gen 8 Autoregressive Online ExIt + PPO Trainer")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("bootstrap", help="Stage 0 self-bootstrap from our own Gen 7 pure self-play champion")
    pb.add_argument("--teacher-ckpt", type=str, default="checkpoints/galcon_gen7_pure.pt")
    pb.add_argument("--save", type=str, required=True)
    pb.add_argument("--d-model", type=int, default=160)
    pb.add_argument("--n-heads", type=int, default=5)
    pb.add_argument("--n-layers", type=int, default=5)
    pb.add_argument("--dim-ff", type=int, default=320)
    pb.add_argument("--pair-dim", type=int, default=GEN8_PAIR_DIM)
    pb.add_argument("--per-layer-pair-bias", action="store_true")
    pb.add_argument("--midgame-k-max", type=int, default=GEN8_MIDGAME_K_MAX)
    pb.add_argument("--games", type=int, default=256)
    pb.add_argument("--envs", type=int, default=48)
    pb.add_argument("--max-ticks", type=int, default=240)
    pb.add_argument("--s16-frac", type=float, default=0.25)
    pb.add_argument("--s20-frac", type=float, default=0.0)
    pb.add_argument("--epochs", type=int, default=6)
    pb.add_argument("--batch-size", type=int, default=768)
    pb.add_argument("--lr", type=float, default=6.0e-4)
    pb.add_argument("--cpp-threads", type=int, default=8)
    pb.add_argument("--no-lookahead", action="store_true")
    pb.add_argument("--seed", type=int, default=80001)
    pb.add_argument("--device", type=str, default="auto")

    ps = sub.add_parser("train_selfplay", help="Stage 1 online Playout-Cap ExIt + multi-step AR PPO self-play")
    ps.add_argument("--save", type=str, required=True)
    ps.add_argument("--init-ckpt", type=str, default=None)
    ps.add_argument("--state-path", type=str, default=None)
    ps.add_argument("--pool-dir", type=str, default=None)
    ps.add_argument("--tb-logdir", type=str, default=None)
    ps.add_argument("--d-model", type=int, default=160)
    ps.add_argument("--n-heads", type=int, default=5)
    ps.add_argument("--n-layers", type=int, default=5)
    ps.add_argument("--dim-ff", type=int, default=320)
    ps.add_argument("--pair-dim", type=int, default=GEN8_PAIR_DIM)
    ps.add_argument("--per-layer-pair-bias", action="store_true")
    ps.add_argument("--midgame-k-max", type=int, default=GEN8_MIDGAME_K_MAX)
    ps.add_argument("--iters", type=int, default=35)
    ps.add_argument("--envs", type=int, default=128)
    ps.add_argument("--exit-envs", type=int, default=24)
    ps.add_argument("--exit-mid-prob", type=float, default=0.15)
    ps.add_argument("--exit-horizon-open", type=int, default=16)
    ps.add_argument("--exit-horizon-mid", type=int, default=8)
    ps.add_argument("--exit-val-weight-open", type=float, default=0.72)
    ps.add_argument("--exit-val-weight-mid", type=float, default=0.85)
    ps.add_argument("--exit-margin", type=float, default=0.015)
    ps.add_argument("--exit-pol-coef", type=float, default=0.35)
    ps.add_argument("--exit-val-blend", type=float, default=0.45)
    ps.add_argument("--max-ticks", type=int, default=240)
    ps.add_argument("--s16-frac", type=float, default=0.25)
    ps.add_argument("--s20-frac", type=float, default=0.0)
    ps.add_argument("--live-frac", type=float, default=0.55)
    ps.add_argument("--anchor-episodes", type=int, default=16)
    ps.add_argument("--anchor-every", type=int, default=2)
    ps.add_argument("--anchor-workers", type=int, default=6)
    ps.add_argument("--no-own-anchors", action="store_true")
    ps.add_argument("--include-arena-anchors", action="store_true")
    ps.add_argument("--ppo-epochs", type=int, default=3)
    ps.add_argument("--batch-size", type=int, default=1024)
    ps.add_argument("--lr", type=float, default=8.0e-5)
    ps.add_argument("--lr-end", type=float, default=1.5e-5)
    ps.add_argument("--total-iters-sched", type=int, default=600)
    ps.add_argument("--lr-iter-offset", type=int, default=0)
    ps.add_argument("--clip-eps", type=float, default=0.20)
    ps.add_argument("--target-kl", type=float, default=0.035)
    ps.add_argument("--gamma", type=float, default=0.995)
    ps.add_argument("--lam", type=float, default=0.95)
    ps.add_argument("--pbrs-coef", type=float, default=0.12)
    ps.add_argument("--speed-bonus", type=float, default=0.08)
    ps.add_argument("--val-mse-coef", type=float, default=0.45)
    ps.add_argument("--val-wdl-coef", type=float, default=0.35)
    ps.add_argument("--aux-own-coef", type=float, default=0.15)
    ps.add_argument("--aux-prod-coef", type=float, default=0.10)
    ps.add_argument("--aux-margin-coef", type=float, default=0.15)
    ps.add_argument("--aux-warmup-iters", type=int, default=5)
    ps.add_argument("--gate-ent-coef", type=float, default=0.004)
    ps.add_argument("--tgt-ent-coef", type=float, default=0.0003)
    ps.add_argument("--prim-ent-coef", type=float, default=0.0005)
    ps.add_argument("--pct-ent-coef", type=float, default=0.0005)
    ps.add_argument("--sec-planet-ent-coef", type=float, default=0.015)
    ps.add_argument("--sec-fleet-ent-coef", type=float, default=0.002)
    ps.add_argument("--sec-fleet-prior-p", type=float, default=0.06)
    ps.add_argument("--logit-reg-coef", type=float, default=1.0e-4)
    ps.add_argument("--temperature", type=float, default=1.0)
    ps.add_argument("--snap-every", type=int, default=25)
    ps.add_argument("--max-pool", type=int, default=24)
    ps.add_argument("--cpp-threads", type=int, default=8)
    ps.add_argument("--arena-root", type=str, default=str(DEFAULT_ARENA_ROOT))
    ps.add_argument("--seed", type=int, default=81001)
    ps.add_argument("--device", type=str, default="auto")
    ps.add_argument("--ppo-ratio-mode", choices=["per_head", "joint_scalar"], default="per_head")
    ps.add_argument("--exit-soft-tau", type=float, default=0.0, help="Softmax temperature over ExIt candidate Q (0 = argmax).")
    ps.add_argument("--exit-opp-replies", type=int, default=1, help="Opponent replies averaged per ExIt candidate.")
    ps.add_argument("--torch-compile", action="store_true", help="torch.compile the trunk on CUDA (eager fallback).")
    ps.add_argument("--exploiter-every", type=int, default=0, help="Train a main exploiter every N iters (0 = off).")
    ps.add_argument("--exploiter-iters", type=int, default=4)
    ps.add_argument("--exploiter-envs", type=int, default=64)

    po = sub.add_parser("train_opening", help="Stage 2 dedicated t < 10s opening specialist PPO against frozen main net")
    po.add_argument("--main-ckpt", type=str, required=True)
    po.add_argument("--save", type=str, required=True)
    po.add_argument("--init-ckpt", type=str, default=None)
    po.add_argument("--state-path", type=str, default=None)
    po.add_argument("--pool-dir", type=str, default=None)
    po.add_argument("--tb-logdir", type=str, default=None)
    po.add_argument("--opening-swap-t", type=float, default=GEN8_OPENING_SWAP_T)
    po.add_argument("--val-boot-blend", type=float, default=0.30)
    po.add_argument("--iters", type=int, default=40)
    po.add_argument("--envs", type=int, default=160)
    po.add_argument("--exit-envs", type=int, default=0)
    po.add_argument("--exit-horizon-open", type=int, default=10)
    po.add_argument("--exit-val-weight-open", type=float, default=0.90)
    po.add_argument("--exit-margin", type=float, default=0.02)
    po.add_argument("--exit-pol-coef", type=float, default=0.20)
    po.add_argument("--max-ticks", type=int, default=240)
    po.add_argument("--s16-frac", type=float, default=0.25)
    po.add_argument("--s20-frac", type=float, default=0.0)
    po.add_argument("--live-frac", type=float, default=0.55)
    po.add_argument("--anchor-episodes", type=int, default=16)
    po.add_argument("--anchor-every", type=int, default=2)
    po.add_argument("--anchor-workers", type=int, default=6)
    po.add_argument("--no-own-anchors", action="store_true")
    po.add_argument("--include-arena-anchors", action="store_true")
    po.add_argument("--ppo-epochs", type=int, default=3)
    po.add_argument("--batch-size", type=int, default=1024)
    po.add_argument("--lr", type=float, default=6.0e-5)
    po.add_argument("--lr-end", type=float, default=1.0e-5)
    po.add_argument("--total-iters-sched", type=int, default=400)
    po.add_argument("--lr-iter-offset", type=int, default=0)
    po.add_argument("--clip-eps", type=float, default=0.20)
    po.add_argument("--target-kl", type=float, default=0.035)
    po.add_argument("--gamma", type=float, default=0.995)
    po.add_argument("--lam", type=float, default=0.95)
    po.add_argument("--pbrs-coef", type=float, default=0.05)
    po.add_argument("--speed-bonus", type=float, default=0.08)
    po.add_argument("--val-mse-coef", type=float, default=0.45)
    po.add_argument("--val-wdl-coef", type=float, default=0.35)
    po.add_argument("--aux-own-coef", type=float, default=0.15)
    po.add_argument("--aux-prod-coef", type=float, default=0.10)
    po.add_argument("--aux-margin-coef", type=float, default=0.15)
    po.add_argument("--aux-warmup-iters", type=int, default=3)
    po.add_argument("--gate-ent-coef", type=float, default=0.004)
    po.add_argument("--tgt-ent-coef", type=float, default=0.0004)
    po.add_argument("--prim-ent-coef", type=float, default=0.0005)
    po.add_argument("--pct-ent-coef", type=float, default=0.0005)
    po.add_argument("--sec-planet-ent-coef", type=float, default=0.005)
    po.add_argument("--sec-fleet-ent-coef", type=float, default=0.0002)
    po.add_argument("--sec-fleet-prior-p", type=float, default=0.06)
    po.add_argument("--logit-reg-coef", type=float, default=1.0e-4)
    po.add_argument("--temperature", type=float, default=1.0)
    po.add_argument("--snap-every", type=int, default=20)
    po.add_argument("--max-pool", type=int, default=24)
    po.add_argument("--cpp-threads", type=int, default=8)
    po.add_argument("--arena-root", type=str, default=str(DEFAULT_ARENA_ROOT))
    po.add_argument("--seed", type=int, default=82001)
    po.add_argument("--device", type=str, default="auto")
    po.add_argument("--ppo-ratio-mode", choices=["per_head", "joint_scalar"], default="per_head")
    po.add_argument("--exit-soft-tau", type=float, default=0.0, help="Softmax temperature over ExIt candidate Q (0 = argmax).")
    po.add_argument("--exit-opp-replies", type=int, default=1, help="Opponent replies averaged per ExIt candidate.")
    po.add_argument("--torch-compile", action="store_true", help="torch.compile the trunk on CUDA (eager fallback).")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "bootstrap":
        bootstrap_from_gen7(
            teacher_ckpt=args.teacher_ckpt,
            save_path=args.save,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            dim_ff=args.dim_ff,
            pair_dim=args.pair_dim,
            per_layer_pair_bias=bool(args.per_layer_pair_bias),
            midgame_k_max=args.midgame_k_max,
            n_games=args.games,
            n_envs=args.envs,
            max_ticks=args.max_ticks,
            s16_frac=args.s16_frac,
            s20_frac=args.s20_frac,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            cpp_threads=args.cpp_threads,
            use_lookahead=not args.no_lookahead,
            seed=args.seed,
            device_str=args.device,
        )
        return 0
    if args.cmd == "train_selfplay":
        train_selfplay_gen8(
            save_path=args.save,
            init_ckpt=args.init_ckpt,
            state_path=args.state_path,
            pool_dir=args.pool_dir,
            tb_logdir=args.tb_logdir,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            dim_ff=args.dim_ff,
            pair_dim=args.pair_dim,
            per_layer_pair_bias=bool(args.per_layer_pair_bias),
            midgame_k_max=args.midgame_k_max,
            iters=args.iters,
            n_envs=args.envs,
            exit_envs=args.exit_envs,
            exit_mid_prob=args.exit_mid_prob,
            exit_horizon_open=args.exit_horizon_open,
            exit_horizon_mid=args.exit_horizon_mid,
            exit_val_weight_open=args.exit_val_weight_open,
            exit_val_weight_mid=args.exit_val_weight_mid,
            exit_margin=args.exit_margin,
            exit_pol_coef=args.exit_pol_coef,
            exit_val_blend=args.exit_val_blend,
            max_ticks=args.max_ticks,
            s16_frac=args.s16_frac,
            s20_frac=args.s20_frac,
            live_frac=args.live_frac,
            anchor_episodes=args.anchor_episodes,
            anchor_every=args.anchor_every,
            anchor_workers=args.anchor_workers,
            include_own_anchors=not args.no_own_anchors,
            include_arena_anchors=bool(args.include_arena_anchors),
            ppo_epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            lr_end=args.lr_end,
            total_iters_sched=args.total_iters_sched,
            lr_iter_offset=args.lr_iter_offset,
            clip_eps=args.clip_eps,
            target_kl=args.target_kl,
            gamma=args.gamma,
            lam=args.lam,
            pbrs_coef=args.pbrs_coef,
            speed_bonus=args.speed_bonus,
            val_mse_coef=args.val_mse_coef,
            val_wdl_coef=args.val_wdl_coef,
            aux_own_coef=args.aux_own_coef,
            aux_prod_coef=args.aux_prod_coef,
            aux_margin_coef=args.aux_margin_coef,
            aux_warmup_iters=args.aux_warmup_iters,
            gate_ent_coef=args.gate_ent_coef,
            tgt_ent_coef=args.tgt_ent_coef,
            prim_ent_coef=args.prim_ent_coef,
            pct_ent_coef=args.pct_ent_coef,
            sec_planet_ent_coef=args.sec_planet_ent_coef,
            sec_fleet_ent_coef=args.sec_fleet_ent_coef,
            sec_fleet_prior_p=args.sec_fleet_prior_p,
            logit_reg_coef=args.logit_reg_coef,
            temperature=args.temperature,
            snap_every=args.snap_every,
            max_pool=args.max_pool,
            cpp_threads=args.cpp_threads,
            arena_root=Path(args.arena_root),
            seed=args.seed,
            device_str=args.device,
            ppo_ratio_mode=args.ppo_ratio_mode,
            exit_soft_tau=args.exit_soft_tau,
            exit_opp_replies=args.exit_opp_replies,
            torch_compile=bool(args.torch_compile),
            exploiter_every=args.exploiter_every,
            exploiter_iters=args.exploiter_iters,
            exploiter_envs=args.exploiter_envs,
        )
        return 0
    if args.cmd == "train_opening":
        train_opening_gen8(
            main_ckpt=args.main_ckpt,
            save_path=args.save,
            init_ckpt=args.init_ckpt,
            state_path=args.state_path,
            pool_dir=args.pool_dir,
            tb_logdir=args.tb_logdir,
            opening_swap_t=args.opening_swap_t,
            val_boot_blend=args.val_boot_blend,
            iters=args.iters,
            n_envs=args.envs,
            exit_envs=args.exit_envs,
            exit_horizon_open=args.exit_horizon_open,
            exit_val_weight_open=args.exit_val_weight_open,
            exit_margin=args.exit_margin,
            exit_pol_coef=args.exit_pol_coef,
            max_ticks=args.max_ticks,
            s16_frac=args.s16_frac,
            s20_frac=args.s20_frac,
            live_frac=args.live_frac,
            anchor_episodes=args.anchor_episodes,
            anchor_every=args.anchor_every,
            anchor_workers=args.anchor_workers,
            include_own_anchors=not args.no_own_anchors,
            include_arena_anchors=bool(args.include_arena_anchors),
            ppo_epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            lr_end=args.lr_end,
            total_iters_sched=args.total_iters_sched,
            lr_iter_offset=args.lr_iter_offset,
            clip_eps=args.clip_eps,
            target_kl=args.target_kl,
            gamma=args.gamma,
            lam=args.lam,
            pbrs_coef=args.pbrs_coef,
            speed_bonus=args.speed_bonus,
            val_mse_coef=args.val_mse_coef,
            val_wdl_coef=args.val_wdl_coef,
            aux_own_coef=args.aux_own_coef,
            aux_prod_coef=args.aux_prod_coef,
            aux_margin_coef=args.aux_margin_coef,
            aux_warmup_iters=args.aux_warmup_iters,
            gate_ent_coef=args.gate_ent_coef,
            tgt_ent_coef=args.tgt_ent_coef,
            prim_ent_coef=args.prim_ent_coef,
            pct_ent_coef=args.pct_ent_coef,
            sec_planet_ent_coef=args.sec_planet_ent_coef,
            sec_fleet_ent_coef=args.sec_fleet_ent_coef,
            sec_fleet_prior_p=args.sec_fleet_prior_p,
            logit_reg_coef=args.logit_reg_coef,
            temperature=args.temperature,
            snap_every=args.snap_every,
            max_pool=args.max_pool,
            cpp_threads=args.cpp_threads,
            arena_root=Path(args.arena_root),
            seed=args.seed,
            device_str=args.device,
            ppo_ratio_mode=args.ppo_ratio_mode,
            exit_soft_tau=args.exit_soft_tau,
            exit_opp_replies=args.exit_opp_replies,
            torch_compile=bool(args.torch_compile),
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
