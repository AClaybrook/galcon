"""Wave 32 fast multi-arena v4 value dataset collector & cached WDL value-head recalibration.

Collects exact-outcome real-C++ ``feature_version=4`` (``planet_dim=28, edge_dim=16, H=20``) game trajectories
across diverse Search/Pure/Lua matchups and recalibrates Gen 5 WDL value heads with either:
  - Frozen-trunk cached hidden-state recalibration (0.0% policy drift, ~15s training for 40k+ states), or
  - Surgical ``v4`` input-slice (``node_in[:, 22:28]``, ``edge_in[:, 12:16]``) + WDL value calibration with
    an explicit policy-logit anchor so Search priors stay locked while gaining ``ETA > 20`` horizon sight.

Usage:
    python -m galcon.val_recal collect --arena compact6 --games 100 --workers 2 --out outputs/w32_val_c6.npz
    python -m galcon.val_recal train --ckpt checkpoints/galcon_gen5_w30_pure.pt \
        --data outputs/w32_val_c6.npz outputs/w32_val_std18.npz outputs/w32_val_lg24.npz \
        --out outputs/w32_std_vcal.pt --epochs 18 --lr 8e-4
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from galcon.gen5_model import GalconGen5Transformer, build_galcon_gen5_transformer
from galcon.sim import GalconSim
from galcon.tournament import _arena_params, _init_worker_threads, build_bot
from galcon.transformer_bot import (
    GALCON_EDGE_DIM_V4,
    GALCON_MAX_PLANETS,
    GALCON_PLANET_DIM_V3,
    GALCON_TIMELINE_HORIZON,
    canonicalize_galcon_d4,
    extract_galcon_features,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_LUA = "external/GalconModVault/esparano/bots"
_SPARKY = f"lua:{_LUA}/sparky/bot_sparky_v1.6.lua"
_WAFFLE = f"lua:{_LUA}/bot_hivemind/mod_botwar_testing.lua::bots_waffle3z_optimized"
_ESPARAN = f"lua:{_LUA}/bot_esparanbot_v0.2/bot_esparanbot.lua"

DEFAULT_MATCHUPS: Dict[str, List[Tuple[str, str]]] = {
    "compact6": [
        ("search:checkpoints/galcon_gen5_w24.pt?policy_compact_checkpoint_path=checkpoints/galcon_gen5_w29_pure_c6.pt&policy_mode=replace", _SPARKY),
        ("search:checkpoints/galcon_gen5_w24.pt?policy_compact_checkpoint_path=checkpoints/galcon_gen5_w29_pure_c6.pt&policy_mode=replace", _WAFFLE),
        ("search:checkpoints/galcon_gen5_w24.pt?policy_compact_checkpoint_path=checkpoints/galcon_gen5_w29_pure_c6.pt&policy_mode=replace", _ESPARAN),
        ("search:checkpoints/galcon_gen5_w29_pure_c6.pt", _SPARKY),
        ("search:checkpoints/galcon_gen5_w29_pure_c6.pt", _WAFFLE),
        ("search:checkpoints/galcon_gen5_w24.pt", "pure:checkpoints/galcon_gen5_w29_pure_c6.pt"),
        ("search:checkpoints/galcon_gen5_w29_pure_c6.pt", "search:checkpoints/galcon_gen5_w24.pt"),
        ("pure:checkpoints/galcon_gen5_w29_pure_c6.pt", "pure:checkpoints/galcon_gen5_w24_pure.pt"),
    ],
    "standard18": [
        ("search:checkpoints/galcon_gen5_w24.pt", _SPARKY),
        ("search:checkpoints/galcon_gen5_w24.pt", _WAFFLE),
        ("search:checkpoints/galcon_gen5_w24.pt", _ESPARAN),
        ("search:checkpoints/galcon_gen5_w30_pure.pt", _SPARKY),
        ("search:checkpoints/galcon_gen5_w30_pure.pt", _WAFFLE),
        ("search:checkpoints/galcon_gen5_w30_pure.pt", _ESPARAN),
        ("search:checkpoints/galcon_gen5_w24.pt", "pure:checkpoints/galcon_gen5_w30_pure.pt"),
        ("search:checkpoints/galcon_gen5_w30_pure.pt", "search:checkpoints/galcon_gen5_w24.pt"),
        ("search:checkpoints/galcon_gen5_w19.pt", _SPARKY),
        ("pure:checkpoints/galcon_gen5_w30_pure.pt", _SPARKY),
    ],
    "large24": [
        ("search:checkpoints/galcon_gen5_w24.pt", _SPARKY),
        ("search:checkpoints/galcon_gen5_w24.pt", _WAFFLE),
        ("search:checkpoints/galcon_gen5_w24.pt", _ESPARAN),
        ("search:checkpoints/galcon_gen5_w19.pt", _SPARKY),
        ("search:checkpoints/galcon_gen5_w19.pt", _WAFFLE),
        ("search:checkpoints/galcon_gen5_w24.pt", "search:checkpoints/galcon_gen5_w19.pt"),
        ("search:checkpoints/galcon_gen5_w24.pt", "pure:checkpoints/galcon_gen5_w24_pure.pt"),
        ("search:checkpoints/galcon_gen5_w24.pt", "pure:checkpoints/galcon_gen5_w28_pure_lg.pt"),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", _SPARKY),
        ("pure:checkpoints/galcon_gen5_w28_pure_lg.pt", _WAFFLE),
    ],
    "pure_compact6": [
        ("pure:checkpoints/galcon_gen5_w29_pure_c6.pt", _SPARKY),
        ("pure:checkpoints/galcon_gen5_w29_pure_c6.pt", _WAFFLE),
        ("pure:checkpoints/galcon_gen5_w29_pure_c6.pt", _ESPARAN),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", _SPARKY),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", _WAFFLE),
        ("pure:checkpoints/galcon_gen5_w29_pure_c6.pt", "pure:checkpoints/galcon_gen5_w24_pure.pt"),
        ("pure:checkpoints/galcon_gen5_w29_pure_c6.pt", "pure:checkpoints/galcon_gen5_w21_pure.pt"),
        ("pure:checkpoints/galcon_gen5_w21_pure.pt", _SPARKY),
    ],
    "pure_standard18": [
        ("pure:checkpoints/galcon_gen5_w30_pure.pt", _SPARKY),
        ("pure:checkpoints/galcon_gen5_w30_pure.pt", _WAFFLE),
        ("pure:checkpoints/galcon_gen5_w30_pure.pt", _ESPARAN),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", _SPARKY),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", _WAFFLE),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", _ESPARAN),
        ("pure:checkpoints/galcon_gen5_w30_pure.pt", "pure:checkpoints/galcon_gen5_w24_pure.pt"),
        ("pure:checkpoints/galcon_gen5_w30_pure.pt", "pure:checkpoints/galcon_gen5_w21_pure.pt"),
        ("pure:checkpoints/galcon_gen5_w21_pure.pt", _SPARKY),
        ("pure:checkpoints/galcon_gen5_w20_pure.pt", _WAFFLE),
    ],
    "pure_large24": [
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", _SPARKY),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", _WAFFLE),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", _ESPARAN),
        ("pure:checkpoints/galcon_gen5_w28_pure_lg.pt", _SPARKY),
        ("pure:checkpoints/galcon_gen5_w28_pure_lg.pt", _WAFFLE),
        ("pure:checkpoints/galcon_gen5_w28_pure_lg.pt", _ESPARAN),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", "pure:checkpoints/galcon_gen5_w28_pure_lg.pt"),
        ("pure:checkpoints/galcon_gen5_w24_pure.pt", "pure:checkpoints/galcon_gen5_w18_pure.pt"),
        ("pure:checkpoints/galcon_gen5_w28_pure_lg.pt", "pure:checkpoints/galcon_gen5_w21_pure.pt"),
        ("pure:checkpoints/galcon_gen5_w18_pure.pt", _SPARKY),
    ],
}


def _play_and_record(task: Dict) -> Dict[str, np.ndarray]:
    os.chdir(REPO_ROOT)
    _init_worker_threads()
    bot1 = build_bot(task["spec_1"])
    bot2 = build_bot(task["spec_2"])
    sim = GalconSim.create(
        seed=int(task["map_seed"]),
        num_planets=int(task["num_planets"]),
        width=float(task["width"]),
        height=float(task["height"]),
        symmetric=bool(task["symmetric"]),
        max_ticks=int(task["max_ticks"]),
    )
    stride = max(1, int(task["stride"]))
    gid = int(task["game_id"])
    max_n = GALCON_MAX_PLANETS
    pf_list: List[np.ndarray] = []
    tf_list: List[np.ndarray] = []
    ef_list: List[np.ndarray] = []
    pm_list: List[np.ndarray] = []
    np_list: List[int] = []
    pl_list: List[int] = []

    while not sim.done:
        if sim.tick % stride == 0:
            for pid in (1, 2):
                enc = extract_galcon_features(
                    sim, pid, feature_version=4, timeline_horizon=GALCON_TIMELINE_HORIZON
                )
                n = len(enc.planet_ids)
                if 0 < n <= max_n:
                    pf_p = np.zeros((max_n, GALCON_PLANET_DIM_V3), dtype=np.float16)
                    tf_p = np.zeros((max_n, GALCON_TIMELINE_HORIZON, 8), dtype=np.float16)
                    ef_p = np.zeros((max_n, max_n, GALCON_EDGE_DIM_V4), dtype=np.float16)
                    pm_p = np.zeros((max_n,), dtype=np.bool_)
                    pf_p[:n] = canonicalize_galcon_d4(enc.planet_feats).astype(np.float16)
                    tf_p[:n] = enc.timeline_feats.astype(np.float16)
                    ef_p[:n, :n] = enc.edge_feats.astype(np.float16)
                    pm_p[:n] = True
                    pf_list.append(pf_p)
                    tf_list.append(tf_p)
                    ef_list.append(ef_p)
                    pm_list.append(pm_p)
                    np_list.append(n)
                    pl_list.append(pid)
        o1 = bot1.act(sim, 1)
        o2 = bot2.act(sim, 2)
        sim.step({1: o1, 2: o2})

    w = sim.winner()
    vt = np.array(
        [0.0 if w not in (1, 2) else (1.0 if w == pid else -1.0) for pid in pl_list],
        dtype=np.float32,
    )
    if not pf_list:
        return {}
    return {
        "planet_feats": np.stack(pf_list, axis=0),
        "timeline_feats": np.stack(tf_list, axis=0),
        "edge_feats": np.stack(ef_list, axis=0),
        "pad_mask": np.stack(pm_list, axis=0),
        "num_planets": np.array(np_list, dtype=np.int16),
        "game_id": np.full((len(pf_list),), gid, dtype=np.int32),
        "val_targets": vt,
    }


def collect_val_dataset(
    *,
    arena: str,
    games: int,
    seed_base: int,
    stride: int,
    workers: int,
    out_path: Path,
    matchups: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, np.ndarray]:
    """Collect real-C++ ``v4`` value-calibration trajectories with strict per-game IDs."""
    pairs = list(matchups) if matchups is not None else DEFAULT_MATCHUPS[arena]
    base_arena = arena[5:] if arena.startswith("pure_") else arena
    ap = _arena_params(base_arena, 0)
    tasks = []
    for k in range(games):
        sa, sb = pairs[k % len(pairs)]
        swap = (k // len(pairs)) % 2 == 1
        tasks.append(
            dict(
                spec_1=(sb if swap else sa),
                spec_2=(sa if swap else sb),
                map_seed=seed_base + (k // 2),
                game_id=seed_base * 10 + k,
                stride=stride,
                **ap,
            )
        )
    t0 = time.time()
    parts: List[Dict[str, np.ndarray]] = []
    total_states = 0
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn")) as ex:
        for i, res in enumerate(ex.map(_play_and_record, tasks, chunksize=1), 1):
            if res:
                parts.append(res)
                total_states += len(res["val_targets"])
            if i % 10 == 0 or i == len(tasks):
                print(
                    f"[val_collect {arena}] {i}/{len(tasks)} games | {total_states} states ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(str(tmp), **merged)
    tmp.replace(out_path)
    vt = merged["val_targets"]
    print(
        f"[val_collect {arena}] Saved {len(vt)} states ({games}g) -> {out_path} "
        f"(win={100*np.mean(vt>0.5):.1f}% draw={100*np.mean(np.abs(vt)<0.1):.1f}% loss={100*np.mean(vt<-0.5):.1f}%)",
        flush=True,
    )
    return merged


def _soft_wdl_loss(wdl_logits: torch.Tensor, vt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vt_c = vt.clamp(-1.0, 1.0)
    t_draw = 0.65 * (1.0 - vt_c.abs()).pow(2)
    t_win = (1.0 - t_draw + vt_c).mul(0.5).clamp(0.0, 1.0)
    t_loss = (1.0 - t_draw - vt_c).mul(0.5).clamp(0.0, 1.0)
    t_wdl = torch.stack([t_loss, t_draw, t_win], dim=-1)
    wdl_ce = -(t_wdl * F.log_softmax(wdl_logits, dim=-1)).sum(dim=-1).mean()
    probs = F.softmax(wdl_logits, dim=-1)
    val = probs[:, 2] - probs[:, 0]
    mse = F.mse_loss(val, vt_c)
    return 0.65 * wdl_ce + 0.50 * mse, wdl_ce, mse


def _load_gen5_from_ckpt(ckpt_path: Path) -> Tuple[GalconGen5Transformer, Dict]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = build_galcon_gen5_transformer(
        d_model=int(cfg.get("d_model", 192)),
        n_heads=int(cfg.get("n_heads", 6)),
        n_layers=int(cfg.get("n_layers", 6)),
        dim_ff=int(cfg.get("dim_ff", 384)),
        edge_hidden=int(cfg.get("edge_hidden", 24)),
        num_val_queries=int(cfg.get("num_val_queries", 4)),
        feature_version=int(cfg.get("feature_version", 2)),
        enable_ms_coord=bool(cfg.get("enable_ms_coord", False)),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.contempt = 0.0
    model.eval()
    return model, ckpt


def _load_and_pool_datasets(
    paths: Sequence[Path],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Load one or more value-dataset ``.npz`` files and return pooled arrays + per-sample training weights."""
    chunks: List[Dict[str, np.ndarray]] = []
    sw_list: List[np.ndarray] = []
    gid_offset = 0
    for idx, p in enumerate(paths):
        z = np.load(str(p))
        pf = z["planet_feats"]
        tf = z["timeline_feats"]
        ef = z["edge_feats"]
        pm = z["pad_mask"].astype(np.bool_)
        vt = z["val_targets"].astype(np.float32)
        n = len(vt)
        npl = z["num_planets"].astype(np.int16) if "num_planets" in z.files else pm.sum(axis=1).astype(np.int16)
        if "game_id" in z.files:
            gids = z["game_id"].astype(np.int64)
            # Remap to contiguous disjoint IDs across files
            _, inv = np.unique(gids, return_inverse=True)
            gids = (inv + gid_offset).astype(np.int64)
        else:
            # Group legacy EI datasets into 80-state pseudo-game blocks so val split stays leak-free
            gids = (np.arange(n, dtype=np.int64) // 80) + gid_offset
        gid_offset = int(gids.max()) + 1
        # Canonicalize legacy uncanonicalized datasets only if not already fp16 from val_collect
        if pf.dtype != np.float16:
            pf_c = np.zeros((n, pf.shape[1], pf.shape[2]), dtype=np.float16)
            for i in range(n):
                k = int(npl[i])
                if k > 0:
                    pf_c[i, :k] = canonicalize_galcon_d4(pf[i, :k].astype(np.float32)).astype(np.float16)
            pf = pf_c
            tf = tf.astype(np.float16)
            ef = ef.astype(np.float16)
        chunks.append(
            dict(
                planet_feats=pf,
                timeline_feats=tf,
                edge_feats=ef,
                pad_mask=pm,
                num_planets=npl,
                game_id=gids,
                val_targets=vt,
            )
        )
        w = float(weights[idx]) if (weights is not None and idx < len(weights)) else 1.0
        sw_list.append(np.full((n,), w, dtype=np.float32))
    pooled = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
    sw = np.concatenate(sw_list, axis=0)
    return pooled, sw


def _precompute_trunk_hidden(
    model: GalconGen5Transformer,
    data: Dict[str, np.ndarray],
    batch_size: int = 128,
    h_cache: Optional[Path] = None,
) -> np.ndarray:
    """Compute frozen trunk hidden states ``h`` in exact-N buckets (~3x faster than padded 32x32), with optional disk cache."""
    n_tot = len(data["val_targets"])
    max_n = int(data["pad_mask"].shape[1])
    d_model = int(model.config["d_model"])
    if h_cache is not None and h_cache.is_file():
        arr = np.load(str(h_cache))
        if arr.shape == (n_tot, max_n, d_model) and arr.dtype == np.float16:
            print(f"[val_recal] Loaded cached trunk h {arr.shape} <- {h_cache}", flush=True)
            return arr
    fv = int(model.feature_version)
    p_dim = 22 if fv <= 2 else GALCON_PLANET_DIM_V3
    e_dim = 12 if fv <= 3 else GALCON_EDGE_DIM_V4
    h_all = np.zeros((n_tot, max_n, d_model), dtype=np.float16)
    npl = data["num_planets"]
    t0 = time.time()
    model.eval()
    with torch.inference_mode():
        for k_n in sorted(np.unique(npl).tolist()):
            idxs = np.nonzero(npl == k_n)[0]
            for s in range(0, len(idxs), batch_size):
                bi = idxs[s : s + batch_size]
                pf = torch.from_numpy(data["planet_feats"][bi, :k_n, :p_dim].astype(np.float32))
                tf = torch.from_numpy(data["timeline_feats"][bi, :k_n].astype(np.float32))
                ef = torch.from_numpy(data["edge_feats"][bi, :k_n, :k_n, :e_dim].astype(np.float32))
                pm = torch.from_numpy(data["pad_mask"][bi, :k_n])
                h = model.encode_planets(pf, tf, ef, pm).numpy().astype(np.float16)
                h_all[bi, :k_n] = h
    print(f"[val_recal] Precomputed frozen trunk h for {n_tot} states in {time.time() - t0:.1f}s", flush=True)
    if h_cache is not None:
        h_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = h_cache.with_name(h_cache.stem + ".tmp.npy")
        np.save(str(tmp), h_all)
        tmp.replace(h_cache)
    return h_all


def score_teacher_values(
    *,
    ckpt_paths: Sequence[Path],
    data_paths: Sequence[Path],
    out_path: Path,
    ckpt_weights: Optional[Sequence[float]] = None,
    h_cache_first: Optional[Path] = None,
    num_threads: int = 2,
) -> Dict[str, np.ndarray]:
    """Compute calibrated WDL probabilities & scalar values from 1+ teacher checkpoints across pooled datasets."""
    torch.set_num_threads(max(1, num_threads))
    data, _ = _load_and_pool_datasets(data_paths)
    n_tot = len(data["val_targets"])
    pm_all = data["pad_mask"]
    npl_all = data["num_planets"]
    w = np.ones((len(ckpt_paths),), dtype=np.float32) if not ckpt_weights else np.array(ckpt_weights, dtype=np.float32)
    w = w / float(w.sum())
    wdl_blend = np.zeros((n_tot, 3), dtype=np.float32)
    for idx, cp in enumerate(ckpt_paths):
        m, _ = _load_gen5_from_ckpt(cp)
        hc = h_cache_first if idx == 0 else None
        h_all = _precompute_trunk_hidden(m, data, h_cache=hc)
        pr_chunks: List[np.ndarray] = []
        with torch.inference_mode():
            for s in range(0, n_tot, 512):
                bi = np.arange(s, min(n_tot, s + 512))
                k_n = int(npl_all[bi].max())
                h = torch.from_numpy(h_all[bi, :k_n].astype(np.float32))
                pm = torch.from_numpy(pm_all[bi, :k_n])
                pr_chunks.append(F.softmax(m.decode_wdl_from_hidden(h, pm), dim=-1).numpy())
        pr = np.concatenate(pr_chunks, axis=0)
        wdl_blend += float(w[idx]) * pr
    val_blend = (wdl_blend[:, 2] - wdl_blend[:, 0]).astype(np.float32)
    out = {"teacher_wdl": wdl_blend.astype(np.float16), "teacher_val": val_blend}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(str(tmp), **out)
    tmp.replace(out_path)
    print(
        f"[val_recal] Scored {n_tot} states with {[p.name for p in ckpt_paths]} -> {out_path} "
        f"(p_draw={wdl_blend[:,1].mean():.3f}, std_v={val_blend.std():.3f})",
        flush=True,
    )
    return out


def _eval_from_hidden(
    model: GalconGen5Transformer,
    h_all: np.ndarray,
    pm_all: np.ndarray,
    vt_all: np.ndarray,
    npl_all: np.ndarray,
    idxs: np.ndarray,
    batch_size: int = 512,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    preds_l: List[np.ndarray] = []
    logits_l: List[np.ndarray] = []
    with torch.inference_mode():
        for s in range(0, len(idxs), batch_size):
            bi = idxs[s : s + batch_size]
            k_n = int(npl_all[bi].max())
            h = torch.from_numpy(h_all[bi, :k_n].astype(np.float32))
            pm = torch.from_numpy(pm_all[bi, :k_n])
            wl = model.decode_wdl_from_hidden(h, pm)
            pr = F.softmax(wl, dim=-1)
            val = (pr[:, 2] - pr[:, 0]).numpy()
            logits_l.append(wl.numpy())
            preds_l.append(val)
    preds = np.concatenate(preds_l, axis=0)
    wl_all = torch.from_numpy(np.concatenate(logits_l, axis=0))
    vt = vt_all[idxs]
    npl = npl_all[idxs]

    def _stats(mask: np.ndarray) -> Dict[str, float]:
        if not np.any(mask):
            return {}
        v_m = vt[mask]
        p_m = preds[mask]
        loss_t, ce_t, mse_t = _soft_wdl_loss(wl_all[mask], torch.from_numpy(v_m))
        nz = np.abs(v_m) > 0.5
        vsign = float(np.mean((p_m[nz] > 0.0) == (v_m[nz] > 0.0))) if np.any(nz) else 0.0
        corr = float(np.corrcoef(p_m, v_m)[0, 1]) if np.std(p_m) > 1e-6 and np.std(v_m) > 1e-6 else 0.0
        return {
            "n": int(mask.sum()),
            "v_loss": float(loss_t.item()),
            "wdl_ce": float(ce_t.item()),
            "mse": float(mse_t.item()),
            "vsign": vsign,
            "corr": corr,
        }

    out = {"ALL": _stats(np.ones((len(idxs),), dtype=np.bool_))}
    for tag, cond in (
        ("C6", npl <= 10),
        ("S18", (npl >= 11) & (npl <= 21)),
        ("L24", npl >= 22),
    ):
        st = _stats(cond)
        if st:
            out[tag] = st
    return out


def _fmt_eval(prefix: str, stats: Dict[str, Dict[str, float]]) -> str:
    parts = []
    for k in ("ALL", "C6", "S18", "L24"):
        if k in stats:
            s = stats[k]
            parts.append(
                f"{k}(n={s['n']}): vloss={s['v_loss']:.4f} mse={s['mse']:.4f} vsign={100*s['vsign']:.2f}%"
            )
    return f"{prefix} | " + "  ".join(parts)


def recalibrate_value_head(
    *,
    ckpt_path: Path,
    data_paths: Sequence[Path],
    out_path: Path,
    data_weights: Optional[Sequence[float]] = None,
    teacher_npz: Optional[Path] = None,
    teacher_blend: float = 0.0,
    draw_weight: float = 1.0,
    h_cache: Optional[Path] = None,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 8e-5,
    weight_decay: float = 2e-2,
    head_dropout: float = 0.15,
    val_anchor_l2: float = 0.05,
    select_arena: str = "ALL",
    val_frac: float = 0.15,
    unfreeze_v4_inputs: bool = False,
    policy_kl_coef: float = 2.0,
    seed: int = 3200,
    num_threads: int = 2,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Recalibrate a Gen 5 checkpoint's WDL value head on pooled real-C++ ``v4`` datasets."""
    torch.set_num_threads(max(1, num_threads))
    torch.manual_seed(seed)
    np.random.seed(seed)

    model, ckpt = _load_gen5_from_ckpt(ckpt_path)
    if head_dropout > 0.0:
        model.head_drop.p = float(head_dropout)
    data, sw = _load_and_pool_datasets(data_paths, data_weights)
    vt_raw = data["val_targets"]
    if draw_weight != 1.0:
        sw = sw * np.where(np.abs(vt_raw) < 0.1, float(draw_weight), 1.0).astype(np.float32)

    tb = max(0.0, min(1.0, float(teacher_blend)))
    t_wdl_all: Optional[np.ndarray] = None
    t_val_all: Optional[np.ndarray] = None
    if teacher_npz is not None and tb > 0.0:
        tz = np.load(str(teacher_npz))
        t_wdl_all = tz["teacher_wdl"].astype(np.float32)
        t_val_all = tz["teacher_val"].astype(np.float32)
        if len(t_val_all) != len(vt_raw):
            raise ValueError(f"teacher_npz length {len(t_val_all)} != dataset length {len(vt_raw)}")

    gids = data["game_id"]
    uniq_g = np.unique(gids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq_g)
    n_val_g = max(1, int(round(len(uniq_g) * val_frac)))
    val_g = set(uniq_g[:n_val_g].tolist())
    val_mask = np.array([int(g) in val_g for g in gids], dtype=np.bool_)
    tr_idx = np.nonzero(~val_mask)[0]
    va_idx = np.nonzero(val_mask)[0]
    sel_key = select_arena if select_arena in ("ALL", "C6", "S18", "L24") else "ALL"
    print(
        f"[val_recal] {ckpt_path.name} (fv={model.feature_version}, unfreeze_v4={unfreeze_v4_inputs}, "
        f"lr={lr:.1e}, drop={head_dropout:.2f}, anchor={val_anchor_l2:.2f}, t_blend={tb:.2f}, draw_w={draw_weight:.2f}, sel={sel_key}) | "
        f"train={len(tr_idx)} states ({len(uniq_g)-n_val_g}g), val={len(va_idx)} states ({n_val_g}g)",
        flush=True,
    )

    def _wdl_target_tensors(bi: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        vt = torch.from_numpy(vt_raw[bi]).clamp(-1.0, 1.0)
        t_draw = 0.65 * (1.0 - vt.abs()).pow(2)
        t_win = (1.0 - t_draw + vt).mul(0.5).clamp(0.0, 1.0)
        t_loss = (1.0 - t_draw - vt).mul(0.5).clamp(0.0, 1.0)
        t_wdl = torch.stack([t_loss, t_draw, t_win], dim=-1)
        if t_wdl_all is not None and t_val_all is not None and tb > 0.0:
            tw = torch.from_numpy(t_wdl_all[bi])
            tv = torch.from_numpy(t_val_all[bi]).clamp(-1.0, 1.0)
            t_wdl = (1.0 - tb) * t_wdl + tb * tw
            vt = (1.0 - tb) * vt + tb * tv
        return t_wdl, vt

    # Validation always evaluated against blended target when teacher_blend>0 (and raw outcomes printed via eval_vt)
    eval_vt = (
        ((1.0 - tb) * vt_raw + tb * t_val_all).astype(np.float32)
        if (t_val_all is not None and tb > 0.0)
        else vt_raw
    )

    if not unfreeze_v4_inputs:
        # Fast exact cached-hidden frozen-trunk mode: 0.0% policy drift, ~15s after precompute
        h_all = _precompute_trunk_hidden(model, data, h_cache=h_cache)
        before = _eval_from_hidden(model, h_all, data["pad_mask"], eval_vt, data["num_planets"], va_idx)
        print(_fmt_eval("[BEFORE]", before), flush=True)

        for pname, p in model.named_parameters():
            p.requires_grad_(pname.startswith("val_"))
        val_named = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
        val_params = [p for _, p in val_named]
        val_init = {k: p.detach().clone() for k, p in val_named}
        opt = torch.optim.AdamW(val_params, lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)

        def _metric(ev: Dict[str, Dict[str, float]]) -> float:
            k_use = sel_key if sel_key in ev else "ALL"
            return float(ev[k_use]["v_loss"])

        best_vloss = _metric(before)
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_eval = before
        pm_all = data["pad_mask"]
        npl_all = data["num_planets"]
        t0 = time.time()

        for ep in range(1, epochs + 1):
            model.eval()
            if head_dropout > 0.0:
                model.head_drop.train()
            order = tr_idx.copy()
            rng.shuffle(order)
            for s in range(0, len(order), batch_size):
                bi = order[s : s + batch_size]
                k_n = int(npl_all[bi].max())
                h = torch.from_numpy(h_all[bi, :k_n].astype(np.float32))
                pm = torch.from_numpy(pm_all[bi, :k_n])
                t_wdl, vt_c = _wdl_target_tensors(bi)
                wb = torch.from_numpy(sw[bi])
                opt.zero_grad(set_to_none=True)
                wl = model.decode_wdl_from_hidden(h, pm)
                ce_i = -(t_wdl * F.log_softmax(wl, dim=-1)).sum(dim=-1)
                pr = F.softmax(wl, dim=-1)
                mse_i = (pr[:, 2] - pr[:, 0] - vt_c).pow(2)
                loss = ((0.65 * ce_i + 0.50 * mse_i) * wb).sum() / wb.sum().clamp_min(1e-6)
                if val_anchor_l2 > 0.0:
                    anc = sum((p - val_init[k]).pow(2).mean() for k, p in val_named)
                    loss = loss + val_anchor_l2 * anc
                loss.backward()
                nn.utils.clip_grad_norm_(val_params, 1.0)
                opt.step()
            sched.step()
            cur = _eval_from_hidden(model, h_all, pm_all, eval_vt, npl_all, va_idx)
            if _metric(cur) < best_vloss:
                best_vloss = _metric(cur)
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_eval = cur
            print(_fmt_eval(f"[ep {ep:2d}/{epochs} {time.time()-t0:4.1f}s]", cur), flush=True)
    else:
        # Surgical v4 input-slice + WDL value calibration with exact KL-MSE lock on base ms_logits
        if int(model.feature_version) < 4:
            raise ValueError("--unfreeze-v4-inputs requires a feature_version=4 checkpoint (upgrade via upgrade_gen5_to_v4 first)")
        base_model, _ = _load_gen5_from_ckpt(ckpt_path)
        for p in base_model.parameters():
            p.requires_grad_(False)

        def _eval_full(m: GalconGen5Transformer) -> Dict[str, Dict[str, float]]:
            h_va = _precompute_trunk_hidden(m, {k: v[va_idx] for k, v in data.items()}, batch_size=128)
            return _eval_from_hidden(
                m, h_va, data["pad_mask"][va_idx], eval_vt[va_idx], data["num_planets"][va_idx],
                np.arange(len(va_idx)),
            )

        def _metric(ev: Dict[str, Dict[str, float]]) -> float:
            k_use = sel_key if sel_key in ev else "ALL"
            return float(ev[k_use]["v_loss"])

        before = _eval_full(model)
        print(_fmt_eval("[BEFORE v4-slice]", before), flush=True)
        for pname, p in model.named_parameters():
            allow = pname.startswith("val_") or pname in ("node_in.0.weight", "edge_in.0.weight")
            p.requires_grad_(allow)
        val_named = [(k, p) for k, p in model.named_parameters() if p.requires_grad and k.startswith("val_")]
        val_p = [p for _, p in val_named]
        val_init = {k: p.detach().clone() for k, p in val_named}
        in_p = [p for k, p in model.named_parameters() if p.requires_grad and not k.startswith("val_")]
        node_in_init = model.node_in[0].weight.detach().clone()
        edge_in_init = model.edge_in[0].weight.detach().clone()
        opt = torch.optim.AdamW(
            [{"params": val_p, "lr": lr}, {"params": in_p, "lr": lr * 0.5}],
            weight_decay=weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)

        best_vloss = _metric(before)
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_eval = before
        pm_all = data["pad_mask"]
        npl_all = data["num_planets"]
        t0 = time.time()

        # Bucket training indices by planet count for fast exact-N full forward
        tr_by_n = {k_n: tr_idx[npl_all[tr_idx] == k_n] for k_n in np.unique(npl_all[tr_idx]).tolist()}
        for ep in range(1, epochs + 1):
            model.eval()
            if head_dropout > 0.0:
                model.head_drop.train()
            batches = []
            for k_n, arr in tr_by_n.items():
                perm = arr.copy()
                rng.shuffle(perm)
                for s in range(0, len(perm), batch_size):
                    batches.append((k_n, perm[s : s + batch_size]))
            rng.shuffle(batches)
            max_kl = 0.0
            for k_n, bi in batches:
                pf = torch.from_numpy(data["planet_feats"][bi, :k_n].astype(np.float32))
                tf = torch.from_numpy(data["timeline_feats"][bi, :k_n].astype(np.float32))
                ef = torch.from_numpy(data["edge_feats"][bi, :k_n, :k_n].astype(np.float32))
                pm = torch.from_numpy(pm_all[bi, :k_n])
                t_wdl, vt_c = _wdl_target_tensors(bi)
                wb = torch.from_numpy(sw[bi])
                with torch.no_grad():
                    base_ms_l, _, _ = base_model.forward_multi_send(pf, tf, ef, pm)
                opt.zero_grad(set_to_none=True)
                ms_l, _, _, wl = model.forward_multi_send(pf, tf, ef, pm, return_wdl=True)
                ce_i = -(t_wdl * F.log_softmax(wl, dim=-1)).sum(dim=-1)
                pr = F.softmax(wl, dim=-1)
                mse_i = (pr[:, 2] - pr[:, 0] - vt_c).pow(2)
                v_loss = ((0.65 * ce_i + 0.50 * mse_i) * wb).sum() / wb.sum().clamp_min(1e-6)
                pol_anchor = F.mse_loss(ms_l, base_ms_l)
                loss = v_loss + policy_kl_coef * pol_anchor
                if val_anchor_l2 > 0.0:
                    anc = sum((p - val_init[k]).pow(2).mean() for k, p in val_named)
                    loss = loss + val_anchor_l2 * anc
                loss.backward()
                # Strictly zero gradients on pre-existing v2 input slices (planet 0:22, timeline 28:, edge 0:12)
                if model.node_in[0].weight.grad is not None:
                    model.node_in[0].weight.grad[:, :22].zero_()
                    model.node_in[0].weight.grad[:, 28:].zero_()
                if model.edge_in[0].weight.grad is not None:
                    model.edge_in[0].weight.grad[:, :12].zero_()
                nn.utils.clip_grad_norm_(val_p + in_p, 1.0)
                opt.step()
                # Restore frozen slices after AdamW step so decoupled weight decay never mutates base v2 weights
                with torch.no_grad():
                    model.node_in[0].weight[:, :22].copy_(node_in_init[:, :22])
                    model.node_in[0].weight[:, 28:].copy_(node_in_init[:, 28:])
                    model.edge_in[0].weight[:, :12].copy_(edge_in_init[:, :12])
                max_kl = max(max_kl, float((ms_l.detach() - base_ms_l).abs().max().item()))
            sched.step()
            cur = _eval_full(model)
            if _metric(cur) < best_vloss:
                best_vloss = _metric(cur)
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_eval = cur
            print(f"{_fmt_eval(f'[ep {ep:2d}/{epochs} {time.time()-t0:4.1f}s]', cur)}  max_dlogit={max_kl:.4f}", flush=True)

    print(_fmt_eval("[BEST]", best_eval), flush=True)
    out_ckpt = dict(ckpt)
    out_ckpt["model_state_dict"] = best_sd
    out_ckpt["val_recal_before"] = before
    out_ckpt["val_recal_after"] = best_eval
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.pt")
    torch.save(out_ckpt, str(tmp))
    tmp.replace(out_path)
    print(f"[val_recal] Saved recalibrated checkpoint -> {out_path}", flush=True)
    return {"before": before, "after": best_eval}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 32 fast v4 value-dataset collection & cached WDL recalibration.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Collect real-C++ v4 value-calibration trajectories.")
    p_col.add_argument("--arena", choices=sorted(DEFAULT_MATCHUPS), required=True)
    p_col.add_argument("--games", type=int, default=80)
    p_col.add_argument("--seed-base", type=int, default=91000)
    p_col.add_argument("--stride", type=int, default=1)
    p_col.add_argument("--workers", type=int, default=2)
    p_col.add_argument("--out", required=True)

    p_sc = sub.add_parser("score", help="Score pooled datasets with 1+ teacher value heads for WDL distillation.")
    p_sc.add_argument("--ckpts", nargs="+", required=True)
    p_sc.add_argument("--ckpt-weights", nargs="*", type=float, default=None)
    p_sc.add_argument("--data", nargs="+", required=True)
    p_sc.add_argument("--h-cache-first", default="")
    p_sc.add_argument("--out", required=True)
    p_sc.add_argument("--threads", type=int, default=2)

    p_tr = sub.add_parser("train", help="Recalibrate Gen 5 WDL value head on collected v4 datasets.")
    p_tr.add_argument("--ckpt", required=True)
    p_tr.add_argument("--data", nargs="+", required=True)
    p_tr.add_argument("--weights", nargs="*", type=float, default=None)
    p_tr.add_argument("--teacher-npz", default="")
    p_tr.add_argument("--teacher-blend", type=float, default=0.0)
    p_tr.add_argument("--draw-weight", type=float, default=1.0)
    p_tr.add_argument("--h-cache", default="")
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--epochs", type=int, default=8)
    p_tr.add_argument("--batch-size", type=int, default=256)
    p_tr.add_argument("--lr", type=float, default=8e-5)
    p_tr.add_argument("--weight-decay", type=float, default=2e-2)
    p_tr.add_argument("--head-dropout", type=float, default=0.15)
    p_tr.add_argument("--val-anchor-l2", type=float, default=0.05)
    p_tr.add_argument("--select-arena", choices=("ALL", "C6", "S18", "L24"), default="ALL")
    p_tr.add_argument("--val-frac", type=float, default=0.15)
    p_tr.add_argument("--unfreeze-v4-inputs", action="store_true")
    p_tr.add_argument("--policy-kl-coef", type=float, default=2.0)
    p_tr.add_argument("--seed", type=int, default=3200)
    p_tr.add_argument("--threads", type=int, default=2)

    a = ap.parse_args(argv)
    if a.cmd == "collect":
        collect_val_dataset(
            arena=a.arena,
            games=a.games,
            seed_base=a.seed_base,
            stride=a.stride,
            workers=a.workers,
            out_path=Path(a.out),
        )
    elif a.cmd == "score":
        score_teacher_values(
            ckpt_paths=[Path(p) for p in a.ckpts],
            data_paths=[Path(p) for p in a.data],
            out_path=Path(a.out),
            ckpt_weights=a.ckpt_weights if a.ckpt_weights else None,
            h_cache_first=Path(a.h_cache_first) if a.h_cache_first else None,
            num_threads=a.threads,
        )
    else:
        recalibrate_value_head(
            ckpt_path=Path(a.ckpt),
            data_paths=[Path(p) for p in a.data],
            out_path=Path(a.out),
            data_weights=a.weights if a.weights else None,
            teacher_npz=Path(a.teacher_npz) if a.teacher_npz else None,
            teacher_blend=a.teacher_blend,
            draw_weight=a.draw_weight,
            h_cache=Path(a.h_cache) if a.h_cache else None,
            epochs=a.epochs,
            batch_size=a.batch_size,
            lr=a.lr,
            weight_decay=a.weight_decay,
            head_dropout=a.head_dropout,
            val_anchor_l2=a.val_anchor_l2,
            select_arena=a.select_arena,
            val_frac=a.val_frac,
            unfreeze_v4_inputs=a.unfreeze_v4_inputs,
            policy_kl_coef=a.policy_kl_coef,
            seed=a.seed,
            num_threads=a.threads,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
