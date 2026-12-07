"""Gen 7 Joint Planet+Fleet Relational Transformer with [CLS] Global Token & MarginTarget Decoding.

Key architectural and physics upgrades over Gen 6.5 (``GalconGen6Transformer``):
1. **Dedicated ``[CLS]`` Global Token in Self-Attention (Zero Fleet-Count Dilution):**
   Prepends a learned ``[CLS]`` global token seeded by ``glob_in(glob)`` at index ``0`` with zero
   spatial decay so ``[CLS]`` attends freely across all ``P + F`` planet and fleet tokens.
   ``hold_head``, ``pct_head``, and ``val_wdl_head`` read ``h_cls`` directly instead of mean-pooling
   over variable fleet counts.
2. **Exact Galcon 2 Physics Calibration:**
   Uses exact swarm arrival spread ``_SWARM_SHAPE_K = 1.75`` and 1-tick relay hop overhead
   ``_HOP_OVERHEAD = 0.25`` across all 4 arrival horizons (1s / 3s / 8s / 15s) and reverse-Dijkstra
   multi-hop fleet reachability.
3. **Zero Passive Biases + ``MarginTarget`` Hold Decoding:**
   Removes Gen 6's ``+0.50`` midgame hold bias, ``0.75`` redirect threshold, and ``-1.5`` source
   selector bias. Uses unified ``0.50`` planet/fleet selection thresholds and ``MarginTarget``
   (hold iff ``P(HOLD) >= 0.50``, else argmax planet), eliminating the train/eval mismatch when
   action probability spreads across multiple tactical targets.
4. **Lean High-Throughput Backbone (default ``3L / D=128 / H=4 / ff=256``, ~680K params):**
   ~3.8x smaller and faster than Gen 6.5 (``5L / D=192``) for ~3-4 ms/t CPU inference and
   massive GPU-batched lockstep PFSP self-play throughput, with fused SDPA attention and
   vectorized GPU ``compute_gen7_sel_extra_batch``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from galcon.gen6_model import (
    _REACH_C_LIB,
    _combine_disjoint_orders,
    _make_t1_tactical_variant,
    _make_tactical_candidates,
    _orders_canonical_key,
    _py_heuristic_fallback,
)
from galcon.sim import GalconSim, Order, RedirOrder, SHIP_RADIUS, SendOrder

GEN7_MAX_PLANETS = 32
GEN7_MAX_FLEETS = 64
GEN7_TOKEN_DIM = 40
GEN7_GLOB_DIM = 12
GEN7_SEL_EXTRA_DIM = 8
GEN7_NUM_PCT_BUCKETS = 20  # 5, 10, ..., 100
GEN7_OPENING_SWAP_T = 10.0

GEN7_SWARM_SHAPE_K = 1.75
GEN7_HOP_OVERHEAD = 0.25
GEN7_DEFAULT_HOLD_BIAS = 0.0
GEN7_DEFAULT_SEL_THRESHOLD = 0.50
GEN7_DEFAULT_REDIR_THRESHOLD = 0.50
GEN7_AUX_HORIZONS: Tuple[int, int, int] = (12, 28, 48)  # +3s / +7s / +12s at 4 Hz

_ARRIVAL_HORIZONS = np.array([1.0, 3.0, 8.0, 15.0], dtype=np.float64)


@dataclass
class EncodedGen7State:
    """Compact encoded state for ``GalconGen7Transformer``."""

    player: int
    planet_ids: List[int]
    fleet_ids: List[int]
    tok: np.ndarray  # (T, 40) float32
    coords: np.ndarray  # (T, 2) float32, normalized by map diagonal
    ftgt: np.ndarray  # (T,) int32, -1 for planets, target planet index for fleets
    sel_mask: np.ndarray  # (T,) bool, legal selectable own planets/fleets
    legal_targets: np.ndarray  # (P,) bool, planets with >=1 legal source (send or redir)
    glob: np.ndarray  # (12,) float32
    raw_ships: np.ndarray  # (T,) float32
    raw_x: np.ndarray  # (T,) float32
    raw_y: np.ndarray  # (T,) float32
    raw_p_rad: np.ndarray  # (P,) float32
    raw_p_ships: np.ndarray  # (P,) float32
    raw_p_own_sign: np.ndarray  # (P,) float32 (+1 mine, -1 enemy, 0 neutral)
    map_diag: float
    fleet_speed: float
    allow_redirect: bool


def _reach_dijkstra_gen7(
    p_cnt: int,
    g_mat: np.ndarray,
    p_rel: np.ndarray,
    p_ships: np.ndarray,
    target: int,
    side: int,
    own_only: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reverse Dijkstra fallback with exact ``GEN7_HOP_OVERHEAD = 0.25``."""
    dist = np.full(p_cnt, 1e9, dtype=np.float64)
    cost = np.zeros(p_cnt, dtype=np.float64)
    vis = np.zeros(p_cnt, dtype=np.bool_)
    dist[target] = 0.0
    big = np.full(p_cnt, 1e18, dtype=np.float64)

    for _ in range(p_cnt):
        u = int(np.argmin(np.where(vis, big, dist)))
        best = float(dist[u])
        if vis[u] or best >= 1e8:
            break
        vis[u] = True
        if u != target:
            if own_only and int(p_rel[u]) != side:
                continue
            hop = GEN7_HOP_OVERHEAD
            ucost = float(cost[u]) + (0.0 if int(p_rel[u]) == side else float(p_ships[u]))
        else:
            hop = 0.0
            ucost = 0.0
        nt = best + hop + g_mat[:, u]
        better = (~vis) & (nt < dist)
        if np.any(better):
            dist[better] = nt[better]
            cost[better] = ucost
    return dist, cost


def _reach_add_vec(
    ships: np.ndarray,
    t_own: np.ndarray,
    t_any: np.ndarray,
    c_any: np.ndarray,
    deadlines: np.ndarray,
) -> np.ndarray:
    if ships.size == 0:
        return np.zeros(3, dtype=np.float64)
    net_any = np.maximum(0.0, ships - c_any)
    v_own = np.where(t_own[:, None] <= deadlines[None, :], ships[:, None], 0.0)
    v_any = np.where(t_any[:, None] <= deadlines[None, :], net_any[:, None], 0.0)
    return np.maximum(v_own, v_any).sum(axis=0)


def extract_gen7_state(
    sim: GalconSim,
    player: int,
    *,
    mirror_x: Optional[bool] = None,
    mirror_y: Optional[bool] = None,
    max_planets: int = GEN7_MAX_PLANETS,
    max_fleets: int = GEN7_MAX_FLEETS,
) -> EncodedGen7State:
    """Extract canonicalized Gen 7 features from ``GalconSim`` (matches C++ ``sim_extract_gen7_batch``)."""
    width = max(1.0, float(sim.width))
    height = max(1.0, float(sim.height))
    diag = max(1.0, math.hypot(width, height))
    speed = max(1e-3, float(sim.fleet_speed))
    match_t = float(sim.tick) * float(sim.tick_dt)
    allow_redir = bool(sim.allow_redirect)

    planet_ids = sorted(sim.planets.keys())[:max_planets]
    p_cnt = len(planet_ids)
    slot_of = {pid: idx for idx, pid in enumerate(planet_ids)}

    px = np.empty(p_cnt, dtype=np.float64)
    py = np.empty(p_cnt, dtype=np.float64)
    p_ships = np.empty(p_cnt, dtype=np.float64)
    p_prod = np.empty(p_cnt, dtype=np.float64)
    p_rad = np.empty(p_cnt, dtype=np.float64)
    p_rel = np.empty(p_cnt, dtype=np.int32)  # 0=mine, 1=enemy, 2=neutral
    for i, pid in enumerate(planet_ids):
        p = sim.planets[pid]
        px[i] = float(p.x)
        py[i] = float(p.y)
        p_ships[i] = float(p.ships)
        p_prod[i] = float(p.production)
        p_rad[i] = float(p.radius)
        if p.owner == player:
            p_rel[i] = 0
        elif p.owner == 0:
            p_rel[i] = 2
        else:
            p_rel[i] = 1

    mine_p = p_rel == 0
    enemy_p = p_rel == 1
    neut_p = p_rel == 2

    if mirror_x is None or mirror_y is None:
        if np.any(mine_p):
            w_p = p_prod[mine_p] + 1.0
            cx_m = float((px[mine_p] * w_p).sum() / w_p.sum())
            cy_m = float((py[mine_p] * w_p).sum() / w_p.sum())
        else:
            cx_m, cy_m = 0.0, 0.0
        use_mx = (cx_m > width * 0.5) if mirror_x is None else bool(mirror_x)
        use_my = (cy_m > height * 0.5) if mirror_y is None else bool(mirror_y)
    else:
        use_mx = bool(mirror_x)
        use_my = bool(mirror_y)

    fl_id: List[int] = []
    fl_own: List[int] = []
    fl_tgt: List[int] = []
    fl_ships_l: List[float] = []
    fl_x_l: List[float] = []
    fl_y_l: List[float] = []
    fl_d_l: List[float] = []
    fl_r_l: List[float] = []

    for fid in sorted(sim.fleets.keys()):
        fl = sim.fleets[fid]
        ti = slot_of.get(fl.target)
        if ti is None:
            continue
        fx = float(fl.x)
        fy = float(fl.y)
        dist = math.hypot(px[ti] - fx, py[ti] - fy) - p_rad[ti] - SHIP_RADIUS
        if dist < 0.0:
            dist = 0.0
        fl_id.append(fid)
        fl_own.append(int(fl.owner))
        fl_tgt.append(ti)
        fl_ships_l.append(float(fl.ships))
        fl_x_l.append(fx)
        fl_y_l.append(fy)
        fl_d_l.append(dist)
        fl_r_l.append(float(fl.radius))

    nf = len(fl_id)
    f_own = np.array(fl_own, dtype=np.int32)
    f_tgt = np.array(fl_tgt, dtype=np.int32)
    f_ships = np.array(fl_ships_l, dtype=np.float64)
    f_x = np.array(fl_x_l, dtype=np.float64)
    f_y = np.array(fl_y_l, dtype=np.float64)
    f_d = np.array(fl_d_l, dtype=np.float64)
    f_r = np.array(fl_r_l, dtype=np.float64)

    inc0 = np.zeros(p_cnt, dtype=np.float64)
    inc1 = np.zeros(p_cnt, dtype=np.float64)
    eta0 = np.full(p_cnt, 1e9, dtype=np.float64)
    eta1 = np.full(p_cnt, 1e9, dtype=np.float64)
    arr = np.zeros((p_cnt, 8), dtype=np.float64)

    if nf > 0:
        f_e0 = np.maximum(0.0, f_d - GEN7_SWARM_SHAPE_K * f_r) / speed
        f_e1 = np.maximum(0.0, f_d + GEN7_SWARM_SHAPE_K * f_r) / speed
        f_eta = f_d / speed
        f_mine = f_own == player

        span = f_e1 - f_e0
        small = span < 1e-3
        safe_span = np.where(small, 1.0, span)
        frac = np.where(
            small[:, None],
            (_ARRIVAL_HORIZONS[None, :] >= f_e0[:, None]).astype(np.float64),
            np.clip((_ARRIVAL_HORIZONS[None, :] - f_e0[:, None]) / safe_span[:, None], 0.0, 1.0),
        )
        landed = f_ships[:, None] * frac

        for k in range(nf):
            ti = int(f_tgt[k])
            if f_mine[k]:
                arr[ti, 0:4] += landed[k]
                inc0[ti] += f_ships[k]
                if f_eta[k] < eta0[ti]:
                    eta0[ti] = f_eta[k]
            else:
                arr[ti, 4:8] += landed[k]
                inc1[ti] += f_ships[k]
                if f_eta[k] < eta1[ti]:
                    eta1[ti] = f_eta[k]

        my_ships = float(f_ships[f_mine].sum())
        en_ships = float(f_ships[~f_mine].sum())
    else:
        f_e0 = np.empty(0, dtype=np.float64)
        f_e1 = np.empty(0, dtype=np.float64)
        f_eta = np.empty(0, dtype=np.float64)
        f_mine = np.empty(0, dtype=bool)
        my_ships = 0.0
        en_ships = 0.0

    my_ships += float(p_ships[mine_p].sum())
    en_ships += float(p_ships[enemy_p].sum())
    my_prod = float(p_prod[mine_p].sum())
    en_prod = float(p_prod[enemy_p].sum())
    my_n = float(mine_p.sum())
    en_n = float(enemy_p.sum())

    own_idx = [k for k in range(nf) if f_mine[k]]
    en_idx = [k for k in range(nf) if not f_mine[k]]
    if len(own_idx) + len(en_idx) > max_fleets:
        own_idx.sort(key=lambda k: -f_ships[k])
        en_idx.sort(key=lambda k: -f_ships[k])
        n_own_keep = min(len(own_idx), max(max_fleets // 2, max_fleets - len(en_idx)))
        n_en_keep = min(len(en_idx), max_fleets - n_own_keep)
        pick = own_idx[:n_own_keep] + en_idx[:n_en_keep]
    else:
        pick = own_idx + en_idx
    f_cnt = len(pick)
    fleet_ids = [fl_id[k] for k in pick]

    tn = p_cnt + f_cnt
    tok = np.zeros((tn, GEN7_TOKEN_DIM), dtype=np.float32)
    coords = np.zeros((tn, 2), dtype=np.float32)
    ftgt = np.full(tn, -1, dtype=np.int32)
    sel_mask = np.zeros(tn, dtype=np.bool_)
    raw_ships = np.zeros(tn, dtype=np.float32)
    raw_x = np.zeros(tn, dtype=np.float32)
    raw_y = np.zeros(tn, dtype=np.float32)

    dx_p = px[:, None] - px[None, :]
    dy_p = py[:, None] - py[None, :]
    p_dist = np.sqrt(dx_p * dx_p + dy_p * dy_p)
    p_dist_no_self = p_dist.copy()
    np.fill_diagonal(p_dist_no_self, 1e9)

    dmy = p_dist_no_self[:, mine_p].min(axis=1) if np.any(mine_p) else np.full(p_cnt, diag, dtype=np.float64)
    den = p_dist_no_self[:, enemy_p].min(axis=1) if np.any(enemy_p) else np.full(p_cnt, diag, dtype=np.float64)

    ex_px = (width - px) if use_mx else px
    ex_py = (height - py) if use_my else py
    bal = np.where(mine_p, p_ships, -p_ships) + inc0 - inc1

    tok[:p_cnt, 0] = 1.0
    tok[:p_cnt, 2] = mine_p.astype(np.float32)
    tok[:p_cnt, 3] = enemy_p.astype(np.float32)
    tok[:p_cnt, 4] = neut_p.astype(np.float32)
    tok[:p_cnt, 5] = (ex_px / width).astype(np.float32)
    tok[:p_cnt, 6] = (ex_py / height).astype(np.float32)
    tok[:p_cnt, 7] = (p_prod / 100.0).astype(np.float32)
    tok[:p_cnt, 8] = (p_ships / 100.0).astype(np.float32)
    tok[:p_cnt, 9] = (np.log1p(np.maximum(0.0, p_ships)) / 5.0).astype(np.float32)
    tok[:p_cnt, 10] = (p_rad / 30.0).astype(np.float32)
    tok[:p_cnt, 11] = (inc0 / 100.0).astype(np.float32)
    tok[:p_cnt, 12] = (inc1 / 100.0).astype(np.float32)
    tok[:p_cnt, 13] = (np.minimum(eta0, 20.0) / 20.0).astype(np.float32)
    tok[:p_cnt, 14] = (np.minimum(eta1, 20.0) / 20.0).astype(np.float32)
    tok[:p_cnt, 15] = (bal / 100.0).astype(np.float32)
    tok[:p_cnt, 16] = (np.minimum(dmy, diag) / diag).astype(np.float32)
    tok[:p_cnt, 17] = (np.minimum(den, diag) / diag).astype(np.float32)
    tok[:p_cnt, 18:26] = (arr / 100.0).astype(np.float32)

    coords[:p_cnt, 0] = (ex_px / diag).astype(np.float32)
    coords[:p_cnt, 1] = (ex_py / diag).astype(np.float32)
    raw_ships[:p_cnt] = p_ships.astype(np.float32)
    raw_x[:p_cnt] = px.astype(np.float32)
    raw_y[:p_cnt] = py.astype(np.float32)
    sel_mask[:p_cnt] = mine_p & (p_ships >= 1.0 - 1e-9)

    p_own_sign = np.where(mine_p, 1.0, np.where(enemy_p, -1.0, 0.0)).astype(np.float32)

    own_fl_to_tgt = np.zeros(p_cnt, dtype=np.int32)
    if f_cnt > 0:
        pick_arr = np.array(pick, dtype=np.intp)
        pf_mine = f_mine[pick_arr]
        pf_tgt = f_tgt[pick_arr]
        pf_ships = f_ships[pick_arr]
        pf_x = f_x[pick_arr]
        pf_y = f_y[pick_arr]
        pf_eta = f_eta[pick_arr]
        pf_r = f_r[pick_arr]
        pf_e0 = f_e0[pick_arr]
        pf_e1 = f_e1[pick_arr]

        ex_fx = (width - pf_x) if use_mx else pf_x
        ex_fy = (height - pf_y) if use_my else pf_y
        tgt_sign = p_own_sign[pf_tgt]

        tok[p_cnt:, 1] = 1.0
        tok[p_cnt:, 2] = pf_mine.astype(np.float32)
        tok[p_cnt:, 3] = (~pf_mine).astype(np.float32)
        tok[p_cnt:, 5] = (ex_fx / width).astype(np.float32)
        tok[p_cnt:, 6] = (ex_fy / height).astype(np.float32)
        tok[p_cnt:, 8] = (pf_ships / 100.0).astype(np.float32)
        tok[p_cnt:, 9] = (np.log1p(np.maximum(0.0, pf_ships)) / 5.0).astype(np.float32)
        tok[p_cnt:, 10] = (pf_r / 30.0).astype(np.float32)
        tok[p_cnt:, 26] = (ex_px[pf_tgt] / width).astype(np.float32)
        tok[p_cnt:, 27] = (ex_py[pf_tgt] / height).astype(np.float32)
        tok[p_cnt:, 28] = (np.minimum(pf_eta, 20.0) / 20.0).astype(np.float32)
        tok[p_cnt:, 29] = tgt_sign
        tok[p_cnt:, 30] = (p_ships[pf_tgt] / 100.0).astype(np.float32)
        tok[p_cnt:, 31] = (p_prod[pf_tgt] / 100.0).astype(np.float32)
        tok[p_cnt:, 32] = (np.minimum(pf_e0, 20.0) / 20.0).astype(np.float32)
        tok[p_cnt:, 33] = (np.minimum(pf_e1, 20.0) / 20.0).astype(np.float32)

        coords[p_cnt:, 0] = (ex_fx / diag).astype(np.float32)
        coords[p_cnt:, 1] = (ex_fy / diag).astype(np.float32)
        ftgt[p_cnt:] = pf_tgt
        raw_ships[p_cnt:] = pf_ships.astype(np.float32)
        raw_x[p_cnt:] = pf_x.astype(np.float32)
        raw_y[p_cnt:] = pf_y.astype(np.float32)
        if allow_redir:
            sel_mask[p_cnt:] = pf_mine
            for ti_m in pf_tgt[pf_mine]:
                own_fl_to_tgt[int(ti_m)] += 1

        if _REACH_C_LIB is not None and p_cnt <= 64:
            reach_out = np.empty((f_cnt, 6), dtype=np.float32)
            pick_i32 = np.ascontiguousarray(pick_arr, dtype=np.int32)
            f_mine_u8 = np.ascontiguousarray(f_mine, dtype=np.uint8)
            _REACH_C_LIB.compute_gen6_fleet_reach_c(
                p_cnt,
                nf,
                f_cnt,
                float(speed),
                float(SHIP_RADIUS),
                float(GEN7_HOP_OVERHEAD),
                px.ctypes.data,
                py.ctypes.data,
                p_rad.ctypes.data,
                p_ships.ctypes.data,
                p_rel.ctypes.data,
                f_x.ctypes.data,
                f_y.ctypes.data,
                f_ships.ctypes.data,
                f_tgt.ctypes.data,
                f_mine_u8.ctypes.data,
                f_e0.ctypes.data,
                f_eta.ctypes.data,
                f_e1.ctypes.data,
                pick_i32.ctypes.data,
                reach_out.ctypes.data,
            )
            tok[p_cnt:, 34:40] = reach_out
        else:
            g_mat = np.maximum(0.0, p_dist - p_rad[:, None] - p_rad[None, :]) / speed
            np.fill_diagonal(g_mat, 0.0)
            dfx = px[None, :] - f_x[:, None]
            dfy = py[None, :] - f_y[:, None]
            f_gap = np.maximum(0.0, np.sqrt(dfx * dfx + dfy * dfy) - p_rad[None, :] - SHIP_RADIUS) / speed

            side_fleets = (np.flatnonzero(f_mine), np.flatnonzero(~f_mine))
            p_idx_all = np.arange(p_cnt)
            dij_cache: Dict[int, Tuple[Any, Any]] = {}

            for k_slot, f_idx in enumerate(pick):
                j = int(f_tgt[f_idx])
                cached = dij_cache.get(j)
                if cached is None:
                    hop_j = np.full(p_cnt, GEN7_HOP_OVERHEAD, dtype=np.float64)
                    hop_j[j] = 0.0
                    per_sd = []
                    for sd in (0, 1):
                        to_p, _ = _reach_dijkstra_gen7(p_cnt, g_mat, p_rel, p_ships, j, sd, True)
                        ta_p, ca_p = _reach_dijkstra_gen7(p_cnt, g_mat, p_rel, p_ships, j, sd, False)
                        src_p = np.flatnonzero((p_idx_all != j) & (p_rel == sd))
                        own_u = p_rel == sd
                        own_or_j = own_u | (p_idx_all == j)
                        ca_via_u = ca_p + np.where((p_idx_all != j) & (~own_u), p_ships, 0.0)
                        q_sd = side_fleets[sd]
                        if len(q_sd) > 0:
                            fg_sd = f_gap[q_sd]
                            to_q = (fg_sd[:, own_or_j] + (hop_j[own_or_j] + to_p[own_or_j])[None, :]).min(axis=1)
                            tt_mat = fg_sd + (hop_j + ta_p)[None, :]
                            best_u = np.argmin(tt_mat, axis=1)
                            ta_q = tt_mat[np.arange(len(q_sd)), best_u]
                            ca_q = ca_via_u[best_u]
                        else:
                            to_q = np.empty(0, dtype=np.float64)
                            ta_q = np.empty(0, dtype=np.float64)
                            ca_q = np.empty(0, dtype=np.float64)
                        per_sd.append((src_p, to_p, ta_p, ca_p, q_sd, to_q, ta_q, ca_q))
                    cached = (per_sd[0], per_sd[1])
                    dij_cache[j] = cached

                deadlines = np.array([f_e0[f_idx], f_eta[f_idx], f_e1[f_idx]], dtype=np.float64)
                for sd in (0, 1):
                    src_p, to_p, ta_p, ca_p, q_sd, to_q, ta_q, ca_q = cached[sd]
                    rv = _reach_add_vec(p_ships[src_p], to_p[src_p], ta_p[src_p], ca_p[src_p], deadlines)
                    if len(q_sd) > 0:
                        keep = q_sd != f_idx
                        if np.all(keep):
                            rv += _reach_add_vec(f_ships[q_sd], to_q, ta_q, ca_q, deadlines)
                        else:
                            rv += _reach_add_vec(f_ships[q_sd[keep]], to_q[keep], ta_q[keep], ca_q[keep], deadlines)
                    base_col = 34 + sd * 3
                    tok[p_cnt + k_slot, base_col : base_col + 3] = (rv / 100.0).astype(np.float32)

    n_sendable = int(sel_mask[:p_cnt].sum())
    n_redir = int(sel_mask[p_cnt:].sum()) if f_cnt > 0 else 0
    legal_targets = np.zeros(p_cnt, dtype=np.bool_)
    for j in range(p_cnt):
        other_p = n_sendable - (1 if sel_mask[j] else 0)
        other_f = n_redir - int(own_fl_to_tgt[j])
        legal_targets[j] = (other_p > 0) or (other_f > 0)

    glob = np.array(
        [
            min(1.0, match_t / max(1.0, float(sim.max_ticks) * float(sim.tick_dt))),
            1.0 if match_t < GEN7_OPENING_SWAP_T else 0.0,
            1.0 if allow_redir else 0.0,
            my_ships / 500.0,
            en_ships / 500.0,
            my_prod / 500.0,
            en_prod / 500.0,
            my_n / 26.0,
            en_n / 26.0,
            (my_ships + 1.0) / (my_ships + en_ships + 2.0),
            (my_prod + 1.0) / (my_prod + en_prod + 2.0),
            float(f_cnt) / float(max(1, max_fleets)),
        ],
        dtype=np.float32,
    )

    return EncodedGen7State(
        player=player,
        planet_ids=planet_ids,
        fleet_ids=fleet_ids,
        tok=tok,
        coords=coords,
        ftgt=ftgt,
        sel_mask=sel_mask,
        legal_targets=legal_targets,
        glob=glob,
        raw_ships=raw_ships,
        raw_x=raw_x,
        raw_y=raw_y,
        raw_p_rad=p_rad.astype(np.float32),
        raw_p_ships=p_ships.astype(np.float32),
        raw_p_own_sign=p_own_sign,
        map_diag=float(diag),
        fleet_speed=float(speed),
        allow_redirect=allow_redir,
    )


def compute_gen7_sel_extra(enc: EncodedGen7State, target_slot: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute target-conditioned pairwise source features ``(T, 8)`` and legal source mask ``(T,)``."""
    p_cnt = len(enc.planet_ids)
    tn = enc.tok.shape[0]
    ex = np.zeros((tn, GEN7_SEL_EXTRA_DIM), dtype=np.float32)
    legal = enc.sel_mask.copy()
    if target_slot < 0 or target_slot >= p_cnt:
        legal[:] = False
        return ex, legal

    legal[target_slot] = False
    if tn > p_cnt:
        legal[p_cnt:] &= enc.ftgt[p_cnt:] != target_slot

    tx = float(enc.raw_x[target_slot])
    ty = float(enc.raw_y[target_slot])
    tr = float(enc.raw_p_rad[target_slot])
    t_ships = float(enc.raw_p_ships[target_slot])
    t_sign = float(enc.raw_p_own_sign[target_slot])

    dx = enc.raw_x - tx
    dy = enc.raw_y - ty
    dist = np.sqrt(dx * dx + dy * dy)
    surf_dist = np.maximum(0.0, dist - tr - SHIP_RADIUS)
    eta = surf_dist / enc.fleet_speed

    is_fleet = np.zeros(tn, dtype=np.float32)
    is_fleet[p_cnt:] = 1.0
    eta_delta = np.zeros(tn, dtype=np.float32)
    cur_tgt_sign = np.zeros(tn, dtype=np.float32)
    if tn > p_cnt:
        cur_eta = enc.tok[p_cnt:, 28] * 20.0
        eta_delta[p_cnt:] = np.clip((cur_eta - eta[p_cnt:]) / 10.0, -2.0, 2.0)
        cur_tgt_sign[p_cnt:] = enc.raw_p_own_sign[enc.ftgt[p_cnt:]]

    ex[:, 0] = np.clip(dist / enc.map_diag, 0.0, 1.5)
    ex[:, 1] = np.clip(eta / 20.0, 0.0, 2.0)
    ex[:, 2] = is_fleet
    ex[:, 3] = eta_delta
    ex[:, 4] = np.clip(enc.raw_ships / 100.0, 0.0, 5.0)
    ex[:, 5] = np.clip(enc.raw_ships / (t_ships + 5.0), 0.0, 4.0)
    ex[:, 6] = cur_tgt_sign
    ex[:, 7] = t_sign
    return ex, legal


def compute_gen7_sel_extra_batch(
    target_slot: torch.Tensor,      # (B,) int64 in [0..max_p-1]
    raw_x: torch.Tensor,            # (B, T) float32
    raw_y: torch.Tensor,            # (B, T) float32
    raw_ships: torch.Tensor,        # (B, T) float32
    raw_p_rad: torch.Tensor,        # (B, max_p) float32
    raw_p_ships: torch.Tensor,      # (B, max_p) float32
    raw_p_own_sign: torch.Tensor,   # (B, max_p) float32
    ftgt: torch.Tensor,             # (B, T) int64 (-1 for planets/pad, 0..max_p-1 for fleets)
    sel_mask: torch.Tensor,         # (B, T) bool
    tok_cur_eta_norm: torch.Tensor, # (B, T) float32 (tok[:, :, 28])
    map_diag: torch.Tensor,         # (B,) float32
    fleet_speed: torch.Tensor,      # (B,) float32
    max_p: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU/CPU batch computation of ``(sel_extra (B, T, 8), legal_sel (B, T))``."""
    B, T = raw_x.shape
    dev = raw_x.device
    b_idx = torch.arange(B, device=dev)
    safe_t = target_slot.clamp(0, max_p - 1)
    valid_t = (target_slot >= 0) & (target_slot < max_p)

    tx = raw_x[b_idx, safe_t].unsqueeze(1)             # (B, 1)
    ty = raw_y[b_idx, safe_t].unsqueeze(1)             # (B, 1)
    tr = raw_p_rad[b_idx, safe_t].unsqueeze(1)         # (B, 1)
    t_ships = raw_p_ships[b_idx, safe_t].unsqueeze(1)  # (B, 1)
    t_sign = raw_p_own_sign[b_idx, safe_t].unsqueeze(1)

    dx = raw_x - tx
    dy = raw_y - ty
    dist = torch.sqrt((dx * dx + dy * dy).clamp(min=0.0))
    surf_dist = (dist - tr - float(SHIP_RADIUS)).clamp(min=0.0)
    eta = surf_dist / fleet_speed.unsqueeze(1).clamp(min=1e-3)

    is_fleet = torch.zeros((1, T), dtype=torch.float32, device=dev)
    if T > max_p:
        is_fleet[:, max_p:] = 1.0
    is_fleet_b = is_fleet.expand(B, T)

    cur_eta = tok_cur_eta_norm * 20.0
    eta_delta = torch.where(is_fleet_b > 0.5, ((cur_eta - eta) / 10.0).clamp(-2.0, 2.0), torch.zeros_like(eta))

    ftgt_safe = ftgt.clamp(0, max_p - 1)
    cur_tgt_sign = torch.gather(raw_p_own_sign, 1, ftgt_safe)
    cur_tgt_sign = torch.where((is_fleet_b > 0.5) & (ftgt >= 0), cur_tgt_sign, torch.zeros_like(cur_tgt_sign))

    ex = torch.stack(
        [
            (dist / map_diag.unsqueeze(1).clamp(min=1.0)).clamp(0.0, 1.5),
            (eta / 20.0).clamp(0.0, 2.0),
            is_fleet_b,
            eta_delta,
            (raw_ships / 100.0).clamp(0.0, 5.0),
            (raw_ships / (t_ships + 5.0)).clamp(0.0, 4.0),
            cur_tgt_sign,
            t_sign.expand(B, T),
        ],
        dim=-1,
    )

    legal = sel_mask.clone()
    legal[b_idx, safe_t] = False
    if T > max_p:
        legal[:, max_p:] = legal[:, max_p:] & (ftgt[:, max_p:] != safe_t.unsqueeze(1))
    legal = legal & valid_t.unsqueeze(1)
    return ex, legal


def margin_target_select(
    act_logits: torch.Tensor,
    legal_target_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply ``MarginTarget`` decoding: HOLD iff ``P(HOLD) >= 0.50``, else argmax legal planet.

    ``act_logits`` has shape ``(..., P+1)`` where slot ``0`` is HOLD and slots ``1..P`` are planets.
    Returns integer indices in ``[0..P]`` of shape ``(...,)``.
    """
    hold_logit = act_logits[..., 0]
    pl_logits = act_logits[..., 1:]
    if legal_target_mask is not None:
        pl_logits = pl_logits.masked_fill(~legal_target_mask, -1e9)
        any_legal = legal_target_mask.any(dim=-1)
    else:
        any_legal = torch.ones_like(hold_logit, dtype=torch.bool)

    best_p = pl_logits.argmax(dim=-1)
    diffs = (pl_logits.to(torch.float64) - hold_logit.to(torch.float64).unsqueeze(-1)).clamp(max=50.0)
    exp_d = torch.exp(diffs)
    if legal_target_mask is not None:
        exp_d = exp_d * legal_target_mask.to(torch.float64)
    z = exp_d.sum(dim=-1)
    choose_hold = (~any_legal) | (z <= 1.0)
    return torch.where(choose_hold, torch.zeros_like(best_p), best_p + 1)


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2)
        self.w_down = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class Gen7RelationalBlock(nn.Module):
    """Pre-Norm Transformer block using fused SDPA with additive spatial/relational biases."""

    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = _SwiGLU(d_model, dim_ff)
        self.drop_p = float(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H = self.n_heads
        Dh = self.head_dim

        xn = self.norm1(x)
        qkv = self.qkv(xn).view(B, T, 3, H, Dh)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        bias = attn_bias.to(q.dtype) if attn_bias.dtype != q.dtype else attn_bias
        ctx = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
            dropout_p=self.drop_p if (self.training and self.drop_p > 0.0) else 0.0,
        )
        out = self.out_proj(ctx.transpose(1, 2).reshape(B, T, D))
        if self.training and self.drop_p > 0.0:
            x = x + F.dropout(out, p=self.drop_p, training=True)
            x = x + F.dropout(self.ffn(self.norm2(x)), p=self.drop_p, training=True)
        else:
            x = x + out
            x = x + self.ffn(self.norm2(x))
        return x


class GalconGen7Transformer(nn.Module):
    """Gen 7 Relational Planet+Fleet Transformer with dedicated ``[CLS]`` token & unbiased heads."""

    def __init__(
        self,
        *,
        token_dim: int = GEN7_TOKEN_DIM,
        glob_dim: int = GEN7_GLOB_DIM,
        sel_extra_dim: int = GEN7_SEL_EXTRA_DIM,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dim_ff: int = 256,
        num_pct_buckets: int = GEN7_NUM_PCT_BUCKETS,
        num_val_queries: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.num_pct_buckets = int(num_pct_buckets)
        self.config: Dict[str, Any] = {
            "model_class": "GalconGen7Transformer",
            "token_dim": int(token_dim),
            "glob_dim": int(glob_dim),
            "sel_extra_dim": int(sel_extra_dim),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "dim_ff": int(dim_ff),
            "num_pct_buckets": int(num_pct_buckets),
            "num_val_queries": int(num_val_queries),
            "dropout": float(dropout),
        }

        self.tok_in = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.glob_in = nn.Sequential(
            nn.Linear(glob_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # Learned relational biases across (1 + P + F) x (1 + P + F)
        self.w_dist_slope = nn.Parameter(torch.linspace(0.5, 4.0, n_heads))
        self.w_rel_ft = nn.Parameter(torch.full((n_heads,), 1.0))
        self.w_rel_tf = nn.Parameter(torch.full((n_heads,), 1.0))
        self.w_rel_same_tgt = nn.Parameter(torch.full((n_heads,), 0.5))
        self.w_cls_to_ent = nn.Parameter(torch.zeros(n_heads))
        self.w_ent_to_cls = nn.Parameter(torch.zeros(n_heads))

        self.layers = nn.ModuleList(
            [Gen7RelationalBlock(d_model, n_heads, dim_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Head 1: Hold (from [CLS]) + Per-Planet Target logits
        self.hold_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.tgt_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        # Head 2: Target-conditioned send percent (20 buckets: 5%..100%)
        self.pct_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_pct_buckets),
        )

        # Head 3: Target-conditioned joint Planet + Fleet source selector (neutral -0.5 bias init)
        self.sel_own_proj = nn.Linear(d_model, d_model)
        self.sel_tgt_proj = nn.Linear(d_model, d_model, bias=False)
        self.sel_prod_proj = nn.Linear(d_model, d_model, bias=False)
        self.sel_ex_proj = nn.Linear(sel_extra_dim, d_model, bias=False)
        self.sel_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.constant_(self.sel_head[-1].bias, -0.5)

        # Head 4: Multi-Query Attention Pooling + [CLS] -> 3-Class WDL Value Head
        self.val_queries = nn.Parameter(torch.randn(num_val_queries, d_model) * 0.04)
        self.val_key = nn.Linear(d_model, d_model, bias=False)
        self.val_val = nn.Linear(d_model, d_model, bias=False)
        self.val_wdl_head = nn.Sequential(
            nn.Linear((num_val_queries + 1) * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 3),
        )

        # Training-only KataGo auxiliary foresight heads (+3s / +7s / +12s; stripped at inference)
        self.aux_own_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, len(GEN7_AUX_HORIZONS) * 3),
        )
        self.aux_prod_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, len(GEN7_AUX_HORIZONS)),
        )
        nn.init.normal_(self.aux_own_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.aux_own_head[-1].bias)
        nn.init.normal_(self.aux_prod_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.aux_prod_head[-1].bias)

    def _build_attn_bias(self, coords: torch.Tensor, ftgt: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        """Build ``(B, H, 1+T, 1+T)`` attention bias with zero spatial decay on ``[CLS]`` (index 0)."""
        B, T, _ = coords.shape
        H = self.n_heads
        dev = coords.device
        dtype = coords.dtype

        diff = coords.unsqueeze(2) - coords.unsqueeze(1)  # (B, T, T, 2)
        dist = torch.sqrt((diff * diff).sum(dim=-1).clamp(min=1e-12))
        slopes = F.softplus(self.w_dist_slope).to(dtype).view(1, H, 1, 1)
        ent_bias = -slopes * dist.unsqueeze(1)  # (B, H, T, T)

        idx = torch.arange(T, device=dev).view(1, 1, T)
        ft_i = ftgt.unsqueeze(2)
        ft_j = ftgt.unsqueeze(1)
        is_ft = (ft_i == idx) & (ft_i >= 0)
        is_tf = is_ft.transpose(1, 2)
        eye = torch.eye(T, dtype=torch.bool, device=dev).unsqueeze(0)
        same_tgt = (ft_i >= 0) & (ft_i == ft_j) & (~eye)

        ent_bias = (
            ent_bias
            + self.w_rel_ft.to(dtype).view(1, H, 1, 1) * is_ft.unsqueeze(1).to(dtype)
            + self.w_rel_tf.to(dtype).view(1, H, 1, 1) * is_tf.unsqueeze(1).to(dtype)
            + self.w_rel_same_tgt.to(dtype).view(1, H, 1, 1) * same_tgt.unsqueeze(1).to(dtype)
        )

        # Assemble (B, H, 1+T, 1+T) with [CLS] at index 0
        full_bias = ent_bias.new_zeros((B, H, T + 1, T + 1))
        full_bias[:, :, 1:, 1:] = ent_bias
        full_bias[:, :, 0, 1:] = self.w_cls_to_ent.to(dtype).view(1, H, 1)
        full_bias[:, :, 1:, 0] = self.w_ent_to_cls.to(dtype).view(1, H, 1)

        # Pre-mask padded entity keys (index 0 [CLS] is always valid, so no row is ever all-masked)
        if not (tok_mask.device.type == "cpu" and bool(tok_mask.all())):
            mask_val = -1e4 if dtype == torch.float16 else -1e9
            pad_ent = ~tok_mask  # (B, T)
            full_bias[:, :, :, 1:] = full_bias[:, :, :, 1:].masked_fill(pad_ent[:, None, None, :], mask_val)
        return full_bias

    def encode(
        self,
        tok: torch.Tensor,
        coords: torch.Tensor,
        ftgt: torch.Tensor,
        glob: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode ``[CLS] + planets + fleets`` -> ``(h_cls (B, D), h_ent (B, T, D))``."""
        cls_emb = self.glob_in(glob).unsqueeze(1) + self.cls_token  # (B, 1, D)
        ent_emb = self.tok_in(tok)  # (B, T, D)
        x = torch.cat([cls_emb, ent_emb], dim=1)  # (B, 1+T, D)
        attn_bias = self._build_attn_bias(coords, ftgt, tok_mask)
        for layer in self.layers:
            x = layer(x, attn_bias)
        x = self.final_norm(x)
        return x[:, 0], x[:, 1:]

    def decode_target_only(
        self,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        planet_mask: torch.Tensor,
        *,
        legal_target_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute ``action_logits (B, P+1)`` (slot 0 = HOLD, slots 1..P = target planets)."""
        P = planet_mask.shape[1]
        hold_logit = self.hold_head(h_cls)  # (B, 1)
        tgt_logits = self.tgt_head(h_ent[:, :P]).squeeze(-1)  # (B, P)
        eff_mask = planet_mask if legal_target_mask is None else (planet_mask & legal_target_mask)
        if not (eff_mask.device.type == "cpu" and bool(eff_mask.all())):
            tgt_logits = tgt_logits.masked_fill(~eff_mask, -1e9)
        return torch.cat([hold_logit, tgt_logits], dim=-1)

    def decode_wdl_logits(
        self,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 3-class WDL logits ``(B, 3)`` via Multi-Query Attention over entities + ``[CLS]``."""
        B, _, D = h_ent.shape
        k = self.val_key(h_ent)
        v = self.val_val(h_ent)
        q_logits = torch.einsum("qd,btd->bqt", self.val_queries, k) * (D ** -0.5)
        if not (tok_mask.device.type == "cpu" and bool(tok_mask.all())):
            q_logits = q_logits.masked_fill(~tok_mask.unsqueeze(1), -1e9)
        q_pool = torch.matmul(F.softmax(q_logits, dim=-1), v).reshape(B, -1)
        return self.val_wdl_head(torch.cat([q_pool, h_cls], dim=-1))

    def decode_value_only(
        self,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        tok_mask: torch.Tensor,
        *,
        wdl_temp: float = 1.0,
    ) -> torch.Tensor:
        wdl_logits = self.decode_wdl_logits(h_cls, h_ent, tok_mask)
        if wdl_temp != 1.0:
            wdl_logits = wdl_logits / float(wdl_temp)
        wdl_p = F.softmax(wdl_logits.float(), dim=-1)
        return (wdl_p[:, 2] - wdl_p[:, 0]).clamp(-1.0, 1.0)

    def decode_target_and_value(
        self,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        tok_mask: torch.Tensor,
        planet_mask: torch.Tensor,
        *,
        legal_target_mask: Optional[torch.Tensor] = None,
        detach_val_input: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        act_logits = self.decode_target_only(h_cls, h_ent, planet_mask, legal_target_mask=legal_target_mask)
        hc = h_cls.detach() if detach_val_input else h_cls
        he = h_ent.detach() if detach_val_input else h_ent
        wdl_logits = self.decode_wdl_logits(hc, he, tok_mask)
        wdl_p = F.softmax(wdl_logits.float(), dim=-1)
        value = (wdl_p[:, 2] - wdl_p[:, 0]).clamp(-1.0, 1.0)
        return act_logits, wdl_logits, value

    def decode_pct_and_sources(
        self,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        target_slot: torch.Tensor,
        sel_extra: torch.Tensor,
        legal_sel: torch.Tensor,
        *,
        h_own: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Given target planet slot ``(B,)`` in ``[0..P-1]``, return ``(pct_logits (B, 20), sel_logits (B, T))``."""
        B, T, _ = h_ent.shape
        safe_slot = target_slot.clamp(0, T - 1)
        h_tgt = h_ent[torch.arange(B, device=h_ent.device), safe_slot]  # (B, D)
        pct_logits = self.pct_head(torch.cat([h_tgt, h_cls], dim=-1))

        own_proj = h_own if h_own is not None else self.sel_own_proj(h_ent)
        pair = (
            own_proj
            + self.sel_tgt_proj(h_tgt).unsqueeze(1)
            + self.sel_prod_proj(h_ent * h_tgt.unsqueeze(1))
            + self.sel_ex_proj(sel_extra)
        )
        sel_logits = self.sel_head(pair).squeeze(-1)
        sel_logits = sel_logits.masked_fill(~legal_sel, -20.0)
        return pct_logits, sel_logits

    def decode_aux(
        self,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        max_p: int,
        *,
        detach_trunk: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Training-only KataGo foresight heads -> ``(own_logits (B, P, H, 3), prod_logits (B, H))``."""
        hp = h_ent[:, :max_p]
        hc = h_cls
        if detach_trunk:
            hp = hp.detach()
            hc = hc.detach()
        n_h = len(GEN7_AUX_HORIZONS)
        own_logits = self.aux_own_head(hp).view(hp.shape[0], hp.shape[1], n_h, 3)
        prod_logits = self.aux_prod_head(hc)
        return own_logits, prod_logits


def _is_aux_key(key: str) -> bool:
    return key.startswith("aux_own_head.") or key.startswith("aux_prod_head.")


def load_gen7_state_dict(model: GalconGen7Transformer, state_dict: Dict[str, torch.Tensor]) -> bool:
    """Load Gen 7 weights strictly on core keys while tolerating absent/extra training-only aux keys.

    Returns True if all auxiliary head keys were loaded from ``state_dict``, False if aux heads
    remain freshly initialized (e.g. warm-starting from an inference checkpoint).
    """
    res = model.load_state_dict(state_dict, strict=False)
    bad_missing = [k for k in res.missing_keys if not _is_aux_key(k)]
    bad_unexpected = [k for k in res.unexpected_keys if not _is_aux_key(k)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Gen 7 state_dict mismatch: missing={bad_missing[:8]} unexpected={bad_unexpected[:8]}"
        )
    return len(res.missing_keys) == 0


def build_galcon_gen7_transformer(
    *,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 3,
    dim_ff: int = 256,
    dropout: float = 0.0,
) -> GalconGen7Transformer:
    return GalconGen7Transformer(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dim_ff=dim_ff,
        dropout=dropout,
    )


def save_gen7_checkpoint(
    path: str | Path,
    main_model: GalconGen7Transformer,
    *,
    opening_model: Optional[GalconGen7Transformer] = None,
    noredir_model: Optional[GalconGen7Transformer] = None,
    opening_swap_t: float = GEN7_OPENING_SWAP_T,
    meta: Optional[Dict[str, Any]] = None,
    fp16: bool = False,
    include_aux: bool = False,
) -> Path:
    def _pack_sd(m: GalconGen7Transformer) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in m.state_dict().items():
            if not include_aux and _is_aux_key(k):
                continue
            t = v.detach().cpu()
            if fp16 and t.is_floating_point():
                t = t.half()
            out[k] = t
        return out

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": "galcon_gen7_v1",
        "model_config": dict(main_model.config),
        "model_state_dict": _pack_sd(main_model),
        "opening_swap_t": float(opening_swap_t),
        "meta": dict(meta or {}),
    }
    if opening_model is not None:
        payload["opening_model_config"] = dict(opening_model.config)
        payload["opening_state_dict"] = _pack_sd(opening_model)
    if noredir_model is not None:
        payload["noredir_model_config"] = dict(noredir_model.config)
        payload["noredir_state_dict"] = _pack_sd(noredir_model)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    torch.save(payload, str(tmp))
    tmp.replace(p)
    return p


def is_gen7_checkpoint(path: str | Path) -> bool:
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        return isinstance(ck, dict) and str(ck.get("format", "")).startswith("galcon_gen7")
    except Exception:
        return False


def load_gen7_bundle(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Tuple[
    GalconGen7Transformer,
    Optional[GalconGen7Transformer],
    Optional[GalconGen7Transformer],
    float,
    Dict[str, Any],
]:
    """Load ``(main_model, opening_model, noredir_model, opening_swap_t, meta)`` from a Gen 7 checkpoint."""
    ck = torch.load(str(path), map_location=device, weights_only=False)
    cfg = dict(ck["model_config"])
    cfg.pop("model_class", None)
    main_model = GalconGen7Transformer(**cfg).to(device)
    load_gen7_state_dict(main_model, ck["model_state_dict"])
    main_model.eval()

    opening_model: Optional[GalconGen7Transformer] = None
    if ck.get("opening_state_dict") is not None:
        ocfg = dict(ck.get("opening_model_config", ck["model_config"]))
        ocfg.pop("model_class", None)
        opening_model = GalconGen7Transformer(**ocfg).to(device)
        load_gen7_state_dict(opening_model, ck["opening_state_dict"])
        opening_model.eval()

    noredir_model: Optional[GalconGen7Transformer] = None
    if ck.get("noredir_state_dict") is not None:
        ncfg = dict(ck.get("noredir_model_config", ck["model_config"]))
        ncfg.pop("model_class", None)
        noredir_model = GalconGen7Transformer(**ncfg).to(device)
        load_gen7_state_dict(noredir_model, ck["noredir_state_dict"])
        noredir_model.eval()

    swap_t = float(ck.get("opening_swap_t", GEN7_OPENING_SWAP_T))
    return main_model, opening_model, noredir_model, swap_t, dict(ck.get("meta", {}))


def decode_gen7_orders(
    sim: GalconSim,
    enc: EncodedGen7State,
    target_slot: int,
    pct_bucket: int,
    sel_bits: np.ndarray,
) -> List[Order]:
    """Convert ``(target_slot, pct_bucket, sel_bits)`` into ``SendOrder`` and ``RedirOrder`` objects."""
    p_cnt = len(enc.planet_ids)
    if target_slot < 0 or target_slot >= p_cnt:
        return []
    dst_id = enc.planet_ids[target_slot]
    pct = max(5, min(100, (int(pct_bucket) + 1) * 5))
    orders: List[Order] = []
    for i in range(p_cnt):
        if i == target_slot or not sel_bits[i]:
            continue
        pid = enc.planet_ids[i]
        p = sim.planets.get(pid)
        if p is not None and p.owner == enc.player and math.floor(p.ships * pct / 100.0 + 0.5) >= 1:
            orders.append(SendOrder(src_id=pid, dst_id=dst_id, percent=pct))
    if sim.allow_redirect:
        for k, fid in enumerate(enc.fleet_ids):
            if not sel_bits[p_cnt + k]:
                continue
            fl = sim.fleets.get(fid)
            if fl is not None and fl.owner == enc.player and fl.target != dst_id:
                orders.append(RedirOrder(fleet_id=fid, dst_id=dst_id))
    return orders


class GalconGen7Agent:
    """Fast pure-neural CPU/GPU inference agent for ``GalconGen7Transformer`` with ``MarginTarget``."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        *,
        main_model: Optional[GalconGen7Transformer] = None,
        opening_model: Optional[GalconGen7Transformer] = None,
        noredir_model: Optional[GalconGen7Transformer] = None,
        opening_swap_t: float = GEN7_OPENING_SWAP_T,
        hold_bias: float = GEN7_DEFAULT_HOLD_BIAS,
        sel_threshold: float = GEN7_DEFAULT_SEL_THRESHOLD,
        redir_threshold: float = GEN7_DEFAULT_REDIR_THRESHOLD,
        margin_hold: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.hold_bias = float(hold_bias)
        self.sel_threshold = float(sel_threshold)
        self.redir_threshold = float(redir_threshold)
        self.margin_hold = bool(margin_hold)
        self._mirror_cache: Dict[Tuple[object, ...], Tuple[bool, bool]] = {}

        if main_model is not None:
            self.main_model = main_model.to(self.device).eval()
            self.opening_model = opening_model.to(self.device).eval() if opening_model is not None else None
            self.noredir_model = noredir_model.to(self.device).eval() if noredir_model is not None else None
            self.opening_swap_t = float(opening_swap_t)
        elif checkpoint_path is not None:
            self.main_model, self.opening_model, self.noredir_model, self.opening_swap_t, _ = load_gen7_bundle(
                checkpoint_path, device=self.device
            )
        else:
            raise ValueError("Provide either checkpoint_path or main_model")

    def reset(self) -> None:
        self._mirror_cache.clear()

    def _get_mirror(self, sim: GalconSim, player: int) -> Tuple[bool, bool]:
        """Latch ego-centric ``(mirror_x, mirror_y)`` per immutable map geometry + player."""
        pids = sorted(sim.planets.keys())
        if pids:
            p0 = sim.planets[pids[0]]
            p1 = sim.planets[pids[1]] if len(pids) > 1 else p0
            pl = sim.planets[pids[-1]]
            geom_key: Tuple[object, ...] = (
                round(float(sim.width), 2),
                round(float(sim.height), 2),
                len(pids),
                int(p0.id),
                round(float(p0.x), 2),
                round(float(p0.y), 2),
                int(p1.id),
                round(float(p1.x), 2),
                round(float(p1.y), 2),
                int(pl.id),
                round(float(pl.x), 2),
                round(float(pl.y), 2),
                int(player),
            )
        else:
            geom_key = (id(sim), int(player))

        if int(sim.tick) == 0 or geom_key not in self._mirror_cache:
            w = float(sim.width)
            h = float(sim.height)
            best_prod = -1.0
            bx, by = 0.0, 0.0
            for pid in pids:
                p = sim.planets[pid]
                if p.owner == player and p.production > best_prod:
                    best_prod = float(p.production)
                    bx, by = float(p.x), float(p.y)
            mx, my = (bx > w * 0.5, by > h * 0.5)
            self._mirror_cache[geom_key] = (mx, my)
            if len(self._mirror_cache) > 64:
                self._mirror_cache = {geom_key: (mx, my)}
        return self._mirror_cache[geom_key]

    def active_model(self, sim: GalconSim) -> GalconGen7Transformer:
        if not sim.allow_redirect and self.noredir_model is not None:
            return self.noredir_model
        match_t = float(sim.tick) * float(sim.tick_dt)
        if self.opening_model is not None and match_t < self.opening_swap_t:
            return self.opening_model
        return self.main_model

    def _decode_target_orders(
        self,
        sim: GalconSim,
        enc: EncodedGen7State,
        model: GalconGen7Transformer,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        target_slot: int,
        *,
        h_own: Optional[torch.Tensor] = None,
    ) -> List[Order]:
        p_cnt = len(enc.planet_ids)
        tn = enc.tok.shape[0]
        sel_ex, legal_sel = compute_gen7_sel_extra(enc, target_slot)
        if not np.any(legal_sel):
            return []
        pct_logits, sel_logits = model.decode_pct_and_sources(
            h_cls,
            h_ent,
            torch.tensor([target_slot], dtype=torch.long, device=self.device),
            torch.from_numpy(sel_ex).unsqueeze(0).to(self.device),
            torch.from_numpy(legal_sel).unsqueeze(0).to(self.device),
            h_own=h_own,
        )
        pct_bucket = int(torch.argmax(pct_logits[0]).item())
        sel_logits_np = sel_logits[0].cpu().numpy()
        sel_probs = torch.sigmoid(sel_logits[0]).cpu().numpy()
        thr = np.full(tn, self.sel_threshold, dtype=np.float32)
        if sim.allow_redirect and tn > p_cnt:
            thr[p_cnt:] = self.redir_threshold
        # Guaranteed primary source (matches Primary Categorical + Secondary Bernoulli PPO factorization
        # and eliminates phantom-hold / tick-0 greedy deadlocks).
        sel_bits = legal_sel & (sel_probs >= thr)
        masked_logits = np.where(legal_sel, sel_logits_np, -1e9)
        primary_i = int(np.argmax(masked_logits))
        sel_bits[primary_i] = True
        return decode_gen7_orders(sim, enc, target_slot, pct_bucket, sel_bits)

    @torch.inference_mode()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if not any(p.owner == player for p in sim.planets.values()) and not any(
            fl.owner == player for fl in sim.fleets.values()
        ):
            return []
        mx, my = self._get_mirror(sim, player)
        enc = extract_gen7_state(sim, player, mirror_x=mx, mirror_y=my)
        p_cnt = len(enc.planet_ids)
        tn = enc.tok.shape[0]
        if p_cnt == 0 or not np.any(enc.legal_targets):
            return []

        model = self.active_model(sim)
        tok_t = torch.from_numpy(enc.tok).unsqueeze(0).to(self.device)
        coords_t = torch.from_numpy(enc.coords).unsqueeze(0).to(self.device)
        ftgt_t = torch.from_numpy(enc.ftgt.astype(np.int64)).unsqueeze(0).to(self.device)
        glob_t = torch.from_numpy(enc.glob).unsqueeze(0).to(self.device)
        tok_mask = torch.ones((1, tn), dtype=torch.bool, device=self.device)
        p_mask = torch.ones((1, p_cnt), dtype=torch.bool, device=self.device)
        lt_mask = torch.from_numpy(enc.legal_targets).unsqueeze(0).to(self.device)

        h_cls, h_ent = model.encode(tok_t, coords_t, ftgt_t, glob_t, tok_mask)
        act_logits = model.decode_target_only(h_cls, h_ent, p_mask, legal_target_mask=lt_mask)
        if self.hold_bias != 0.0:
            act_logits = act_logits.clone()
            act_logits[0, 0] += self.hold_bias

        if self.margin_hold:
            act_idx = int(margin_target_select(act_logits, lt_mask)[0].item())
        else:
            act_idx = int(torch.argmax(act_logits[0]).item())
        if act_idx == 0:
            return []
        return self._decode_target_orders(sim, enc, model, h_cls, h_ent, act_idx - 1)


class GalconGen7SearchAgent(GalconGen7Agent):
    """Lightweight value-guided top-K 1-ply C++ lookahead search wrapper over ``GalconGen7Transformer``."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        *,
        main_model: Optional[GalconGen7Transformer] = None,
        opening_model: Optional[GalconGen7Transformer] = None,
        noredir_model: Optional[GalconGen7Transformer] = None,
        opening_swap_t: float = GEN7_OPENING_SWAP_T,
        hold_bias: float = GEN7_DEFAULT_HOLD_BIAS,
        sel_threshold: float = GEN7_DEFAULT_SEL_THRESHOLD,
        redir_threshold: float = GEN7_DEFAULT_REDIR_THRESHOLD,
        margin_hold: bool = True,
        search_start_t: float = 2.0,
        top_k: int = 4,
        max_candidates: int = 6,
        rollout_horizon: int = 10,
        heur_horizon: int = 24,
        val_weight: float = 0.85,
        val_weight_open: float = 0.55,
        wdl_temp: float = 1.0,
        prior_weight: float = 0.04,
        multi_target_prior_penalty: float = 0.10,
        enable_opp_reply: bool = True,
        enable_multi_target: bool = True,
        enable_t1_variant: bool = True,
        enable_tactical_cands: bool = True,
        conf_skip_prob: float = 0.95,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(
            checkpoint_path=checkpoint_path,
            main_model=main_model,
            opening_model=opening_model,
            noredir_model=noredir_model,
            opening_swap_t=opening_swap_t,
            hold_bias=hold_bias,
            sel_threshold=sel_threshold,
            redir_threshold=redir_threshold,
            margin_hold=margin_hold,
            device=device,
        )
        self.search_start_t = float(search_start_t)
        self.top_k = max(2, int(top_k))
        self.max_candidates = max(2, int(max_candidates))
        self.rollout_horizon = max(2, int(rollout_horizon))
        self.heur_horizon = max(4, int(heur_horizon))
        self.val_weight = float(val_weight)
        self.val_weight_open = float(val_weight_open)
        self.wdl_temp = max(0.25, float(wdl_temp))
        self.prior_weight = float(prior_weight)
        self.multi_target_prior_penalty = float(multi_target_prior_penalty)
        self.enable_opp_reply = bool(enable_opp_reply)
        self.enable_multi_target = bool(enable_multi_target)
        self.enable_t1_variant = bool(enable_t1_variant)
        self.enable_tactical_cands = bool(enable_tactical_cands)
        self.conf_skip_prob = float(conf_skip_prob)

    def _value_model(self, sim: GalconSim) -> GalconGen7Transformer:
        if not sim.allow_redirect and self.noredir_model is not None:
            return self.noredir_model
        return self.main_model

    def _pack_batch_encs(
        self,
        encs: Sequence[EncodedGen7State],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(encs)
        max_p = max(len(e.planet_ids) for e in encs)
        max_f = max(len(e.fleet_ids) for e in encs)
        max_t = max_p + max_f
        tok = np.zeros((B, max_t, GEN7_TOKEN_DIM), dtype=np.float32)
        coords = np.zeros((B, max_t, 2), dtype=np.float32)
        ftgt = np.full((B, max_t), -1, dtype=np.int64)
        tok_mask = np.zeros((B, max_t), dtype=np.bool_)
        p_mask = np.zeros((B, max_p), dtype=np.bool_)
        lt_mask = np.zeros((B, max_p), dtype=np.bool_)
        glob = np.empty((B, GEN7_GLOB_DIM), dtype=np.float32)
        for i, e in enumerate(encs):
            pc = len(e.planet_ids)
            fc = len(e.fleet_ids)
            tok[i, :pc] = e.tok[:pc]
            coords[i, :pc] = e.coords[:pc]
            tok_mask[i, :pc] = True
            p_mask[i, :pc] = True
            lt_mask[i, :pc] = e.legal_targets
            if fc > 0:
                tok[i, max_p : max_p + fc] = e.tok[pc : pc + fc]
                coords[i, max_p : max_p + fc] = e.coords[pc : pc + fc]
                ftgt[i, max_p : max_p + fc] = e.ftgt[pc : pc + fc]
                tok_mask[i, max_p : max_p + fc] = True
            glob[i] = e.glob
        return (
            torch.from_numpy(tok).to(self.device),
            torch.from_numpy(coords).to(self.device),
            torch.from_numpy(ftgt).to(self.device),
            torch.from_numpy(glob).to(self.device),
            torch.from_numpy(tok_mask).to(self.device),
            torch.from_numpy(p_mask).to(self.device),
            torch.from_numpy(lt_mask).to(self.device),
        )

    @torch.inference_mode()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if float(sim.tick) * float(sim.tick_dt) < self.search_start_t:
            return super().act(sim, player)
        if not any(p.owner == player for p in sim.planets.values()) and not any(
            fl.owner == player for fl in sim.fleets.values()
        ):
            return []
        mx, my = self._get_mirror(sim, player)
        enc = extract_gen7_state(sim, player, mirror_x=mx, mirror_y=my)
        p_cnt = len(enc.planet_ids)
        if p_cnt == 0 or not np.any(enc.legal_targets):
            return []

        model = self.active_model(sim)
        opp_player = 2 if player == 1 else 1
        use_opp = self.enable_opp_reply and any(p.owner == opp_player for p in sim.planets.values())
        opp_enc: Optional[EncodedGen7State] = None
        if use_opp:
            omx, omy = self._get_mirror(sim, opp_player)
            opp_enc = extract_gen7_state(sim, opp_player, mirror_x=omx, mirror_y=omy)
            if not np.any(opp_enc.legal_targets):
                opp_enc = None
                use_opp = False

        encs_root = [enc, opp_enc] if (use_opp and opp_enc is not None) else [enc]
        tok_t, coords_t, ftgt_t, glob_t, tmask_t, pmask_t, ltmask_t = self._pack_batch_encs(encs_root)
        h_cls_all, h_ent_all = model.encode(tok_t, coords_t, ftgt_t, glob_t, tmask_t)
        act_all = model.decode_target_only(h_cls_all, h_ent_all, pmask_t, legal_target_mask=ltmask_t)

        # Unpack compact (1, p_cnt + f_cnt, D) entity slices matching enc / opp_enc
        max_p = pmask_t.shape[1]
        my_fc = len(enc.fleet_ids)
        h_my_cls = h_cls_all[0:1]
        h_my_ent = (
            torch.cat([h_ent_all[0:1, :p_cnt], h_ent_all[0:1, max_p : max_p + my_fc]], dim=1)
            if my_fc > 0
            else h_ent_all[0:1, :p_cnt]
        )
        my_logits = act_all[0, : p_cnt + 1].clone()
        if self.hold_bias != 0.0:
            my_logits[0] += self.hold_bias

        log_probs = F.log_softmax(my_logits, dim=-1)
        probs = log_probs.exp()
        top_vals, top_idxs = torch.topk(my_logits, k=min(self.top_k + 1, int(my_logits.shape[0])))
        top1_idx = int(top_idxs[0].item())
        if self.conf_skip_prob < 1.0 and float(probs[top1_idx].item()) >= self.conf_skip_prob:
            if top1_idx == 0:
                return []
            fast_orders = self._decode_target_orders(sim, enc, model, h_my_cls, h_my_ent, top1_idx - 1)
            if fast_orders:
                return fast_orders

        opp_orders: List[Order] = []
        if use_opp and opp_enc is not None:
            opp_pc = len(opp_enc.planet_ids)
            opp_fc = len(opp_enc.fleet_ids)
            h_opp_cls = h_cls_all[1:2]
            h_opp_ent = (
                torch.cat([h_ent_all[1:2, :opp_pc], h_ent_all[1:2, max_p : max_p + opp_fc]], dim=1)
                if opp_fc > 0
                else h_ent_all[1:2, :opp_pc]
            )
            opp_logits = act_all[1, : opp_pc + 1].clone()
            if self.hold_bias != 0.0:
                opp_logits[0] += self.hold_bias
            opp_lt = ltmask_t[1, :opp_pc]
            o_idx = int(
                margin_target_select(opp_logits.unsqueeze(0), opp_lt.unsqueeze(0))[0].item()
                if self.margin_hold
                else torch.argmax(opp_logits).item()
            )
            if o_idx > 0:
                opp_orders = self._decode_target_orders(sim, opp_enc, model, h_opp_cls, h_opp_ent, o_idx - 1)

        cands_by_key: Dict[Tuple[Tuple[int, int, int, int], ...], Tuple[List[Order], float]] = {}

        def _add_cand(orders: List[Order], lp: float) -> None:
            key = _orders_canonical_key(orders)
            prev = cands_by_key.get(key)
            if prev is None or lp > prev[1]:
                cands_by_key[key] = (orders, lp)

        hold_lp = float(log_probs[0].item())
        _add_cand([], hold_lp)

        h_my_own = model.sel_own_proj(h_my_ent)
        non_hold_decoded: List[Tuple[int, List[Order], float]] = []
        for rank in range(len(top_idxs)):
            a_idx = int(top_idxs[rank].item())
            lp = float(log_probs[a_idx].item())
            if a_idx == 0:
                _add_cand([], lp)
                continue
            orders = self._decode_target_orders(sim, enc, model, h_my_cls, h_my_ent, a_idx - 1, h_own=h_my_own)
            if orders:
                _add_cand(orders, lp)
                non_hold_decoded.append((a_idx - 1, orders, lp))
            if len(non_hold_decoded) >= self.top_k:
                break

        if self.enable_multi_target and len(non_hold_decoded) >= 2:
            _, o1, lp1 = non_hold_decoded[0]
            _, o2, lp2 = non_hold_decoded[1]
            comp = _combine_disjoint_orders(o1, o2)
            if len(comp) > len(o1):
                _add_cand(comp, max(lp1, lp2) - self.multi_target_prior_penalty)

        if self.enable_t1_variant and len(non_hold_decoded) >= 1:
            _, o1, lp1 = non_hold_decoded[0]
            var = _make_t1_tactical_variant(sim, o1, player=player)
            if var:
                _add_cand(var, lp1 - 0.15)

        if self.enable_tactical_cands:
            top_lp = float(log_probs[top1_idx].item())
            for tact_orders in _make_tactical_candidates(sim, player):
                _add_cand(tact_orders, top_lp - 0.30)

        ordered = sorted(cands_by_key.values(), key=lambda kv: -kv[1])
        if len(ordered) > self.max_candidates:
            kept = ordered[: self.max_candidates]
            if not any(len(o) == 0 for o, _ in kept):
                kept[-1] = ([], hold_lp)
            ordered = kept

        if len(ordered) <= 1:
            return ordered[0][0] if ordered else []

        from galcon.fast_sim_cpp import FastGalconCppSim

        leaf_encs: List[EncodedGen7State] = []
        leaf_heur: List[float] = []
        leaf_cand_idx: List[int] = []
        terminal_scores: Dict[int, float] = {}

        if FastGalconCppSim.can_represent(sim):
            root_cpp = FastGalconCppSim.from_sim(sim)
            work_cpp = root_cpp.clone()
            try:
                for ci, (cand_orders, _) in enumerate(ordered):
                    work_cpp.copy_from(root_cpp)
                    work_cpp.step({player: cand_orders, opp_player: opp_orders})
                    if self.rollout_horizon > 1:
                        work_cpp.step_n_ticks(self.rollout_horizon - 1)
                    meta = work_cpp._read_meta()
                    done = bool(meta[1])
                    winner = int(meta[2])
                    if done:
                        terminal_scores[ci] = 2.0 if winner == player else (0.0 if winner == 0 else -2.0)
                    else:
                        h_sc = work_cpp.evaluate_heuristic(player, horizon=self.heur_horizon)
                        leaf_sim = work_cpp.to_summary_sim()
                        leaf_encs.append(extract_gen7_state(leaf_sim, player, mirror_x=mx, mirror_y=my))
                        leaf_heur.append(h_sc)
                        leaf_cand_idx.append(ci)
            finally:
                work_cpp.close()
                root_cpp.close()
        else:
            for ci, (cand_orders, _) in enumerate(ordered):
                wsim = sim.clone()
                wsim.step({player: cand_orders, opp_player: opp_orders})
                for _ in range(self.rollout_horizon - 1):
                    if wsim.done or wsim.tick >= wsim.max_ticks:
                        break
                    wsim.step({})
                if wsim.done:
                    w = wsim.winner()
                    terminal_scores[ci] = 2.0 if w == player else (0.0 if w == 0 else -2.0)
                else:
                    leaf_encs.append(extract_gen7_state(wsim, player, mirror_x=mx, mirror_y=my))
                    leaf_heur.append(_py_heuristic_fallback(wsim, player))
                    leaf_cand_idx.append(ci)

        val_by_ci: Dict[int, float] = dict(terminal_scores)
        if leaf_encs:
            val_model = self._value_model(sim)
            match_t = float(sim.tick) * float(sim.tick_dt)
            vw = self.val_weight_open if (sim.allow_redirect and match_t < self.opening_swap_t) else self.val_weight
            ltok, lcoords, lftgt, lglob, ltmask, _, _ = self._pack_batch_encs(leaf_encs)
            lh_cls, lh_ent = val_model.encode(ltok, lcoords, lftgt, lglob, ltmask)
            leaf_vals = val_model.decode_value_only(lh_cls, lh_ent, ltmask, wdl_temp=self.wdl_temp)
            v_np = leaf_vals.detach().cpu().numpy()
            for j, ci in enumerate(leaf_cand_idx):
                val_by_ci[ci] = vw * float(v_np[j]) + (1.0 - vw) * float(leaf_heur[j])

        best_lp = max(lp for _, lp in ordered)
        best_ci = 0
        best_score = -1e9
        for ci, (_, lp) in enumerate(ordered):
            sc = val_by_ci[ci] + self.prior_weight * max(-1.5, lp - best_lp)
            if sc > best_score:
                best_score = sc
                best_ci = ci
        return ordered[best_ci][0]


__all__ = [
    "EncodedGen7State",
    "GEN7_AUX_HORIZONS",
    "GEN7_DEFAULT_HOLD_BIAS",
    "GEN7_DEFAULT_REDIR_THRESHOLD",
    "GEN7_DEFAULT_SEL_THRESHOLD",
    "GEN7_GLOB_DIM",
    "GEN7_HOP_OVERHEAD",
    "GEN7_MAX_FLEETS",
    "GEN7_MAX_PLANETS",
    "GEN7_NUM_PCT_BUCKETS",
    "GEN7_OPENING_SWAP_T",
    "GEN7_SEL_EXTRA_DIM",
    "GEN7_SWARM_SHAPE_K",
    "GEN7_TOKEN_DIM",
    "GalconGen7Agent",
    "GalconGen7SearchAgent",
    "GalconGen7Transformer",
    "build_galcon_gen7_transformer",
    "compute_gen7_sel_extra",
    "compute_gen7_sel_extra_batch",
    "decode_gen7_orders",
    "extract_gen7_state",
    "is_gen7_checkpoint",
    "load_gen7_bundle",
    "load_gen7_state_dict",
    "margin_target_select",
    "save_gen7_checkpoint",
]
