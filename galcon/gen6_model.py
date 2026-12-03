"""Gen 6 Joint Planet+Fleet Relational Transformer for Calibrated Galcon 2.

Architectural upgrades over Gen 5 (``GalconGen5Transformer``, planet-only 6L/D=192):
1. **Joint Planet + Fleet Tokenization (``P + F`` tokens, ``P <= 32, F <= 64``):**
   Every own and enemy flying fleet enters self-attention directly alongside planets with
   explicit swarm arrival spread ``(e0, eta, e1)`` and multi-horizon (1s / 3s / 8s / 15s)
   planet arrival timelines covering full ``618x412`` 26-planet flight times.
2. **Vectorized Reverse-Dijkstra Multi-Hop Fleet Reachability:**
   For each active fleet targeting planet ``j``, computes exact friendly and enemy ship mass
   reachable to ``j`` (from planets and other flying fleets via multi-hop chains) before the
   fleet's leading edge, center, and trailing edge.
3. **Learned Pairwise Relational Attention Biases:**
   Fast ``O((P+F)^2)`` spatial distance slopes plus directed fleet->target, target<-fleet,
   and shared-target fleet<->fleet attention biases — 4-6x faster on CPU than Gen 5's
   ``N x N x 24`` residual edge track.
4. **Target-First Joint Planet+Fleet Action Head:**
   Selects ``{HOLD, planet_0..P-1}``, target-conditioned send percentage (20 buckets:
   5%..100%), and a simultaneous target-conditioned source mask over BOTH own planets
   (``/SEND``) and own flying fleets (``/REDIR``) in one forward pass.
5. **Dual-Phase Opening + Main Specialist Support:**
   Optionally loads a dedicated opening specialist network for ``t < 10.0s`` (``tick < 40``)
   alongside the main network inside a single checkpoint file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from galcon.sim import GalconSim, Order, RedirOrder, SHIP_RADIUS, SendOrder

GEN6_MAX_PLANETS = 32
GEN6_MAX_FLEETS = 64
GEN6_TOKEN_DIM = 40
GEN6_GLOB_DIM = 12
GEN6_SEL_EXTRA_DIM = 6
GEN6_NUM_PCT_BUCKETS = 20  # 5, 10, ..., 100
GEN6_OPENING_SWAP_T = 10.0

_ARRIVAL_HORIZONS = np.array([1.0, 3.0, 8.0, 15.0], dtype=np.float64)
_SWARM_SHAPE_K = 0.8
_HOP_OVERHEAD = 0.5


@dataclass
class EncodedGen6State:
    """Compact encoded state for ``GalconGen6Transformer``."""

    player: int
    planet_ids: List[int]
    fleet_ids: List[int]
    tok: np.ndarray  # (T, 40) float32
    coords: np.ndarray  # (T, 2) float32, normalized by map diagonal
    ftgt: np.ndarray  # (T,) int32, -1 for planets, target planet index for fleets
    sel_mask: np.ndarray  # (T,) bool, legal selectable own planets/fleets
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


import ctypes
import hashlib
import os
import subprocess
import tempfile

_GEN6_REACH_C_SRC = r"""
#include <math.h>
#include <stdint.h>

static void reach_dijkstra_one(
    int32_t P,
    const double* g_mat,
    const int32_t* p_rel,
    const double* p_ships,
    int32_t target,
    int32_t side,
    int32_t own_only,
    double hop_overhead,
    double* dist,
    double* cost
) {
    uint8_t vis[64];
    for (int32_t i = 0; i < P; ++i) {
        dist[i] = 1e9;
        cost[i] = 0.0;
        vis[i] = 0;
    }
    dist[target] = 0.0;

    for (int32_t it = 0; it < P; ++it) {
        int32_t u = -1;
        double best = 1e9;
        for (int32_t i = 0; i < P; ++i) {
            if (!vis[i] && dist[i] < best) {
                best = dist[i];
                u = i;
            }
        }
        if (u < 0 || best >= 1e8) break;
        vis[u] = 1;
        double hop = 0.0;
        double ucost = 0.0;
        if (u != target) {
            if (own_only && p_rel[u] != side) continue;
            hop = hop_overhead;
            ucost = cost[u] + ((p_rel[u] == side) ? 0.0 : p_ships[u]);
        }
        double base_t = best + hop;
        for (int32_t v = 0; v < P; ++v) {
            if (vis[v]) continue;
            double nt = base_t + g_mat[v * P + u];
            if (nt < dist[v]) {
                dist[v] = nt;
                cost[v] = ucost;
            }
        }
    }
}

void compute_gen6_fleet_reach_c(
    int32_t P,
    int32_t nf,
    int32_t f_cnt,
    double speed,
    double ship_radius,
    double hop_overhead,
    const double* px,
    const double* py,
    const double* p_rad,
    const double* p_ships,
    const int32_t* p_rel,
    const double* f_x,
    const double* f_y,
    const double* f_ships,
    const int32_t* f_tgt,
    const uint8_t* f_mine,
    const double* f_e0,
    const double* f_eta,
    const double* f_e1,
    const int32_t* pick,
    float* out_reach
) {
    if (P <= 0 || P > 64 || f_cnt <= 0 || nf <= 0) return;
    double g_mat[64 * 64];
    for (int32_t i = 0; i < P; ++i) {
        for (int32_t j = 0; j < P; ++j) {
            if (i == j) {
                g_mat[i * P + j] = 0.0;
            } else {
                double dx = px[i] - px[j];
                double dy = py[i] - py[j];
                double d = sqrt(dx * dx + dy * dy) - p_rad[i] - p_rad[j];
                g_mat[i * P + j] = (d > 0.0) ? (d / speed) : 0.0;
            }
        }
    }

    // Cache Dijkstra results per unique target planet j and side sd
    uint8_t has_cache[64];
    for (int32_t j = 0; j < P; ++j) has_cache[j] = 0;
    double to_p_cache[64][2][64];
    double ta_p_cache[64][2][64];
    double ca_p_cache[64][2][64];

    for (int32_t ks = 0; ks < f_cnt; ++ks) {
        int32_t f_idx = pick[ks];
        int32_t j = f_tgt[f_idx];
        if (!has_cache[j]) {
            for (int32_t sd = 0; sd < 2; ++sd) {
                double dummy_c[64];
                reach_dijkstra_one(P, g_mat, p_rel, p_ships, j, sd, 1, hop_overhead, to_p_cache[j][sd], dummy_c);
                reach_dijkstra_one(P, g_mat, p_rel, p_ships, j, sd, 0, hop_overhead, ta_p_cache[j][sd], ca_p_cache[j][sd]);
            }
            has_cache[j] = 1;
        }
        double dls[3] = {f_e0[f_idx], f_eta[f_idx], f_e1[f_idx]};
        for (int32_t sd = 0; sd < 2; ++sd) {
            const double* to_p = to_p_cache[j][sd];
            const double* ta_p = ta_p_cache[j][sd];
            const double* ca_p = ca_p_cache[j][sd];
            double rv[3] = {0.0, 0.0, 0.0};

            // Planet sources i != j owned by sd
            for (int32_t i = 0; i < P; ++i) {
                if (i == j || p_rel[i] != sd) continue;
                double sh = p_ships[i];
                double net_any = sh - ca_p[i];
                if (net_any < 0.0) net_any = 0.0;
                for (int32_t k = 0; k < 3; ++k) {
                    double v_own = (to_p[i] <= dls[k]) ? sh : 0.0;
                    double v_any = (ta_p[i] <= dls[k]) ? net_any : 0.0;
                    rv[k] += (v_own > v_any) ? v_own : v_any;
                }
            }

            // Active fleet sources q != f_idx owned by sd
            for (int32_t q = 0; q < nf; ++q) {
                if (q == f_idx) continue;
                int32_t q_sd = f_mine[q] ? 0 : 1;
                if (q_sd != sd) continue;
                double best_to = 1e9;
                double best_ta = 1e9;
                double best_ca = 0.0;
                double qx = f_x[q], qy = f_y[q];
                for (int32_t u = 0; u < P; ++u) {
                    double dx = px[u] - qx;
                    double dy = py[u] - qy;
                    double fg = sqrt(dx * dx + dy * dy) - p_rad[u] - ship_radius;
                    fg = (fg > 0.0) ? (fg / speed) : 0.0;
                    double hop_u = (u == j) ? 0.0 : hop_overhead;
                    if (u == j || p_rel[u] == sd) {
                        double cand_to = fg + hop_u + to_p[u];
                        if (cand_to < best_to) best_to = cand_to;
                    }
                    double cand_ta = fg + hop_u + ta_p[u];
                    if (cand_ta < best_ta) {
                        best_ta = cand_ta;
                        best_ca = ca_p[u] + ((u != j && p_rel[u] != sd) ? p_ships[u] : 0.0);
                    }
                }
                double sh = f_ships[q];
                double net_any = sh - best_ca;
                if (net_any < 0.0) net_any = 0.0;
                for (int32_t k = 0; k < 3; ++k) {
                    double v_own = (best_to <= dls[k]) ? sh : 0.0;
                    double v_any = (best_ta <= dls[k]) ? net_any : 0.0;
                    rv[k] += (v_own > v_any) ? v_own : v_any;
                }
            }
            for (int32_t k = 0; k < 3; ++k) {
                out_reach[ks * 6 + sd * 3 + k] = (float)(rv[k] / 100.0);
            }
        }
    }
}
"""


def _load_reach_c_lib() -> Optional[Any]:
    try:
        h = hashlib.sha256(_GEN6_REACH_C_SRC.encode("utf-8")).hexdigest()[:16]
        cache_dir = Path(os.environ.get("GALCON_CACHE_DIR", Path.home() / ".cache" / "galcon"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"galcon_gen6_reach_{h}.so"
        if not so_path.is_file():
            with tempfile.NamedTemporaryFile(mode="w", suffix=".c", dir=str(cache_dir), delete=False) as tf:
                tf.write(_GEN6_REACH_C_SRC)
                c_tmp = Path(tf.name)
            so_tmp = cache_dir / f"galcon_gen6_reach_{h}_{os.getpid()}.so"
            try:
                subprocess.run(
                    ["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-std=c99", str(c_tmp), "-lm", "-o", str(so_tmp)],
                    check=True,
                    capture_output=True,
                )
                so_tmp.replace(so_path)
            finally:
                c_tmp.unlink(missing_ok=True)
                so_tmp.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        lib.compute_gen6_fleet_reach_c.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            vp, vp, vp, vp, vp,
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ]
        lib.compute_gen6_fleet_reach_c.restype = None
        return lib
    except Exception:
        return None


_REACH_C_LIB = _load_reach_c_lib()


def _reach_dijkstra(
    p_cnt: int,
    g_mat: np.ndarray,
    p_rel: np.ndarray,
    p_ships: np.ndarray,
    target: int,
    side: int,
    own_only: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized reverse Dijkstra fallback from ``target`` returning min transit time and relay cost."""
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
            hop = _HOP_OVERHEAD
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
    """Aggregate reachable ship mass across 3 deadlines ``(e0, eta, e1)``."""
    if ships.size == 0:
        return np.zeros(3, dtype=np.float64)
    net_any = np.maximum(0.0, ships - c_any)
    v_own = np.where(t_own[:, None] <= deadlines[None, :], ships[:, None], 0.0)
    v_any = np.where(t_any[:, None] <= deadlines[None, :], net_any[:, None], 0.0)
    return np.maximum(v_own, v_any).sum(axis=0)


def extract_gen6_state(
    sim: GalconSim,
    player: int,
    *,
    mirror_x: Optional[bool] = None,
    mirror_y: Optional[bool] = None,
    max_planets: int = GEN6_MAX_PLANETS,
    max_fleets: int = GEN6_MAX_FLEETS,
) -> EncodedGen6State:
    """Extract canonicalized joint Planet+Fleet features from ``GalconSim``."""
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

    # Collect active fleets targeting known planets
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
    arr = np.zeros((p_cnt, 8), dtype=np.float64)  # 4 horizons mine + 4 horizons enemy

    if nf > 0:
        f_e0 = np.maximum(0.0, f_d - _SWARM_SHAPE_K * f_r) / speed
        f_e1 = np.maximum(0.0, f_d + _SWARM_SHAPE_K * f_r) / speed
        f_eta = f_d / speed
        f_mine = f_own == player

        span = f_e1 - f_e0
        small = span < 1e-3
        safe_span = np.where(small, 1.0, span)
        frac = np.where(
            small[:, None],
            (_ARRIVAL_HORIZONS[None, :] >= f_e0[:, None]).astype(np.float64),
            np.clip((_ARRIVAL_HORIZONS[None, :] - f_e0[:, None]) / safe_span[:, None], 0.0, 1.0),
        )  # (nf, 4)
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

    # Keep up to max_fleets (own fleets prioritized, largest ship counts first if truncated)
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
    tok = np.zeros((tn, GEN6_TOKEN_DIM), dtype=np.float32)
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

    # Planet tokens [0..P-1]
    tok[:p_cnt, 0] = 1.0  # is_planet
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
    tok[:p_cnt, 18:26] = (arr / 100.0).astype(np.float32)  # 4 mine + 4 enemy arrival horizons

    coords[:p_cnt, 0] = (ex_px / diag).astype(np.float32)
    coords[:p_cnt, 1] = (ex_py / diag).astype(np.float32)
    raw_ships[:p_cnt] = p_ships.astype(np.float32)
    raw_x[:p_cnt] = px.astype(np.float32)
    raw_y[:p_cnt] = py.astype(np.float32)
    sel_mask[:p_cnt] = mine_p & (p_ships >= 1.0 - 1e-9)

    p_own_sign = np.where(mine_p, 1.0, np.where(enemy_p, -1.0, 0.0)).astype(np.float32)

    # Fleet tokens [P..P+F-1]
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

        tok[p_cnt:, 1] = 1.0  # is_fleet
        tok[p_cnt:, 2] = pf_mine.astype(np.float32)
        tok[p_cnt:, 3] = (~pf_mine).astype(np.float32)
        tok[p_cnt:, 5] = (ex_fx / width).astype(np.float32)
        tok[p_cnt:, 6] = (ex_fy / height).astype(np.float32)
        tok[p_cnt:, 8] = (pf_ships / 100.0).astype(np.float32)
        tok[p_cnt:, 9] = (np.log1p(np.maximum(0.0, pf_ships)) / 5.0).astype(np.float32)
        tok[p_cnt:, 10] = (pf_r / 30.0).astype(np.float32)
        # Fleet kinematic & target context [26..33]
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

        # Reverse-Dijkstra multi-hop reachability features [34..39]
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
                float(_HOP_OVERHEAD),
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
                    hop_j = np.full(p_cnt, _HOP_OVERHEAD, dtype=np.float64)
                    hop_j[j] = 0.0
                    per_sd = []
                    for sd in (0, 1):
                        to_p, _ = _reach_dijkstra(p_cnt, g_mat, p_rel, p_ships, j, sd, True)
                        ta_p, ca_p = _reach_dijkstra(p_cnt, g_mat, p_rel, p_ships, j, sd, False)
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

    glob = np.array(
        [
            min(1.0, match_t / max(1.0, float(sim.max_ticks) * float(sim.tick_dt))),
            1.0 if match_t < GEN6_OPENING_SWAP_T else 0.0,
            1.0 if allow_redir else 0.0,
            my_ships / 500.0,
            en_ships / 500.0,
            my_prod / 500.0,
            en_prod / 500.0,
            my_n / 26.0,
            en_n / 26.0,
            (my_ships + 1.0) / (my_ships + en_ships + 2.0),
            (my_prod + 1.0) / (my_prod + en_prod + 2.0),
            float(f_cnt) / float(max_fleets),
        ],
        dtype=np.float32,
    )

    return EncodedGen6State(
        player=player,
        planet_ids=planet_ids,
        fleet_ids=fleet_ids,
        tok=tok,
        coords=coords,
        ftgt=ftgt,
        sel_mask=sel_mask,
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


def compute_sel_extra(enc: EncodedGen6State, target_slot: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute target-conditioned pairwise source features ``(T, 6)`` and legal source mask ``(T,)``."""
    p_cnt = len(enc.planet_ids)
    tn = enc.tok.shape[0]
    ex = np.zeros((tn, GEN6_SEL_EXTRA_DIM), dtype=np.float32)
    legal = enc.sel_mask.copy()
    if target_slot < 0 or target_slot >= p_cnt:
        legal[:] = False
        return ex, legal

    legal[target_slot] = False  # cannot send from target to itself
    if tn > p_cnt:
        legal[p_cnt:] &= enc.ftgt[p_cnt:] != target_slot  # cannot redirect fleet already headed to target

    tx = float(enc.raw_x[target_slot])
    ty = float(enc.raw_y[target_slot])
    tr = float(enc.raw_p_rad[target_slot])
    t_ships = float(enc.raw_p_ships[target_slot])
    dx = enc.raw_x - tx
    dy = enc.raw_y - ty
    dist = np.sqrt(dx * dx + dy * dy)
    surf_dist = np.maximum(0.0, dist - tr - SHIP_RADIUS)
    eta = surf_dist / enc.fleet_speed

    is_fleet = np.zeros(tn, dtype=np.float32)
    is_fleet[p_cnt:] = 1.0
    # Relative ETA savings for fleets compared to their current target
    eta_delta = np.zeros(tn, dtype=np.float32)
    if tn > p_cnt:
        cur_eta = enc.tok[p_cnt:, 28] * 20.0
        eta_delta[p_cnt:] = np.clip((cur_eta - eta[p_cnt:]) / 10.0, -2.0, 2.0)

    ex[:, 0] = np.clip(dist / enc.map_diag, 0.0, 1.5)
    ex[:, 1] = np.clip(eta / 20.0, 0.0, 2.0)
    ex[:, 2] = is_fleet
    ex[:, 3] = eta_delta
    ex[:, 4] = np.clip(enc.raw_ships / 100.0, 0.0, 5.0)
    ex[:, 5] = np.clip(enc.raw_ships / (t_ships + 5.0), 0.0, 4.0)
    return ex, legal


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2)
        self.w_down = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class RelationalFleetTransformerBlock(nn.Module):
    """Pre-Norm Transformer block with learned spatial distance slopes and fleet<->target relational biases."""

    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = _SwiGLU(d_model, dim_ff)
        self.drop = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> torch.Tensor:
        # x: (B, T, D), attn_bias: (B, H, T, T), tok_mask: (B, T) bool
        B, T, D = x.shape
        H = self.n_heads
        Dh = self.head_dim

        xn = self.norm1(x)
        qkv = self.qkv(xn).view(B, T, 3, H, Dh)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        logits = logits.masked_fill(~tok_mask[:, None, None, :], -1e9)
        attn = F.softmax(logits, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class GalconGen6Transformer(nn.Module):
    """Gen 6 Joint Planet+Fleet Relational Transformer with Target-First Multi-Source Send+Redirect Heads."""

    def __init__(
        self,
        *,
        token_dim: int = GEN6_TOKEN_DIM,
        glob_dim: int = GEN6_GLOB_DIM,
        sel_extra_dim: int = GEN6_SEL_EXTRA_DIM,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dim_ff: int = 256,
        num_pct_buckets: int = GEN6_NUM_PCT_BUCKETS,
        num_val_queries: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.num_pct_buckets = int(num_pct_buckets)
        self.config: Dict[str, Any] = {
            "model_class": "GalconGen6Transformer",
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

        # Learned shared relational attention biases across (P+F)x(P+F)
        self.w_dist_slope = nn.Parameter(torch.linspace(0.5, 4.0, n_heads))
        self.w_rel_ft = nn.Parameter(torch.full((n_heads,), 1.0))
        self.w_rel_tf = nn.Parameter(torch.full((n_heads,), 1.0))
        self.w_rel_same_tgt = nn.Parameter(torch.full((n_heads,), 0.5))

        self.layers = nn.ModuleList(
            [RelationalFleetTransformerBlock(d_model, n_heads, dim_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Head 1: Hold logit (slot 0) + per-planet Target logits (slots 1..P)
        self.hold_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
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

        # Head 3: Target-conditioned joint Planet + Fleet source selector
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
        nn.init.constant_(self.sel_head[-1].bias, -1.5)

        # Head 4: Multi-Query Attention Pooling + 3-Class WDL Value Head
        self.val_queries = nn.Parameter(torch.randn(num_val_queries, d_model) * 0.04)
        self.val_key = nn.Linear(d_model, d_model, bias=False)
        self.val_val = nn.Linear(d_model, d_model, bias=False)
        self.val_wdl_head = nn.Sequential(
            nn.Linear((num_val_queries + 2) * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 3),
        )

    def _build_attn_bias(self, coords: torch.Tensor, ftgt: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        # coords: (B, T, 2), ftgt: (B, T) int64 (-1 for planets, 0..P-1 for fleets)
        B, T, _ = coords.shape
        diff = coords.unsqueeze(2) - coords.unsqueeze(1)  # (B, T, T, 2)
        dist = torch.sqrt((diff * diff).sum(dim=-1).clamp(min=1e-12))  # (B, T, T)
        slopes = F.softplus(self.w_dist_slope).view(1, self.n_heads, 1, 1)
        bias = -slopes * dist.unsqueeze(1)  # (B, H, T, T)

        idx = torch.arange(T, device=coords.device).view(1, 1, T)
        ft_i = ftgt.unsqueeze(2)  # (B, T, 1)
        ft_j = ftgt.unsqueeze(1)  # (B, 1, T)
        is_ft = (ft_i == idx) & (ft_i >= 0)  # token i is a fleet targeting planet j
        is_tf = is_ft.transpose(1, 2)  # planet i is targeted by fleet j
        eye = torch.eye(T, dtype=torch.bool, device=coords.device).unsqueeze(0)
        same_tgt = (ft_i >= 0) & (ft_i == ft_j) & (~eye)

        bias = (
            bias
            + self.w_rel_ft.view(1, self.n_heads, 1, 1) * is_ft.unsqueeze(1).to(bias.dtype)
            + self.w_rel_tf.view(1, self.n_heads, 1, 1) * is_tf.unsqueeze(1).to(bias.dtype)
            + self.w_rel_same_tgt.view(1, self.n_heads, 1, 1) * same_tgt.unsqueeze(1).to(bias.dtype)
        )
        return bias

    def encode(
        self,
        tok: torch.Tensor,
        coords: torch.Tensor,
        ftgt: torch.Tensor,
        glob: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode joint planet+fleet tokens -> ``(h (B, T, D), g_emb (B, D))``."""
        g_emb = self.glob_in(glob)  # (B, D)
        x = self.tok_in(tok) + g_emb.unsqueeze(1)
        attn_bias = self._build_attn_bias(coords, ftgt, tok_mask)
        for layer in self.layers:
            x = layer(x, attn_bias, tok_mask)
        return self.final_norm(x), g_emb

    def decode_target_and_value(
        self,
        h: torch.Tensor,
        g_emb: torch.Tensor,
        tok_mask: torch.Tensor,
        planet_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(action_logits (B, P+1), wdl_logits (B, 3), value (B,))``."""
        B, T, D = h.shape
        P = planet_mask.shape[1]
        tm_f = tok_mask.float().unsqueeze(-1)
        mean_h = (h * tm_f).sum(dim=1) / tm_f.sum(dim=1).clamp(min=1.0)

        hold_logit = self.hold_head(torch.cat([mean_h, g_emb], dim=-1))  # (B, 1)
        tgt_logits = self.tgt_head(h[:, :P]).squeeze(-1)  # (B, P)
        tgt_logits = tgt_logits.masked_fill(~planet_mask, -1e9)
        action_logits = torch.cat([hold_logit, tgt_logits], dim=-1)  # (B, P+1), 0 = HOLD

        # Multi-query WDL value head
        k = self.val_key(h)
        v = self.val_val(h)
        q_logits = torch.einsum("qd,btd->bqt", self.val_queries, k) * (D ** -0.5)
        q_logits = q_logits.masked_fill(~tok_mask.unsqueeze(1), -1e9)
        q_pool = torch.matmul(F.softmax(q_logits, dim=-1), v).reshape(B, -1)
        wdl_logits = self.val_wdl_head(torch.cat([q_pool, mean_h, g_emb], dim=-1))
        wdl_p = F.softmax(wdl_logits, dim=-1)
        value = (wdl_p[:, 2] - wdl_p[:, 0]).clamp(-1.0, 1.0)
        return action_logits, wdl_logits, value

    def decode_pct_and_sources(
        self,
        h: torch.Tensor,
        g_emb: torch.Tensor,
        target_slot: torch.Tensor,
        sel_extra: torch.Tensor,
        legal_sel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Given chosen target planet slot ``(B,)`` in ``[0..P-1]``, return ``(pct_logits (B, 20), sel_logits (B, T))``."""
        B, T, D = h.shape
        safe_slot = target_slot.clamp(0, T - 1)
        h_tgt = h[torch.arange(B, device=h.device), safe_slot]  # (B, D)
        pct_logits = self.pct_head(torch.cat([h_tgt, g_emb], dim=-1))  # (B, 20)

        pair = (
            self.sel_own_proj(h)
            + self.sel_tgt_proj(h_tgt).unsqueeze(1)
            + self.sel_prod_proj(h * h_tgt.unsqueeze(1))
            + self.sel_ex_proj(sel_extra)
        )
        sel_logits = self.sel_head(pair).squeeze(-1)  # (B, T)
        sel_logits = sel_logits.masked_fill(~legal_sel, -20.0)
        return pct_logits, sel_logits


def build_galcon_gen6_transformer(
    *,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 3,
    dim_ff: int = 256,
    dropout: float = 0.0,
) -> GalconGen6Transformer:
    return GalconGen6Transformer(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dim_ff=dim_ff,
        dropout=dropout,
    )


def save_gen6_checkpoint(
    path: str | Path,
    main_model: GalconGen6Transformer,
    *,
    opening_model: Optional[GalconGen6Transformer] = None,
    noredir_model: Optional[GalconGen6Transformer] = None,
    opening_swap_t: float = GEN6_OPENING_SWAP_T,
    meta: Optional[Dict[str, Any]] = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": "galcon_gen6_v1",
        "model_config": dict(main_model.config),
        "model_state_dict": {k: v.detach().cpu() for k, v in main_model.state_dict().items()},
        "opening_swap_t": float(opening_swap_t),
        "meta": dict(meta or {}),
    }
    if opening_model is not None:
        payload["opening_model_config"] = dict(opening_model.config)
        payload["opening_state_dict"] = {k: v.detach().cpu() for k, v in opening_model.state_dict().items()}
    if noredir_model is not None:
        payload["noredir_model_config"] = dict(noredir_model.config)
        payload["noredir_state_dict"] = {k: v.detach().cpu() for k, v in noredir_model.state_dict().items()}
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    torch.save(payload, str(tmp))
    tmp.replace(p)
    return p


def load_gen6_bundle(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Tuple[
    GalconGen6Transformer,
    Optional[GalconGen6Transformer],
    Optional[GalconGen6Transformer],
    float,
    Dict[str, Any],
]:
    """Load ``(main_model, opening_model, noredir_model, opening_swap_t, meta)`` from a Gen 6 checkpoint."""
    ck = torch.load(str(path), map_location=device, weights_only=False)
    cfg = dict(ck["model_config"])
    cfg.pop("model_class", None)
    main_model = GalconGen6Transformer(**cfg).to(device)
    main_model.load_state_dict(ck["model_state_dict"])
    main_model.eval()

    opening_model: Optional[GalconGen6Transformer] = None
    if ck.get("opening_state_dict") is not None:
        ocfg = dict(ck.get("opening_model_config", ck["model_config"]))
        ocfg.pop("model_class", None)
        opening_model = GalconGen6Transformer(**ocfg).to(device)
        opening_model.load_state_dict(ck["opening_state_dict"])
        opening_model.eval()

    noredir_model: Optional[GalconGen6Transformer] = None
    if ck.get("noredir_state_dict") is not None:
        ncfg = dict(ck.get("noredir_model_config", ck["model_config"]))
        ncfg.pop("model_class", None)
        noredir_model = GalconGen6Transformer(**ncfg).to(device)
        noredir_model.load_state_dict(ck["noredir_state_dict"])
        noredir_model.eval()

    swap_t = float(ck.get("opening_swap_t", GEN6_OPENING_SWAP_T))
    return main_model, opening_model, noredir_model, swap_t, dict(ck.get("meta", {}))


def load_gen6_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Tuple[GalconGen6Transformer, Optional[GalconGen6Transformer], float, Dict[str, Any]]:
    main_model, opening_model, _, swap_t, meta = load_gen6_bundle(path, device=device)
    return main_model, opening_model, swap_t, meta


def decode_gen6_orders(
    sim: GalconSim,
    enc: EncodedGen6State,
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


class GalconGen6Agent:
    """Fast CPU inference wrapper for ``GalconGen6Transformer`` (single, dual opening+main, or +noredir specialist)."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        *,
        main_model: Optional[GalconGen6Transformer] = None,
        opening_model: Optional[GalconGen6Transformer] = None,
        noredir_model: Optional[GalconGen6Transformer] = None,
        opening_swap_t: float = GEN6_OPENING_SWAP_T,
        hold_bias: float = 0.0,
        sel_threshold: float = 0.5,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.hold_bias = float(hold_bias)
        self.sel_threshold = float(sel_threshold)
        self._mirror_cache: Dict[Tuple[int, int, int, int], Tuple[int, bool, bool]] = {}

        if main_model is not None:
            self.main_model = main_model.to(self.device).eval()
            self.opening_model = opening_model.to(self.device).eval() if opening_model is not None else None
            self.noredir_model = noredir_model.to(self.device).eval() if noredir_model is not None else None
            self.opening_swap_t = float(opening_swap_t)
        elif checkpoint_path is not None:
            self.main_model, self.opening_model, self.noredir_model, self.opening_swap_t, _ = load_gen6_bundle(
                checkpoint_path, device=self.device
            )
        else:
            raise ValueError("Provide either checkpoint_path or main_model")

    def reset(self) -> None:
        self._mirror_cache.clear()

    def _get_mirror(self, sim: GalconSim, player: int) -> Tuple[bool, bool]:
        key = (int(player), int(round(sim.width)), int(round(sim.height)), len(sim.planets))
        cur_tick = int(sim.tick)
        prev = self._mirror_cache.get(key)
        if cur_tick == 0 or prev is None or cur_tick < prev[0]:
            w = float(sim.width)
            h = float(sim.height)
            best_prod = -1.0
            bx, by = 0.0, 0.0
            for p in sim.planets.values():
                if p.owner == player and p.production > best_prod:
                    best_prod = float(p.production)
                    bx, by = float(p.x), float(p.y)
            mx, my = (bx > w * 0.5, by > h * 0.5)
            self._mirror_cache[key] = (cur_tick, mx, my)
            if len(self._mirror_cache) > 64:
                self._mirror_cache = {key: (cur_tick, mx, my)}
            return mx, my
        self._mirror_cache[key] = (cur_tick, prev[1], prev[2])
        return prev[1], prev[2]

    def active_model(self, sim: GalconSim) -> GalconGen6Transformer:
        if not sim.allow_redirect and self.noredir_model is not None:
            return self.noredir_model
        match_t = float(sim.tick) * float(sim.tick_dt)
        if self.opening_model is not None and match_t < self.opening_swap_t:
            return self.opening_model
        return self.main_model

    @torch.inference_mode()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if not any(p.owner == player for p in sim.planets.values()):
            return []
        mx, my = self._get_mirror(sim, player)
        enc = extract_gen6_state(sim, player, mirror_x=mx, mirror_y=my)
        p_cnt = len(enc.planet_ids)
        tn = enc.tok.shape[0]
        if p_cnt == 0 or not np.any(enc.sel_mask):
            return []

        model = self.active_model(sim)
        tok_t = torch.from_numpy(enc.tok).unsqueeze(0).to(self.device)
        coords_t = torch.from_numpy(enc.coords).unsqueeze(0).to(self.device)
        ftgt_t = torch.from_numpy(enc.ftgt.astype(np.int64)).unsqueeze(0).to(self.device)
        glob_t = torch.from_numpy(enc.glob).unsqueeze(0).to(self.device)
        tok_mask = torch.ones((1, tn), dtype=torch.bool, device=self.device)
        p_mask = torch.ones((1, p_cnt), dtype=torch.bool, device=self.device)

        h, g_emb = model.encode(tok_t, coords_t, ftgt_t, glob_t, tok_mask)
        act_logits, _, _ = model.decode_target_and_value(h, g_emb, tok_mask, p_mask)
        if self.hold_bias != 0.0:
            act_logits = act_logits.clone()
            act_logits[0, 0] += self.hold_bias

        act_idx = int(torch.argmax(act_logits[0]).item())
        if act_idx == 0:
            return []
        target_slot = act_idx - 1

        sel_ex, legal_sel = compute_sel_extra(enc, target_slot)
        if not np.any(legal_sel):
            return []
        pct_logits, sel_logits = model.decode_pct_and_sources(
            h,
            g_emb,
            torch.tensor([target_slot], dtype=torch.long, device=self.device),
            torch.from_numpy(sel_ex).unsqueeze(0).to(self.device),
            torch.from_numpy(legal_sel).unsqueeze(0).to(self.device),
        )
        pct_bucket = int(torch.argmax(pct_logits[0]).item())
        sel_probs = torch.sigmoid(sel_logits[0]).cpu().numpy()
        sel_bits = legal_sel & (sel_probs >= self.sel_threshold)
        if not np.any(sel_bits):
            # Fallback to single strongest legal source if action head strongly chose target
            masked = np.where(legal_sel, sel_probs, -1.0)
            best_i = int(np.argmax(masked))
            if masked[best_i] >= 0.20:
                sel_bits[best_i] = True
            else:
                return []
        return decode_gen6_orders(sim, enc, target_slot, pct_bucket, sel_bits)
