"""Gen 8 Autoregressive Multi-Target Edge-Bias Relational Transformer & Adaptive Search Agent.

Architectural breakthroughs over Gen 7.5 (``GalconGen7Transformer``):
1. **Decoupled Autoregressive Multi-Target Action Head (``K <= 3`` opening, ``K <= 2`` midgame):**
   Encodes the 5-layer relational trunk ONCE per tick, then runs a lightweight O(T) autoregressive
   sub-order decoder with exact sequential ship deduction matching ``GalconSim.apply_orders``:
   - **Decoupled Binary ``ACT / STOP`` Gate:** Completely separated from the P-way target softmax
     and fed ``[h_cls_k, max_pool_legal(h_ent), mean_pool_legal(h_ent)]``, eliminating flat-softmax
     ``HOLD`` collapse (no fighting ``ln(26) = 3.26`` nats).
   - **Pure P-Way Target Head:** Softmax over remaining legal un-picked target planets.
   - **Decoupled ``prim_head`` != ``sec_head`` + Separate Fleet Redirect Bias (``-2.5``):**
     Eliminates Gen 7's softmax-vs-sigmoid shared-logit conflict that caused ``rdr/t = 3.5-4.0``
     spam, backed by 14-dim pairwise source features (including ``target_net_deficit``,
     ``source_surplus``, and ``cur_tgt_margin_without_me``).
   - **Primary-Conditioned ``pct_head(h_tgt, h_prim, h_cls_k, prim_ex)``:** Chooses exact ship %
     conditioned on BOTH the target planet and primary sending planet.
2. **Physics-Augmented Features + Static 8-Dim Pairwise Edge-Bias MLP (100% Fused-SDPA):**
   Derives chronological production-adjusted 1/3/8/15s planet projections, exact capture need &
   source surplus, neutral ROI, and fleet divert safety vectorized on GPU/CPU, feeding an
   8-feature surface-ETA pairwise edge-bias MLP into PyTorch fused SDPA (``5L / D=160 / H=5 / ff=320``).
3. **KataGo Multi-Horizon Foresight + Continuous Score-Margin Heads:**
   Predicts future planet ownership (``+3s/+7s/+12s``), prod share, AND continuous
   ``(prod_diff, ship_diff)`` margins at ``+3s/+7s/+12s/+20s`` (training-only, stripped at inference).
4. **Opening-Aware Zero-Python Adaptive 1-Ply / 2-Ply Search (``GalconGen8SearchAgent``):**
   Active from tick 0 (``H=16`` opening, ``H=8`` midgame), natively evaluates AR multi-target plans,
   ``HOLD``, redirect-stripped variants, and tactical/tick-0-split proposals via C++
   ``sim_batch_lookahead_gen8`` with optional adaptive 2-ply reactive refinement on close ties.
"""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from galcon.fast_sim_cpp import HAS_FAST_SIM_CPP, FastGalconCppSim, _LIB
from galcon.gen6_model import (
    _combine_disjoint_orders,
    _orders_canonical_key,
    _py_heuristic_fallback,
)
from galcon.gen7_model import (
    GEN7_GLOB_DIM,
    GEN7_MAX_FLEETS,
    GEN7_MAX_PLANETS,
    GEN7_NUM_PCT_BUCKETS,
    GEN7_OPENING_SWAP_T,
    GEN7_TOKEN_DIM,
    EncodedGen7State,
    _SwiGLU,
    Gen7RelationalBlock,
    decode_gen7_orders,
    extract_gen7_state,
)
from galcon.sim import GalconSim, Order, PRODUCTION_DIVISOR, RedirOrder, SHIP_RADIUS, SendOrder

GEN8_MAX_PLANETS = GEN7_MAX_PLANETS
GEN8_MAX_FLEETS = GEN7_MAX_FLEETS
GEN8_TOKEN_DIM = 48
GEN8_GLOB_DIM = 16
GEN8_PAIR_DIM = 8
GEN86_PAIR_DIM = 10
GEN8_SEL_EXTRA_DIM = 14
GEN8_NUM_PCT_BUCKETS = GEN7_NUM_PCT_BUCKETS  # 20 buckets: 5%..100%
GEN8_MAX_SUBORDERS = 3
GEN8_OPENING_K_MAX = 3
GEN8_MIDGAME_K_MAX = 2
GEN8_OPENING_SWAP_T = GEN7_OPENING_SWAP_T
GEN8_DEFAULT_GATE_THRESHOLD = 0.50
GEN8_DEFAULT_SEL_THRESHOLD = 0.50
GEN8_DEFAULT_REDIR_THRESHOLD = 0.50
GEN8_AUX_HORIZONS: Tuple[int, int, int] = (12, 28, 48)  # +3s / +7s / +12s at 4 Hz
GEN8_MARGIN_HORIZONS: Tuple[int, int, int, int] = (12, 28, 48, 80)  # +3s / +7s / +12s / +20s


def _safe_norm(x: torch.Tensor, lo: float = -5.0, hi: float = 5.0) -> torch.Tensor:
    return x.clamp(lo, hi)


def augment_gen8_batch(
    tok: torch.Tensor,            # (B, T, 40) float32
    coords: torch.Tensor,         # (B, T, 2) float32
    ftgt: torch.Tensor,           # (B, T) int64
    glob: torch.Tensor,           # (B, 12) float32
    tok_mask: torch.Tensor,       # (B, T) bool
    planet_mask: torch.Tensor,    # (B, P) bool
    raw_ships: torch.Tensor,      # (B, T) float32
    raw_x: torch.Tensor,          # (B, T) float32
    raw_y: torch.Tensor,          # (B, T) float32
    raw_p_rad: torch.Tensor,      # (B, P) float32
    raw_p_ships: torch.Tensor,    # (B, P) float32
    raw_p_own_sign: torch.Tensor, # (B, P) float32 (+1 mine, -1 enemy, 0 neutral)
    map_diag: torch.Tensor,       # (B,) float32
    fleet_speed: torch.Tensor,    # (B,) float32
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU/CPU Gen 8 physics feature augmentation from Gen 7 extracted buffers.

    Returns ``(tok8 (B, T, 48), glob8 (B, 16), pair_feat (B, T, T, 10))``.
    """
    B, T, _ = tok.shape
    P = planet_mask.shape[1]
    dev = tok.device
    dtype = torch.float32

    if (
        HAS_FAST_SIM_CPP
        and _LIB is not None
        and (dev.type == "cpu" or (dev.type == "privateuseone" and not tok.requires_grad))
        and (dev.type == "privateuseone" or not torch.is_grad_enabled())
        and B > 0
        and T > 0
        and P > 0
    ):
        tok_c = tok.detach().cpu().float().contiguous()
        ftgt_c = ftgt.detach().cpu().long().contiguous()
        glob_c = glob.detach().cpu().float().contiguous()
        tm_c = tok_mask.detach().cpu().to(torch.uint8).contiguous()
        pm_c = planet_mask.detach().cpu().to(torch.uint8).contiguous()
        rsh_c = raw_ships.detach().cpu().float().contiguous()
        rx_c = raw_x.detach().cpu().float().contiguous()
        ry_c = raw_y.detach().cpu().float().contiguous()
        prad_c = raw_p_rad.detach().cpu().float().contiguous()
        psh_c = raw_p_ships.detach().cpu().float().contiguous()
        pown_c = raw_p_own_sign.detach().cpu().float().contiguous()
        md_c = map_diag.detach().cpu().float().contiguous()
        fs_c = fleet_speed.detach().cpu().float().contiguous()

        out_tok8 = torch.empty((B, T, GEN8_TOKEN_DIM), dtype=dtype)
        out_glob8 = torch.empty((B, GEN8_GLOB_DIM), dtype=dtype)
        out_pair = torch.empty((B, T, T, GEN86_PAIR_DIM), dtype=dtype)

        _LIB.sim_augment_gen8_batch(
            int(B), int(T), int(P),
            tok_c.data_ptr(), ftgt_c.data_ptr(), glob_c.data_ptr(), tm_c.data_ptr(), pm_c.data_ptr(),
            rsh_c.data_ptr(), rx_c.data_ptr(), ry_c.data_ptr(),
            prad_c.data_ptr(), psh_c.data_ptr(), pown_c.data_ptr(),
            md_c.data_ptr(), fs_c.data_ptr(),
            float(GEN8_MAX_PLANETS), float(PRODUCTION_DIVISOR), float(SHIP_RADIUS),
            out_tok8.data_ptr(), out_glob8.data_ptr(), out_pair.data_ptr(),
        )
        if dev.type != "cpu":
            return out_tok8.to(dev), out_glob8.to(dev), out_pair.to(dev)
        return out_tok8, out_glob8, out_pair

    tok8 = torch.zeros((B, T, GEN8_TOKEN_DIM), dtype=dtype, device=dev)
    tok8[:, :, :GEN7_TOKEN_DIM] = tok.float()

    # --- 1. Derived Planet Tactical Physics (fills planet cols 26..47) ---
    p_tok = tok[:, :P].float()
    p_mine = p_tok[:, :, 2]          # (B, P)
    p_enemy = p_tok[:, :, 3]
    p_neut = p_tok[:, :, 4]
    p_prod = p_tok[:, :, 7] * 100.0  # raw production (0..100)
    p_sh = raw_p_ships.float()
    inc0 = p_tok[:, :, 11] * 100.0
    inc1 = p_tok[:, :, 12] * 100.0
    eta0 = p_tok[:, :, 13] * 20.0
    eta1 = p_tok[:, :, 14] * 20.0
    dmy = p_tok[:, :, 16]
    den = p_tok[:, :, 17]
    arr_my = p_tok[:, :, 18:22] * 100.0   # +1s, +3s, +8s, +15s friendly arrivals
    arr_en = p_tok[:, :, 22:26] * 100.0   # +1s, +3s, +8s, +15s enemy arrivals

    horizons = torch.tensor([1.0, 3.0, 8.0, 15.0], dtype=dtype, device=dev).view(1, 1, 4)
    prod_rate = p_prod.unsqueeze(-1) / float(PRODUCTION_DIVISOR)  # ships/sec
    # Production-adjusted net ship projections at +1s/+3s/+8s/+15s
    # Mine grows at +prod_rate; enemy grows at -prod_rate; neutral doesn't grow until captured.
    base_signed = raw_p_own_sign.float().unsqueeze(-1) * p_sh.unsqueeze(-1)
    # Approximate post-capture growth when a neutral flips before horizon h:
    neut_net = arr_my - arr_en
    neut_cap_my = (arr_my > (p_sh.unsqueeze(-1) + arr_en)).float()
    neut_cap_en = (arr_en > (p_sh.unsqueeze(-1) + arr_my)).float()
    neut_rem_t = (horizons - torch.minimum(eta0.unsqueeze(-1), eta1.unsqueeze(-1))).clamp(min=0.0)
    proj_neut_net = (
        torch.where(
            neut_cap_my > 0.5,
            (arr_my - p_sh.unsqueeze(-1) - arr_en) + prod_rate * neut_rem_t,
            torch.where(
                neut_cap_en > 0.5,
                -(arr_en - p_sh.unsqueeze(-1) - arr_my) - prod_rate * neut_rem_t,
                neut_net * 0.25,
            ),
        )
    )
    proj_owned_net = base_signed + raw_p_own_sign.float().unsqueeze(-1) * prod_rate * horizons + arr_my - arr_en
    proj_net = torch.where(p_neut.unsqueeze(-1) > 0.5, proj_neut_net, proj_owned_net)  # (B, P, 4)
    proj_own_sign = torch.tanh(proj_net / 12.0)  # smooth projected owner in [-1, +1]

    # Exact capture/defense need & safe sendable surplus
    # For enemy: ships + inc1 + 4s growth - inc0; for neutral: ships + 0.5*inc1 - inc0; for mine: inc1 - (ships + inc0)
    need_enemy = (p_sh + inc1 + (p_prod / float(PRODUCTION_DIVISOR)) * 4.0 - inc0).clamp(min=0.0)
    need_neut = (p_sh + 0.5 * inc1 - inc0).clamp(min=0.0)
    need_mine = (inc1 - (p_sh + inc0)).clamp(min=0.0)
    t_need = p_enemy * need_enemy + p_neut * need_neut + p_mine * need_mine
    src_surplus = p_mine * (p_sh + inc0 - inc1).clamp(min=0.0)

    neutral_roi = p_neut * ((p_prod + 10.0) / (p_sh + 10.0))
    contested = ((inc0 > 0.5) & (inc1 > 0.5)).float()
    my_first = ((eta0 + 0.1) < eta1).float() * (inc0 > 0.5).float()
    tot_map_prod = (p_prod * planet_mask.float()).sum(dim=1, keepdim=True).clamp(min=1.0)
    prod_share = p_prod / tot_map_prod

    pm_f = planet_mask.float()
    tok8[:, :P, 26:30] = _safe_norm(proj_net / 100.0) * pm_f.unsqueeze(-1)
    tok8[:, :P, 30:34] = proj_own_sign * pm_f.unsqueeze(-1)
    tok8[:, :P, 34] = _safe_norm(t_need / 100.0, 0.0, 5.0) * pm_f
    tok8[:, :P, 35] = _safe_norm(src_surplus / 100.0, 0.0, 5.0) * pm_f
    tok8[:, :P, 36] = _safe_norm(neutral_roi / 5.0, 0.0, 4.0) * pm_f
    tok8[:, :P, 37] = contested * pm_f
    tok8[:, :P, 38] = my_first * pm_f
    tok8[:, :P, 39] = prod_share * pm_f

    my_tot_ships = (glob[:, 3] * 500.0).clamp(min=1.0).unsqueeze(1)  # (B, 1)
    tok8[:, :P, 40] = _safe_norm(p_sh / my_tot_ships, 0.0, 2.0) * pm_f
    tok8[:, :P, 41] = _safe_norm(proj_net[:, :, 1] / 50.0) * pm_f  # +3s sharp
    tok8[:, :P, 42] = _safe_norm(proj_net[:, :, 2] / 50.0) * pm_f  # +8s sharp
    tok8[:, :P, 43] = _safe_norm(inc1 / (p_sh + inc0 + 5.0), 0.0, 4.0) * pm_f
    tok8[:, :P, 44] = _safe_norm(inc0 / (p_sh + inc1 + 5.0), 0.0, 4.0) * pm_f
    tok8[:, :P, 45] = (den - dmy).clamp(-1.0, 1.0) * pm_f
    tok8[:, :P, 46] = _safe_norm(neutral_roi / (dmy * 4.0 + 0.5), 0.0, 5.0) * pm_f
    tok8[:, :P, 47] = ((p_prod >= 95.0).float() * pm_f)

    # --- 2. Derived Fleet Divert-Safety Physics (fills fleet cols 40..47) ---
    if T > P:
        f_tok = tok[:, P:].float()
        f_mask = tok_mask[:, P:].float()
        f_mine = f_tok[:, :, 2]
        f_sign = 2.0 * f_mine - 1.0  # +1 mine, -1 enemy
        f_sh = raw_ships[:, P:].float()
        f_tgt_safe = ftgt[:, P:].clamp(0, P - 1)
        f_has_tgt = (ftgt[:, P:] >= 0) & tok_mask[:, P:]
        f_ht_f = f_has_tgt.float()

        # Projected +8s net at fleet's current target, and margin WITHOUT this fleet!
        tgt_proj8 = torch.gather(proj_net[:, :, 2], 1, f_tgt_safe)
        tgt_bal = torch.gather(p_tok[:, :, 15] * 100.0, 1, f_tgt_safe)
        tgt_sh = torch.gather(p_sh, 1, f_tgt_safe)
        # Signed margin from this fleet's owner perspective after removing this fleet:
        margin_without_me = f_sign * (tgt_proj8 - f_sign * f_sh)
        bal_without_me = f_sign * (tgt_bal - f_sign * f_sh)

        tok8[:, P:, 40] = _safe_norm(margin_without_me / 100.0) * f_ht_f
        # Compare at replay precision. FP16 arrival counts can turn a five-ship tie
        # into 5.00146 and flip the binary surplus flag despite unchanged orders.
        tok8[:, P:, 41] = (margin_without_me.half() > 5.0).float() * f_ht_f
        tok8[:, P:, 42] = _safe_norm(f_sh / my_tot_ships, 0.0, 2.0) * f_mask
        tok8[:, P:, 43] = _safe_norm(f_sh / (tgt_sh + 5.0), 0.0, 4.0) * f_ht_f
        tok8[:, P:, 44] = _safe_norm(bal_without_me / 100.0) * f_ht_f
        tok8[:, P:, 45] = ((margin_without_me < 0.0) & ((f_sign * tgt_proj8) > 0.0)).float() * f_ht_f  # critical capture fleet!
        tok8[:, P:, 46] = (margin_without_me > 15.0).float() * f_ht_f  # heavy overkill
        tok8[:, P:, 47] = torch.tanh(f_sh / (tgt_sh + 10.0)) * f_ht_f

    # --- 3. Enriched Global Vector (16 dims) ---
    glob8 = torch.zeros((B, GEN8_GLOB_DIM), dtype=dtype, device=dev)
    glob8[:, :GEN7_GLOB_DIM] = glob.float()
    # Replace hard step glob[1] with smooth exp(-t / 10s) opening curve (t_frac * 60s / 10s = t_frac * 6.0)
    glob8[:, 1] = torch.exp(-glob[:, 0].float() * 6.0)
    n_pl = planet_mask.float().sum(dim=1)
    glob8[:, 12] = n_pl / GEN8_MAX_PLANETS
    glob8[:, 13] = (map_diag.float() / 750.0).clamp(0.0, 2.0)
    my_pl_ships = (p_sh * p_mine * pm_f).sum(dim=1)
    en_pl_ships = (p_sh * p_enemy * pm_f).sum(dim=1)
    my_all = (glob[:, 3].float() * 500.0).clamp(min=1.0)
    en_all = (glob[:, 4].float() * 500.0).clamp(min=1.0)
    glob8[:, 14] = ((my_all - my_pl_ships) / my_all).clamp(0.0, 1.0)
    neut_prod = (p_prod * p_neut * pm_f).sum(dim=1)
    glob8[:, 15] = (neut_prod / tot_map_prod.squeeze(1)).clamp(0.0, 1.0)

    # --- 4. Static 8-Feature Surface-ETA Pairwise Edge Tensor (B, T, T, 8) ---
    # Exact surface-to-surface travel time (planets subtract both radii; fleets subtract target radius + SHIP_RADIUS)
    dx = raw_x.float().unsqueeze(2) - raw_x.float().unsqueeze(1)  # (B, T, T)
    dy = raw_y.float().unsqueeze(2) - raw_y.float().unsqueeze(1)
    dist_u = torch.sqrt((dx * dx + dy * dy).clamp(min=1e-12))

    rad_all = torch.full((B, T), float(SHIP_RADIUS), dtype=dtype, device=dev)
    rad_all[:, :P] = raw_p_rad.float()
    surf_d = (dist_u - rad_all.unsqueeze(2) - rad_all.unsqueeze(1)).clamp(min=0.0)
    spd = fleet_speed.float().clamp(min=1e-3).view(B, 1, 1)
    surf_eta = surf_d / spd  # seconds

    idx = torch.arange(T, device=dev).view(1, 1, T)
    ft_i = ftgt.unsqueeze(2)  # (B, T, 1)
    ft_j = ftgt.unsqueeze(1)  # (B, 1, T)
    is_ft = ((ft_i == idx) & (ft_i >= 0)).float()
    is_tf = is_ft.transpose(1, 2)
    eye = idx == idx.transpose(1, 2)
    same_tgt = ((ft_i >= 0) & (ft_i == ft_j) & (~eye)).float()

    mine_all = tok[:, :, 2].float()
    enemy_all = tok[:, :, 3].float()
    same_own = (mine_all.unsqueeze(2) * mine_all.unsqueeze(1)) + (enemy_all.unsqueeze(2) * enemy_all.unsqueeze(1))
    opp_own = (mine_all.unsqueeze(2) * enemy_all.unsqueeze(1)) + (enemy_all.unsqueeze(2) * mine_all.unsqueeze(1))

    # For fleet i -> planet j: ETA savings if redirected to j vs current target
    cur_eta_i = (tok[:, :, 28].float() * 20.0).unsqueeze(2)  # (B, T, 1)
    is_fleet_i = tok[:, :, 1].float().unsqueeze(2)           # (B, T, 1)
    is_pl_j = tok[:, :, 0].float().unsqueeze(1)              # (B, 1, T)
    redir_delta = is_fleet_i * is_pl_j * ((cur_eta_i - surf_eta) / 10.0).clamp(-2.0, 2.0)

    # Gen 8.6 edge features (cols 8..9; sliced to :8 automatically by Gen 8.5 checkpoints):
    # Col 8: relative arrival order vs earliest committed enemy fleet targeting planet j
    en_fl_mask = (tok[:, :, 1] > 0.5) & (tok[:, :, 3] > 0.5) & tok_mask  # (B, T)
    en_ft_eta = torch.where(
        (is_ft > 0.5) & en_fl_mask.unsqueeze(2),
        cur_eta_i.expand(-1, -1, T),
        torch.full_like(surf_eta, 99.0),
    )
    min_en_eta_j = en_ft_eta.min(dim=1).values  # (B, T)
    has_en_threat_j = (min_en_eta_j < 90.0).float().unsqueeze(1)  # (B, 1, T)
    rel_arrival = has_en_threat_j * is_pl_j * torch.tanh((min_en_eta_j.unsqueeze(1) - surf_eta) / 5.0)

    # Col 9: friendly fleet can divert to j before enemy's earliest arrival (or quick <=6s non-owned capture)
    my_fl_i = (tok[:, :, 1].float() * mine_all).unsqueeze(2)  # (B, T, 1)
    divert_race = my_fl_i * is_pl_j * torch.where(
        has_en_threat_j > 0.5,
        (surf_eta < min_en_eta_j.unsqueeze(1)).float(),
        (surf_eta <= 6.0).float() * (1.0 - mine_all.unsqueeze(1)),
    )

    pair_feat = torch.stack(
        [
            (surf_eta / 20.0).clamp(0.0, 2.0),
            (torch.log1p(surf_eta) / 3.0).clamp(0.0, 2.0),
            is_ft,
            is_tf,
            same_tgt,
            same_own,
            opp_own,
            redir_delta,
            rel_arrival,
            divert_race,
        ],
        dim=-1,
    )
    return tok8, glob8, pair_feat


def compute_gen8_sel_extra_batch(
    target_slot: torch.Tensor,      # (B,) int64 in [0..max_p-1]
    rem_ships: torch.Tensor,        # (B, T) float32 remaining ships on planets / fleet ships
    raw_ships: torch.Tensor,        # (B, T) float32 initial ships
    raw_x: torch.Tensor,            # (B, T) float32
    raw_y: torch.Tensor,            # (B, T) float32
    raw_p_rad: torch.Tensor,        # (B, max_p) float32
    raw_p_ships: torch.Tensor,      # (B, max_p) float32
    raw_p_own_sign: torch.Tensor,   # (B, max_p) float32
    ftgt: torch.Tensor,             # (B, T) int64
    sel_mask: torch.Tensor,         # (B, T) bool initial selectable sources
    used_fleet: torch.Tensor,       # (B, T) bool fleets already redirected on earlier AR sub-step
    tok8: torch.Tensor,             # (B, T, 48) float32 augmented tokens
    committed_to_tgt: torch.Tensor, # (B, max_p) float32 ships already dispatched to each target this tick
    map_diag: torch.Tensor,         # (B,) float32
    fleet_speed: torch.Tensor,      # (B,) float32
    max_p: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute rich 14-dim target-conditioned source features ``(B, T, 14)`` and dynamic ``legal_sel (B, T)``."""
    B, T = raw_x.shape
    dev = raw_x.device
    b_idx = torch.arange(B, device=dev)
    safe_t = target_slot.clamp(0, max_p - 1)
    valid_t = (target_slot >= 0) & (target_slot < max_p)

    tx = raw_x[b_idx, safe_t].unsqueeze(1)
    ty = raw_y[b_idx, safe_t].unsqueeze(1)
    tr = raw_p_rad[b_idx, safe_t].unsqueeze(1)
    t_ships = raw_p_ships[b_idx, safe_t].unsqueeze(1)
    t_sign = raw_p_own_sign[b_idx, safe_t].unsqueeze(1)
    t_need = (tok8[b_idx, safe_t, 34] * 100.0).unsqueeze(1)          # (B, 1)
    t_comm = committed_to_tgt[b_idx, safe_t].unsqueeze(1)            # (B, 1)
    rem_need = (t_need - t_comm).clamp(min=0.0)

    dx = raw_x - tx
    dy = raw_y - ty
    dist = torch.sqrt((dx * dx + dy * dy).clamp(min=0.0))
    surf_dist = (dist - tr - float(SHIP_RADIUS)).clamp(min=0.0)
    eta = surf_dist / fleet_speed.unsqueeze(1).clamp(min=1e-3)

    is_fleet_b = torch.zeros((B, T), dtype=torch.float32, device=dev)
    if T > max_p:
        is_fleet_b[:, max_p:] = 1.0

    cur_eta = tok8[:, :, 28] * 20.0
    eta_delta = torch.where(is_fleet_b > 0.5, ((cur_eta - eta) / 10.0).clamp(-2.0, 2.0), torch.zeros_like(eta))

    ftgt_safe = ftgt.clamp(0, max_p - 1)
    cur_tgt_sign = torch.gather(raw_p_own_sign, 1, ftgt_safe)
    cur_tgt_sign = torch.where((is_fleet_b > 0.5) & (ftgt >= 0), cur_tgt_sign, torch.zeros_like(cur_tgt_sign))

    src_surplus_norm = torch.where(is_fleet_b > 0.5, torch.zeros_like(eta), tok8[:, :, 35])
    cur_tgt_margin_norm = torch.where(is_fleet_b > 0.5, tok8[:, :, 40], torch.zeros_like(eta))
    rem_frac = (rem_ships / raw_ships.clamp(min=1.0)).clamp(0.0, 1.0)
    is_threatened = torch.where(is_fleet_b > 0.5, torch.zeros_like(eta), (tok8[:, :, 43] > 0.5).float())

    ex = torch.stack(
        [
            (dist / map_diag.unsqueeze(1).clamp(min=1.0)).clamp(0.0, 1.5),
            (eta / 20.0).clamp(0.0, 2.0),
            is_fleet_b,
            eta_delta,
            (rem_ships / 100.0).clamp(0.0, 5.0),
            (rem_ships / (rem_need + 5.0)).clamp(0.0, 4.0),
            cur_tgt_sign,
            t_sign.expand(B, T),
            (rem_need / 100.0).clamp(0.0, 5.0).expand(B, T),
            src_surplus_norm.clamp(0.0, 5.0),
            cur_tgt_margin_norm.clamp(-5.0, 5.0),
            rem_frac,
            (t_comm / 100.0).clamp(0.0, 5.0).expand(B, T),
            is_threatened,
        ],
        dim=-1,
    )

    legal = sel_mask.clone()
    # Planets must still have >= 1 remaining ship; fleets cannot have been redirected earlier this tick
    legal[:, :max_p] = legal[:, :max_p] & (rem_ships[:, :max_p] >= 1.0 - 1e-6)
    legal[b_idx, safe_t] = False
    if T > max_p:
        legal[:, max_p:] = legal[:, max_p:] & (~used_fleet[:, max_p:]) & (ftgt[:, max_p:] != safe_t.unsqueeze(1))
    legal = legal & valid_t.unsqueeze(1)
    return ex, legal


def _legal_target_fraction(mask: torch.Tensor) -> torch.Tensor:
    """Use the training width even when inference or replay omits padded planet slots."""
    return mask.sum(dim=1, dtype=torch.float32) / GEN8_MAX_PLANETS


def compute_dynamic_legal_targets(
    planet_mask: torch.Tensor,   # (B, P) bool
    sel_mask: torch.Tensor,      # (B, T) bool
    rem_ships: torch.Tensor,     # (B, T) float32
    used_tgt: torch.Tensor,      # (B, P) bool
    used_fleet: torch.Tensor,    # (B, T) bool
    ftgt: torch.Tensor,          # (B, T) int64
    max_p: int,
) -> torch.Tensor:
    """Return ``legal_tgt (B, P)`` for targets not yet picked that still have >= 1 legal source."""
    B, T = sel_mask.shape
    pl_avail = sel_mask[:, :max_p] & (rem_ships[:, :max_p] >= 1.0 - 1e-6)  # (B, P)
    n_pl = pl_avail.sum(dim=1, keepdim=True)  # (B, 1)
    other_pl = (n_pl - pl_avail.long()) > 0   # (B, P)

    if T > max_p:
        fl_avail = sel_mask[:, max_p:] & (~used_fleet[:, max_p:])  # (B, F)
        n_fl = fl_avail.sum(dim=1, keepdim=True)  # (B, 1)
        f_tgt = ftgt[:, max_p:]                   # (B, F)
        # Count available fleets currently targeting each planet slot j
        p_idx = torch.arange(max_p, device=sel_mask.device).view(1, max_p, 1)
        same_fl = (fl_avail.unsqueeze(1) & (f_tgt.unsqueeze(1) == p_idx)).sum(dim=-1)  # (B, P)
        other_fl = (n_fl - same_fl) > 0
        has_src = other_pl | other_fl
    else:
        has_src = other_pl

    return planet_mask & (~used_tgt) & has_src


class GalconGen8Transformer(nn.Module):
    """Gen 8 Edge-Bias Relational Transformer with Decoupled Autoregressive Multi-Target Decoder."""

    def __init__(
        self,
        *,
        token_dim: int = GEN8_TOKEN_DIM,
        glob_dim: int = GEN8_GLOB_DIM,
        pair_dim: int = GEN8_PAIR_DIM,
        sel_extra_dim: int = GEN8_SEL_EXTRA_DIM,
        d_model: int = 160,
        n_heads: int = 5,
        n_layers: int = 5,
        dim_ff: int = 320,
        num_pct_buckets: int = GEN8_NUM_PCT_BUCKETS,
        num_val_queries: int = 4,
        max_suborders: int = GEN8_MAX_SUBORDERS,
        dropout: float = 0.0,
        per_layer_pair_bias: bool = False,
        midgame_k_max: int = GEN8_MIDGAME_K_MAX,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.pair_dim = int(pair_dim)
        self.per_layer_pair_bias = bool(per_layer_pair_bias)
        self.midgame_k_max = max(1, min(int(max_suborders), int(midgame_k_max)))
        self.num_pct_buckets = int(num_pct_buckets)
        self.max_suborders = int(max_suborders)
        self.config: Dict[str, Any] = {
            "model_class": "GalconGen8Transformer",
            "token_dim": int(token_dim),
            "glob_dim": int(glob_dim),
            "pair_dim": int(pair_dim),
            "sel_extra_dim": int(sel_extra_dim),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "dim_ff": int(dim_ff),
            "num_pct_buckets": int(num_pct_buckets),
            "num_val_queries": int(num_val_queries),
            "max_suborders": int(max_suborders),
            "dropout": float(dropout),
            "per_layer_pair_bias": bool(per_layer_pair_bias),
            "midgame_k_max": int(self.midgame_k_max),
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

        # Pairwise edge-bias MLP: shared (Gen 8.5) OR per-layer (Gen 8.6 -> L*H heads)
        if self.per_layer_pair_bias:
            self.pair_mlp = nn.Sequential(
                nn.Linear(pair_dim, 24),
                nn.SiLU(),
                nn.Linear(24, n_layers * n_heads),
            )
            self.w_cls_to_ent = nn.Parameter(torch.zeros(n_layers, n_heads))
            self.w_ent_to_cls = nn.Parameter(torch.zeros(n_layers, n_heads))
        else:
            self.pair_mlp = nn.Sequential(
                nn.Linear(pair_dim, 16),
                nn.SiLU(),
                nn.Linear(16, n_heads),
            )
            self.w_cls_to_ent = nn.Parameter(torch.zeros(n_heads))
            self.w_ent_to_cls = nn.Parameter(torch.zeros(n_heads))

        self.layers = nn.ModuleList(
            [Gen7RelationalBlock(d_model, n_heads, dim_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Autoregressive sub-order step context (step k embedding + dynamic ship summary)
        self.step_emb = nn.Embedding(max(4, max_suborders + 1), d_model)
        self.step_ctx_proj = nn.Linear(4, d_model)

        # Head 1: Decoupled Binary ACT / STOP Gate (sees [CLS_k, max_pool(legal_P), mean_pool(legal_P)])
        self.act_gate_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        # Neutral k=0 prior (~55% act) and selective k=1,2 prior (prevents multi-order spam on init)
        init_gate_b = torch.zeros(max(4, max_suborders + 1), dtype=torch.float32)
        init_gate_b[0] = 0.20
        if init_gate_b.numel() > 1:
            init_gate_b[1] = -0.80
        if init_gate_b.numel() > 2:
            init_gate_b[2:] = -1.20
        self.step_gate_bias = nn.Parameter(init_gate_b)

        # Head 2: Pure P-way target planet scorer (completely decoupled from HOLD)
        self.tgt_head = nn.Sequential(
            nn.Linear(d_model * 2 + 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        # Head 3: Decoupled Primary Categorical (prim_head) != Secondary Bernoulli (sec_head)
        self.sel_own_proj = nn.Linear(d_model, d_model)
        self.sel_tgt_proj = nn.Linear(d_model, d_model, bias=False)
        self.sel_prod_proj = nn.Linear(d_model, d_model, bias=False)
        self.sel_ex_proj = nn.Linear(sel_extra_dim, d_model, bias=False)
        self.sel_step_proj = nn.Linear(d_model, d_model, bias=False)

        self.prim_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.sec_head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        # Separate planet (-1.5) vs fleet (-2.5) secondary selection biases to prevent redirect spam!
        nn.init.constant_(self.sec_head[-1].bias, -1.5)
        self.sec_fleet_bias = nn.Parameter(torch.tensor(-1.0))  # total fleet bias = -2.5

        # Head 4: Target + Primary-Source conditioned send percent (20 buckets: 5%..100%)
        self.pct_head = nn.Sequential(
            nn.Linear(d_model * 3 + sel_extra_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_pct_buckets),
        )

        # Head 5: Multi-Query Attention Pooling + [CLS] -> 3-Class WDL Value Head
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

        # Training-only KataGo auxiliary foresight heads (stripped at inference!)
        self.aux_own_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, len(GEN8_AUX_HORIZONS) * 3),
        )
        self.aux_prod_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, len(GEN8_AUX_HORIZONS)),
        )
        self.aux_margin_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, len(GEN8_MARGIN_HORIZONS) * 2),
        )
        for h_mod in (self.aux_own_head, self.aux_prod_head, self.aux_margin_head):
            nn.init.normal_(h_mod[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(h_mod[-1].bias)

    def _build_attn_bias(self, pair_feat: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        """Build attention bias ``(B, H, 1+T, 1+T)`` (shared) or ``(B, L, H, 1+T, 1+T)`` (per-layer)."""
        B, T, _, pf_d = pair_feat.shape
        pf = pair_feat if pf_d == self.pair_dim else pair_feat[..., : self.pair_dim]
        H = self.n_heads
        if self.per_layer_pair_bias:
            L = self.n_layers
            if (not torch.is_grad_enabled()) and pf.device.type == "cpu" and (B * T * T > 12000):
                # Keep pair_mlp working set L2-cache resident on CPU (2.5x faster, bit-exact 0.0 diff)
                chunk = max(1, min(B, 5000 // max(1, T * T)))
                dtype = pf.dtype
                full_bias = pf.new_zeros((L, B, H, T + 1, T + 1))
                for b0 in range(0, B, chunk):
                    b1 = min(B, b0 + chunk)
                    eb = self.pair_mlp(pf[b0:b1]).view(b1 - b0, T, T, L, H).permute(3, 0, 4, 1, 2)
                    full_bias[:, b0:b1, :, 1:, 1:] = eb
            elif pf.device.type == "privateuseone":
                # DirectML drops non-contiguous 5D column slice writes ([:, :, :, 1:, 0]); build via torch.cat
                ent_bias = self.pair_mlp(pf).view(B, T, T, L, H).permute(3, 0, 4, 1, 2)
                dtype = ent_bias.dtype
                z0 = ent_bias.new_zeros((L, B, H, 1, 1))
                c2e = self.w_cls_to_ent.to(dtype).view(L, 1, H, 1, 1).expand(L, B, H, 1, T)
                e2c = self.w_ent_to_cls.to(dtype).view(L, 1, H, 1, 1).expand(L, B, H, T, 1)
                full_bias = torch.cat([torch.cat([z0, c2e], dim=-1), torch.cat([e2c, ent_bias], dim=-1)], dim=-2)
                mask_val = -1e4 if dtype == torch.float16 else -1e9
                pad_f = (1.0 - tok_mask.to(dtype)) * mask_val
                pad_col = torch.cat([ent_bias.new_zeros((1, B, 1, 1, 1)), pad_f.view(1, B, 1, 1, T)], dim=-1)
                return full_bias + pad_col
            else:
                ent_bias = self.pair_mlp(pf).view(B, T, T, L, H).permute(3, 0, 4, 1, 2)  # (L, B, H, T, T)
                dtype = ent_bias.dtype
                full_bias = ent_bias.new_zeros((L, B, H, T + 1, T + 1))
                full_bias[:, :, :, 1:, 1:] = ent_bias
            full_bias[:, :, :, 0, 1:] = self.w_cls_to_ent.to(dtype).view(L, 1, H, 1)
            full_bias[:, :, :, 1:, 0] = self.w_ent_to_cls.to(dtype).view(L, 1, H, 1)
            if not (tok_mask.device.type == "cpu" and bool(tok_mask.all())):
                mask_val = -1e4 if dtype == torch.float16 else -1e9
                if torch.is_grad_enabled():
                    pad_ent = ~tok_mask
                    full_bias[:, :, :, :, 1:] = full_bias[:, :, :, :, 1:].masked_fill(
                        pad_ent[None, :, None, None, :], mask_val
                    )
                else:
                    pad_ent = ~tok_mask
                    full_bias[:, :, :, :, 1:].masked_fill_(pad_ent[None, :, None, None, :], mask_val)
            return full_bias

        ent_bias = self.pair_mlp(pf).permute(0, 3, 1, 2)  # (B, H, T, T)
        dtype = ent_bias.dtype

        if pf.device.type == "privateuseone":
            z0 = ent_bias.new_zeros((B, H, 1, 1))
            c2e = self.w_cls_to_ent.to(dtype).view(1, H, 1, 1).expand(B, H, 1, T)
            e2c = self.w_ent_to_cls.to(dtype).view(1, H, 1, 1).expand(B, H, T, 1)
            full_bias = torch.cat([torch.cat([z0, c2e], dim=-1), torch.cat([e2c, ent_bias], dim=-1)], dim=-2)
            mask_val = -1e4 if dtype == torch.float16 else -1e9
            pad_f = (1.0 - tok_mask.to(dtype)) * mask_val
            pad_col = torch.cat([ent_bias.new_zeros((B, 1, 1, 1)), pad_f.view(B, 1, 1, T)], dim=-1)
            return full_bias + pad_col

        full_bias = ent_bias.new_zeros((B, H, T + 1, T + 1))
        full_bias[:, :, 1:, 1:] = ent_bias
        full_bias[:, :, 0, 1:] = self.w_cls_to_ent.to(dtype).view(1, H, 1)
        full_bias[:, :, 1:, 0] = self.w_ent_to_cls.to(dtype).view(1, H, 1)

        if not (tok_mask.device.type == "cpu" and bool(tok_mask.all())):
            mask_val = -1e4 if dtype == torch.float16 else -1e9
            if torch.is_grad_enabled():
                pad_ent = ~tok_mask
                full_bias[:, :, :, 1:] = full_bias[:, :, :, 1:].masked_fill(pad_ent[:, None, None, :], mask_val)
            else:
                pad_ent = ~tok_mask
                full_bias[:, :, :, 1:].masked_fill_(pad_ent[:, None, None, :], mask_val)
        return full_bias

    def encode(
        self,
        tok8: torch.Tensor,
        pair_feat: torch.Tensor,
        glob8: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode ``[CLS] + planets + fleets`` -> ``(h_cls (B, D), h_ent (B, T, D))``."""
        cls_emb = self.glob_in(glob8).unsqueeze(1) + self.cls_token
        ent_emb = self.tok_in(tok8)
        x = torch.cat([cls_emb, ent_emb], dim=1)
        attn_bias = self._build_attn_bias(pair_feat, tok_mask)
        if self.per_layer_pair_bias:
            for li, layer in enumerate(self.layers):
                x = layer(x, attn_bias[li])
        else:
            for layer in self.layers:
                x = layer(x, attn_bias)
        x = self.final_norm(x)
        return x[:, 0], x[:, 1:]

    def make_step_cls(
        self,
        h_cls: torch.Tensor,
        step_k: int,
        step_summary: torch.Tensor,  # (B, 4) float32
    ) -> torch.Tensor:
        k_idx = min(int(step_k), self.step_emb.num_embeddings - 1)
        return h_cls + self.step_emb.weight[k_idx].unsqueeze(0) + self.step_ctx_proj(step_summary.to(h_cls.dtype))

    def decode_gate_and_target(
        self,
        h_cls_k: torch.Tensor,           # (B, D)
        h_ent: torch.Tensor,             # (B, T, D)
        planet_mask: torch.Tensor,       # (B, P) bool
        legal_target_mask: torch.Tensor, # (B, P) bool
        step_k: int,
        committed_to_tgt: Optional[torch.Tensor] = None,  # (B, P) float32
        used_tgt: Optional[torch.Tensor] = None,          # (B, P) bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return decoupled ``(gate_logit (B,), tgt_logits (B, P))``."""
        B, P = planet_mask.shape
        hp = h_ent[:, :P]
        eff_mask = planet_mask & legal_target_mask
        eff_f = eff_mask.to(hp.dtype).unsqueeze(-1)  # (B, P, 1)
        any_legal = eff_mask.any(dim=-1)

        # Max-pool and mean-pool strictly over legal remaining targets -> gate sees local urgency!
        neg_big = torch.full_like(hp, -1e4 if hp.dtype == torch.float16 else -1e9)
        hp_legal_max = torch.where(eff_mask.unsqueeze(-1), hp, neg_big).max(dim=1).values
        hp_legal_max = torch.where(any_legal.unsqueeze(-1), hp_legal_max, torch.zeros_like(hp_legal_max))
        hp_legal_mean = (hp * eff_f).sum(dim=1) / eff_f.sum(dim=1).clamp(min=1.0)

        k_idx = min(int(step_k), self.step_gate_bias.numel() - 1)
        gate_logit = self.act_gate_head(torch.cat([h_cls_k, hp_legal_max, hp_legal_mean], dim=-1)).squeeze(-1)
        gate_logit = gate_logit + self.step_gate_bias[k_idx]
        gate_logit = torch.where(any_legal, gate_logit, torch.full_like(gate_logit, -20.0))

        comm_col = (
            (committed_to_tgt / 100.0).clamp(0.0, 5.0).unsqueeze(-1).to(hp.dtype)
            if committed_to_tgt is not None
            else torch.zeros((B, P, 1), dtype=hp.dtype, device=hp.device)
        )
        used_col = (
            used_tgt.to(hp.dtype).unsqueeze(-1)
            if used_tgt is not None
            else torch.zeros((B, P, 1), dtype=hp.dtype, device=hp.device)
        )
        tgt_in = torch.cat([hp, h_cls_k.unsqueeze(1).expand(B, P, -1), comm_col, used_col], dim=-1)
        tgt_logits = self.tgt_head(tgt_in).squeeze(-1)
        mask_val = -1e4 if tgt_logits.dtype == torch.float16 else -1e9
        tgt_logits = tgt_logits.masked_fill(~eff_mask, mask_val)
        return gate_logit, tgt_logits

    def decode_sources(
        self,
        h_cls_k: torch.Tensor,        # (B, D)
        h_ent: torch.Tensor,          # (B, T, D)
        target_slot: torch.Tensor,    # (B,) int64
        sel_extra: torch.Tensor,      # (B, T, 14)
        legal_sel: torch.Tensor,      # (B, T) bool
        max_p: int,
        *,
        h_own: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return decoupled ``(prim_logits (B, T), sec_logits (B, T))``."""
        B, T, _ = h_ent.shape
        safe_slot = target_slot.clamp(0, T - 1)
        h_tgt = h_ent[torch.arange(B, device=h_ent.device), safe_slot]

        own_proj = h_own if h_own is not None else self.sel_own_proj(h_ent)
        pair = (
            own_proj
            + self.sel_tgt_proj(h_tgt).unsqueeze(1)
            + self.sel_prod_proj(h_ent * h_tgt.unsqueeze(1))
            + self.sel_ex_proj(sel_extra.to(h_ent.dtype))
            + self.sel_step_proj(h_cls_k).unsqueeze(1)
        )
        prim_logits = self.prim_head(pair).squeeze(-1)
        sec_logits = self.sec_head(pair).squeeze(-1)
        if T > max_p:
            sec_logits = torch.cat(
                [sec_logits[:, :max_p], sec_logits[:, max_p:] + self.sec_fleet_bias.to(sec_logits.dtype)],
                dim=1,
            )
        mask_val = -1e4 if prim_logits.dtype == torch.float16 else -1e9
        prim_logits = prim_logits.masked_fill(~legal_sel, mask_val)
        sec_logits = sec_logits.masked_fill(~legal_sel, -20.0)
        return prim_logits, sec_logits

    def decode_pct(
        self,
        h_cls_k: torch.Tensor,       # (B, D)
        h_ent: torch.Tensor,         # (B, T, D)
        target_slot: torch.Tensor,   # (B,) int64
        prim_slot: torch.Tensor,     # (B,) int64
        sel_extra: torch.Tensor,     # (B, T, 14)
    ) -> torch.Tensor:
        """Compute primary+target-conditioned ``pct_logits (B, 20)``."""
        B, T, _ = h_ent.shape
        b_idx = torch.arange(B, device=h_ent.device)
        h_tgt = h_ent[b_idx, target_slot.clamp(0, T - 1)]
        h_prim = h_ent[b_idx, prim_slot.clamp(0, T - 1)]
        ex_prim = sel_extra[b_idx, prim_slot.clamp(0, T - 1)].to(h_ent.dtype)
        return self.pct_head(torch.cat([h_tgt, h_prim, h_cls_k, ex_prim], dim=-1))

    def decode_wdl_logits(
        self,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, _, D = h_ent.shape
        k = self.val_key(h_ent)
        v = self.val_val(h_ent)
        q_logits = torch.einsum("qd,btd->bqt", self.val_queries.to(k.dtype), k) * (D ** -0.5)
        if not (tok_mask.device.type == "cpu" and bool(tok_mask.all())):
            mask_val = -1e4 if q_logits.dtype == torch.float16 else -1e9
            q_logits = q_logits.masked_fill(~tok_mask.unsqueeze(1), mask_val)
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

    def decode_aux(
        self,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        max_p: int,
        *,
        detach_trunk: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training-only KataGo foresight heads -> ``(own (B,P,3,3), prod (B,3), margin (B,4,2))``."""
        hp = h_ent[:, :max_p]
        hc = h_cls
        if detach_trunk:
            hp = hp.detach()
            hc = hc.detach()
        own = self.aux_own_head(hp).view(hp.shape[0], hp.shape[1], len(GEN8_AUX_HORIZONS), 3)
        prod = self.aux_prod_head(hc)
        margin = torch.tanh(self.aux_margin_head(hc).view(hc.shape[0], len(GEN8_MARGIN_HORIZONS), 2))
        return own, prod, margin


def _is_gen8_aux_key(key: str) -> bool:
    return (
        key.startswith("aux_own_head.")
        or key.startswith("aux_prod_head.")
        or key.startswith("aux_margin_head.")
    )


def load_gen8_state_dict(model: GalconGen8Transformer, state_dict: Dict[str, torch.Tensor]) -> bool:
    """Load Gen 8 weights strictly on core keys while tolerating absent training-only aux keys."""
    res = model.load_state_dict(state_dict, strict=False)
    bad_missing = [k for k in res.missing_keys if not _is_gen8_aux_key(k)]
    bad_unexpected = [k for k in res.unexpected_keys if not _is_gen8_aux_key(k)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Gen 8 state_dict mismatch: missing={bad_missing[:8]} unexpected={bad_unexpected[:8]}"
        )
    return len(res.missing_keys) == 0


def build_galcon_gen8_transformer(
    *,
    d_model: int = 160,
    n_heads: int = 5,
    n_layers: int = 5,
    dim_ff: int = 320,
    pair_dim: int = GEN8_PAIR_DIM,
    per_layer_pair_bias: bool = False,
    midgame_k_max: int = GEN8_MIDGAME_K_MAX,
    dropout: float = 0.0,
) -> GalconGen8Transformer:
    return GalconGen8Transformer(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dim_ff=dim_ff,
        pair_dim=pair_dim,
        per_layer_pair_bias=per_layer_pair_bias,
        midgame_k_max=midgame_k_max,
        dropout=dropout,
    )


def save_gen8_checkpoint(
    path: str | Path,
    model: GalconGen8Transformer,
    *,
    opening_model: Optional[GalconGen8Transformer] = None,
    opening_swap_t: float = GEN8_OPENING_SWAP_T,
    meta: Optional[Dict[str, Any]] = None,
    fp16: bool = False,
    include_aux: bool = False,
) -> Path:
    def _pack_sd(m: GalconGen8Transformer) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in m.state_dict().items():
            if not include_aux and _is_gen8_aux_key(k):
                continue
            t = v.detach().cpu()
            if fp16 and t.is_floating_point():
                t = t.half()
            out[k] = t
        return out

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": "galcon_gen8_v2" if opening_model is not None else "galcon_gen8_v1",
        "model_config": dict(model.config),
        "model_state_dict": _pack_sd(model),
        "opening_swap_t": float(opening_swap_t),
        "meta": dict(meta or {}),
    }
    if opening_model is not None:
        payload["opening_model_config"] = dict(opening_model.config)
        payload["opening_state_dict"] = _pack_sd(opening_model)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    torch.save(payload, str(tmp))
    tmp.replace(p)
    return p


def is_gen8_checkpoint(path: str | Path) -> bool:
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        return isinstance(ck, dict) and str(ck.get("format", "")).startswith("galcon_gen8")
    except Exception:
        return False


def load_gen8_full_bundle(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Tuple[GalconGen8Transformer, Optional[GalconGen8Transformer], float, Dict[str, Any]]:
    """Load ``(main_model, opening_model, opening_swap_t, meta)`` from a Gen 8 v1/v2 checkpoint."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"])
    cfg.pop("model_class", None)
    main_model = GalconGen8Transformer(**cfg)
    load_gen8_state_dict(main_model, ck["model_state_dict"])
    main_model.to(device)
    main_model.eval()

    opening_model: Optional[GalconGen8Transformer] = None
    if ck.get("opening_state_dict") is not None:
        ocfg = dict(ck.get("opening_model_config", ck["model_config"]))
        ocfg.pop("model_class", None)
        opening_model = GalconGen8Transformer(**ocfg)
        load_gen8_state_dict(opening_model, ck["opening_state_dict"])
        opening_model.to(device)
        opening_model.eval()

    swap_t = float(ck.get("opening_swap_t", GEN8_OPENING_SWAP_T))
    return main_model, opening_model, swap_t, dict(ck.get("meta", {}))


def load_gen8_bundle(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Tuple[GalconGen8Transformer, Dict[str, Any]]:
    main_model, _, _, meta = load_gen8_full_bundle(path, device=device)
    return main_model, meta


def _enc7_to_batch_tensors(
    encs: Sequence[EncodedGen7State],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    B = len(encs)
    max_p = max(len(e.planet_ids) for e in encs)
    max_f = max(len(e.fleet_ids) for e in encs)
    max_t = max_p + max_f
    tok = np.zeros((B, max_t, GEN7_TOKEN_DIM), dtype=np.float32)
    coords = np.zeros((B, max_t, 2), dtype=np.float32)
    ftgt = np.full((B, max_t), -1, dtype=np.int64)
    sel_mask = np.zeros((B, max_t), dtype=np.bool_)
    tok_mask = np.zeros((B, max_t), dtype=np.bool_)
    planet_mask = np.zeros((B, max_p), dtype=np.bool_)
    legal_tgt = np.zeros((B, max_p), dtype=np.bool_)
    glob = np.empty((B, GEN7_GLOB_DIM), dtype=np.float32)
    raw_ships = np.zeros((B, max_t), dtype=np.float32)
    raw_x = np.zeros((B, max_t), dtype=np.float32)
    raw_y = np.zeros((B, max_t), dtype=np.float32)
    raw_p_rad = np.zeros((B, max_p), dtype=np.float32)
    raw_p_ships = np.zeros((B, max_p), dtype=np.float32)
    raw_p_own_sign = np.zeros((B, max_p), dtype=np.float32)
    map_diag = np.empty(B, dtype=np.float32)
    fleet_speed = np.empty(B, dtype=np.float32)

    for i, e in enumerate(encs):
        pc = len(e.planet_ids)
        fc = len(e.fleet_ids)
        tok[i, :pc] = e.tok[:pc]
        coords[i, :pc] = e.coords[:pc]
        sel_mask[i, :pc] = e.sel_mask[:pc]
        tok_mask[i, :pc] = True
        planet_mask[i, :pc] = True
        legal_tgt[i, :pc] = e.legal_targets
        raw_ships[i, :pc] = e.raw_ships[:pc]
        raw_x[i, :pc] = e.raw_x[:pc]
        raw_y[i, :pc] = e.raw_y[:pc]
        raw_p_rad[i, :pc] = e.raw_p_rad
        raw_p_ships[i, :pc] = e.raw_p_ships
        raw_p_own_sign[i, :pc] = e.raw_p_own_sign
        if fc > 0:
            tok[i, max_p : max_p + fc] = e.tok[pc : pc + fc]
            coords[i, max_p : max_p + fc] = e.coords[pc : pc + fc]
            ftgt[i, max_p : max_p + fc] = e.ftgt[pc : pc + fc]
            sel_mask[i, max_p : max_p + fc] = e.sel_mask[pc : pc + fc]
            tok_mask[i, max_p : max_p + fc] = True
            raw_ships[i, max_p : max_p + fc] = e.raw_ships[pc : pc + fc]
            raw_x[i, max_p : max_p + fc] = e.raw_x[pc : pc + fc]
            raw_y[i, max_p : max_p + fc] = e.raw_y[pc : pc + fc]
        glob[i] = e.glob
        map_diag[i] = float(e.map_diag)
        fleet_speed[i] = float(e.fleet_speed)

    return {
        "tok": torch.from_numpy(tok).to(device),
        "coords": torch.from_numpy(coords).to(device),
        "ftgt": torch.from_numpy(ftgt).to(device),
        "sel_mask": torch.from_numpy(sel_mask).to(device),
        "tok_mask": torch.from_numpy(tok_mask).to(device),
        "planet_mask": torch.from_numpy(planet_mask).to(device),
        "legal_tgt": torch.from_numpy(legal_tgt).to(device),
        "glob": torch.from_numpy(glob).to(device),
        "raw_ships": torch.from_numpy(raw_ships).to(device),
        "raw_x": torch.from_numpy(raw_x).to(device),
        "raw_y": torch.from_numpy(raw_y).to(device),
        "raw_p_rad": torch.from_numpy(raw_p_rad).to(device),
        "raw_p_ships": torch.from_numpy(raw_p_ships).to(device),
        "raw_p_own_sign": torch.from_numpy(raw_p_own_sign).to(device),
        "map_diag": torch.from_numpy(map_diag).to(device),
        "fleet_speed": torch.from_numpy(fleet_speed).to(device),
        "max_p": max_p,
        "max_f": max_f,
    }


def _extract_gen8_cpp_one(
    sim: GalconSim,
    player: int,
    mirror_x: bool,
    mirror_y: bool,
) -> EncodedGen7State:
    """Use C++ ``sim_extract_gen7_batch`` for single-state inference when available, else Python fallback."""
    if not (HAS_FAST_SIM_CPP and _LIB is not None and FastGalconCppSim.can_represent(sim)):
        return extract_gen7_state(sim, player, mirror_x=mirror_x, mirror_y=mirror_y)

    csim = FastGalconCppSim.from_sim(sim)
    try:
        p_ids = sorted(sim.planets.keys())[:GEN8_MAX_PLANETS]
        mp = max(1, len(p_ids))
        mf = min(GEN8_MAX_FLEETS, max(1, len(sim.fleets)))
        mt = mp + mf
        c_ptrs = (ctypes.c_void_p * 1)(csim._require_handle())
        pl_arr = np.array([int(player)], dtype=np.int32)
        mx_arr = np.array([1 if mirror_x else 0], dtype=np.int32)
        my_arr = np.array([1 if mirror_y else 0], dtype=np.int32)

        out_tok = np.zeros((1, mt, GEN7_TOKEN_DIM), dtype=np.float32)
        out_coords = np.zeros((1, mt, 2), dtype=np.float32)
        out_ftgt = np.full((1, mt), -1, dtype=np.int32)
        out_sel = np.zeros((1, mt), dtype=np.uint8)
        out_tmask = np.zeros((1, mt), dtype=np.uint8)
        out_pmask = np.zeros((1, mp), dtype=np.uint8)
        out_ltgt = np.zeros((1, mp), dtype=np.uint8)
        out_glob = np.zeros((1, GEN7_GLOB_DIM), dtype=np.float32)
        out_rsh = np.zeros((1, mt), dtype=np.float32)
        out_rx = np.zeros((1, mt), dtype=np.float32)
        out_ry = np.zeros((1, mt), dtype=np.float32)
        out_prad = np.zeros((1, mp), dtype=np.float32)
        out_psh = np.zeros((1, mp), dtype=np.float32)
        out_pown = np.zeros((1, mp), dtype=np.float32)
        out_fids = np.zeros((1, mf), dtype=np.int32)
        out_pc = np.zeros(1, dtype=np.int32)
        out_fc = np.zeros(1, dtype=np.int32)

        _LIB.sim_extract_gen7_batch(
            0, 1, ctypes.addressof(c_ptrs),
            pl_arr.ctypes.data, mx_arr.ctypes.data, my_arr.ctypes.data,
            mp, mf,
            out_tok.ctypes.data, out_coords.ctypes.data, out_ftgt.ctypes.data,
            out_sel.ctypes.data, out_tmask.ctypes.data, out_pmask.ctypes.data, out_ltgt.ctypes.data,
            out_glob.ctypes.data, out_rsh.ctypes.data, out_rx.ctypes.data, out_ry.ctypes.data,
            out_prad.ctypes.data, out_psh.ctypes.data, out_pown.ctypes.data,
            out_fids.ctypes.data, out_pc.ctypes.data, out_fc.ctypes.data,
        )
        pc = int(out_pc[0])
        fc = int(out_fc[0])
        # The shared Gen 7 extractor divides by its buffer width (mf), which is compact here.
        out_glob[0, 11] = fc / GEN8_MAX_FLEETS
        tn = pc + fc
        tok_c = np.concatenate([out_tok[0, :pc], out_tok[0, mp : mp + fc]], axis=0) if fc > 0 else out_tok[0, :pc].copy()
        crd_c = np.concatenate([out_coords[0, :pc], out_coords[0, mp : mp + fc]], axis=0) if fc > 0 else out_coords[0, :pc].copy()
        ftg_c = np.concatenate([out_ftgt[0, :pc], out_ftgt[0, mp : mp + fc]], axis=0) if fc > 0 else out_ftgt[0, :pc].copy()
        sel_c = (np.concatenate([out_sel[0, :pc], out_sel[0, mp : mp + fc]], axis=0) if fc > 0 else out_sel[0, :pc]).astype(np.bool_)
        rsh_c = np.concatenate([out_rsh[0, :pc], out_rsh[0, mp : mp + fc]], axis=0) if fc > 0 else out_rsh[0, :pc].copy()
        rx_c = np.concatenate([out_rx[0, :pc], out_rx[0, mp : mp + fc]], axis=0) if fc > 0 else out_rx[0, :pc].copy()
        ry_c = np.concatenate([out_ry[0, :pc], out_ry[0, mp : mp + fc]], axis=0) if fc > 0 else out_ry[0, :pc].copy()
        assert tok_c.shape[0] == tn
        diag = max(1.0, math.hypot(max(1.0, float(sim.width)), max(1.0, float(sim.height))))
        return EncodedGen7State(
            player=int(player),
            planet_ids=p_ids[:pc],
            fleet_ids=[int(out_fids[0, k]) for k in range(fc)],
            tok=tok_c,
            coords=crd_c,
            ftgt=ftg_c,
            sel_mask=sel_c,
            legal_targets=out_ltgt[0, :pc].astype(np.bool_).copy(),
            glob=out_glob[0].copy(),
            raw_ships=rsh_c,
            raw_x=rx_c,
            raw_y=ry_c,
            raw_p_rad=out_prad[0, :pc].copy(),
            raw_p_ships=out_psh[0, :pc].copy(),
            raw_p_own_sign=out_pown[0, :pc].copy(),
            map_diag=diag,
            fleet_speed=max(1e-3, float(sim.fleet_speed)),
            allow_redirect=bool(sim.allow_redirect),
        )
    finally:
        csim.close()


def decode_gen8_suborders_to_orders(
    sim: GalconSim,
    enc: EncodedGen7State,
    suborders: Sequence[Tuple[int, int, np.ndarray]],
) -> List[Order]:
    """Convert a sequence of ``(tgt_slot, pct_bucket, sel_bits)`` into ``List[Order]``."""
    p_cnt = len(enc.planet_ids)
    rem_ships = enc.raw_ships[:p_cnt].astype(np.float64).copy()
    used_f = np.zeros(len(enc.fleet_ids), dtype=np.bool_)
    orders: List[Order] = []

    for tgt_slot, pct_bucket, sel_bits in suborders:
        if tgt_slot < 0 or tgt_slot >= p_cnt:
            continue
        dst_id = enc.planet_ids[tgt_slot]
        pct = max(5, min(100, (int(pct_bucket) + 1) * 5))
        for i in range(p_cnt):
            if i == tgt_slot or not sel_bits[i]:
                continue
            sent = float(math.floor(rem_ships[i] * pct / 100.0 + 0.5))
            if sent >= 1.0 - 1e-9 and rem_ships[i] >= 1.0 - 1e-9:
                orders.append(SendOrder(src_id=enc.planet_ids[i], dst_id=dst_id, percent=pct))
                rem_ships[i] = max(0.0, rem_ships[i] - sent)
        if sim.allow_redirect:
            for k, fid in enumerate(enc.fleet_ids):
                if used_f[k] or not sel_bits[p_cnt + k]:
                    continue
                fl = sim.fleets.get(fid)
                if fl is not None and fl.owner == enc.player and fl.target != dst_id:
                    orders.append(RedirOrder(fleet_id=fid, dst_id=dst_id))
                    used_f[k] = True
    return orders


def orders_to_gen8_suborders(
    enc: EncodedGen7State,
    orders: Sequence[Order],
    *,
    k_max: int = GEN8_MAX_SUBORDERS,
) -> List[Tuple[int, int, np.ndarray]]:
    """Group an arbitrary ``List[Order]`` by destination planet into up to ``k_max`` Gen 8 sub-orders."""
    p_cnt = len(enc.planet_ids)
    f_cnt = len(enc.fleet_ids)
    tn = p_cnt + f_cnt
    pid_to_slot = {pid: i for i, pid in enumerate(enc.planet_ids)}
    fid_to_slot = {fid: p_cnt + k for k, fid in enumerate(enc.fleet_ids)}

    grouped: Dict[int, Tuple[List[int], List[int], List[int]]] = {}
    order_dsts: List[int] = []
    for o in orders:
        dst_slot = pid_to_slot.get(int(o.dst_id), -1)
        if dst_slot < 0:
            continue
        if dst_slot not in grouped:
            if len(order_dsts) >= k_max:
                continue
            grouped[dst_slot] = ([], [], [])
            order_dsts.append(dst_slot)
        src_l, pct_l, fl_l = grouped[dst_slot]
        if isinstance(o, SendOrder):
            s_slot = pid_to_slot.get(int(o.src_id), -1)
            if 0 <= s_slot < p_cnt and s_slot != dst_slot:
                src_l.append(s_slot)
                pct_l.append(int(o.percent))
        elif isinstance(o, RedirOrder):
            f_slot = fid_to_slot.get(int(o.fleet_id), -1)
            if p_cnt <= f_slot < tn:
                fl_l.append(f_slot)

    out: List[Tuple[int, int, np.ndarray]] = []
    for dst_slot in order_dsts:
        src_l, pct_l, fl_l = grouped[dst_slot]
        sel = np.zeros(tn, dtype=np.bool_)
        for s in src_l:
            sel[s] = True
        for f in fl_l:
            sel[f] = True
        if not np.any(sel):
            continue
        if pct_l:
            # Ship-weighted mean percent quantized to nearest 5% bucket
            w_sum = sum(max(1.0, float(enc.raw_ships[s])) for s in src_l)
            avg_pct = sum(max(1.0, float(enc.raw_ships[s])) * p for s, p in zip(src_l, pct_l)) / max(1.0, w_sum)
            pb = max(0, min(GEN8_NUM_PCT_BUCKETS - 1, int(round(avg_pct / 5.0)) - 1))
        else:
            pb = 9  # 50% default for redirect-only sub-order
        out.append((dst_slot, pb, sel))
    return out


class GalconGen8Agent:
    """Fast Pure-Neural Autoregressive Multi-Target CPU/GPU Inference Agent for ``GalconGen8Transformer``."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        *,
        model: Optional[GalconGen8Transformer] = None,
        opening_model: Optional[GalconGen8Transformer] = None,
        opening_swap_t: float = GEN8_OPENING_SWAP_T,
        gate_bias: float = 0.0,
        gate_threshold: float = GEN8_DEFAULT_GATE_THRESHOLD,
        sel_threshold: float = GEN8_DEFAULT_SEL_THRESHOLD,
        redir_threshold: float = GEN8_DEFAULT_REDIR_THRESHOLD,
        opening_k_max: int = GEN8_OPENING_K_MAX,
        midgame_k_max: Optional[int] = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if isinstance(device, str) and device.lower() == "dml":
            import torch_directml

            self.device = torch_directml.device()
        else:
            self.device = torch.device(device)
        self.gate_bias = float(gate_bias)
        self.gate_threshold = float(gate_threshold)
        self.sel_threshold = float(sel_threshold)
        self.redir_threshold = float(redir_threshold)
        self.opening_k_max = max(1, min(GEN8_MAX_SUBORDERS, int(opening_k_max)))
        self.opening_swap_t = float(opening_swap_t)
        self._mirror_cache: Dict[Tuple[object, ...], Tuple[bool, bool]] = {}

        if model is not None:
            self.main_model = model.to(self.device).eval()
            self.opening_model: Optional[GalconGen8Transformer] = (
                opening_model.to(self.device).eval() if opening_model is not None else None
            )
        elif checkpoint_path is not None:
            m_main, m_open, ck_swap_t, _ = load_gen8_full_bundle(checkpoint_path, device=self.device)
            self.main_model = m_main
            self.opening_model = opening_model.to(self.device).eval() if opening_model is not None else m_open
            self.opening_swap_t = float(ck_swap_t)
        else:
            raise ValueError("Provide either checkpoint_path or model")
        eff_mid_k = int(self.main_model.config.get("midgame_k_max", GEN8_MIDGAME_K_MAX)) if midgame_k_max is None else int(midgame_k_max)
        self.midgame_k_max = max(1, min(GEN8_MAX_SUBORDERS, eff_mid_k))

    def active_model(self, sim: GalconSim) -> GalconGen8Transformer:
        if self.opening_model is not None and float(sim.tick) * float(sim.tick_dt) < self.opening_swap_t:
            return self.opening_model
        return self.main_model

    def reset(self) -> None:
        self._mirror_cache.clear()

    def _get_mirror(self, sim: GalconSim, player: int) -> Tuple[bool, bool]:
        pids = sorted(sim.planets.keys())
        if pids:
            p0, pl = sim.planets[pids[0]], sim.planets[pids[-1]]
            p1 = sim.planets[pids[1]] if len(pids) > 1 else p0
            geom_key: Tuple[object, ...] = (
                round(float(sim.width), 2), round(float(sim.height), 2), len(pids),
                int(p0.id), round(float(p0.x), 2), round(float(p0.y), 2),
                int(p1.id), round(float(p1.x), 2), round(float(p1.y), 2),
                int(pl.id), round(float(pl.x), 2), round(float(pl.y), 2),
                int(player),
            )
        else:
            geom_key = (id(sim), int(player))
        if int(sim.tick) == 0 or geom_key not in self._mirror_cache:
            w, h = float(sim.width), float(sim.height)
            best_prod, bx, by = -1.0, 0.0, 0.0
            for pid in pids:
                p = sim.planets[pid]
                if p.owner == player and p.production > best_prod:
                    best_prod, bx, by = float(p.production), float(p.x), float(p.y)
            self._mirror_cache[geom_key] = (bx > w * 0.5, by > h * 0.5)
            if len(self._mirror_cache) > 64:
                self._mirror_cache = {geom_key: self._mirror_cache[geom_key]}
        return self._mirror_cache[geom_key]

    @torch.no_grad()
    def _decode_ar_suborders(
        self,
        enc: EncodedGen7State,
        h_cls: torch.Tensor,
        h_ent: torch.Tensor,
        tok8: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        *,
        k_max: int,
        force_first_target: Optional[int] = None,
        model: Optional[GalconGen8Transformer] = None,
    ) -> Tuple[List[Tuple[int, int, np.ndarray]], float, torch.Tensor, torch.Tensor]:
        """Run greedy AR multi-target decoding from pre-encoded ``(h_cls, h_ent)``."""
        net = model if model is not None else self.main_model
        P = int(batch["max_p"])
        T = tok8.shape[1]
        rem_ships = batch["raw_ships"].clone()
        init_my_ships = (batch["raw_ships"][:, :P] * (batch["raw_p_own_sign"] > 0.5).float()).sum(dim=1).clamp(min=1.0)
        used_tgt = torch.zeros((1, P), dtype=torch.bool, device=self.device)
        used_fleet = torch.zeros((1, T), dtype=torch.bool, device=self.device)
        committed = torch.zeros((1, P), dtype=torch.float32, device=self.device)
        h_own = net.sel_own_proj(h_ent)
        open_smooth = torch.exp(-batch["glob"][:, 0] * 6.0)

        suborders: List[Tuple[int, int, np.ndarray]] = []
        tot_lp = 0.0
        first_gate_logit = torch.zeros(1, device=self.device)
        first_tgt_logits = torch.full((1, P), -1e9, device=self.device)

        for k in range(k_max):
            lt_k = compute_dynamic_legal_targets(
                batch["planet_mask"], batch["sel_mask"], rem_ships, used_tgt, used_fleet, batch["ftgt"], P
            )
            if not bool(lt_k.any()):
                break
            rem_my = (rem_ships[:, :P] * (batch["raw_p_own_sign"] > 0.5).float()).sum(dim=1)
            step_sum = torch.stack(
                [
                    (rem_my / init_my_ships).clamp(0.0, 1.0),
                    (committed.sum(dim=1) / 100.0).clamp(0.0, 5.0),
                    _legal_target_fraction(lt_k),
                    open_smooth,
                ],
                dim=-1,
            )
            h_cls_k = net.make_step_cls(h_cls, k, step_sum)
            gate_l, tgt_l = net.decode_gate_and_target(
                h_cls_k, h_ent, batch["planet_mask"], lt_k, k, committed_to_tgt=committed, used_tgt=used_tgt
            )
            if k == 0:
                if self.gate_bias != 0.0:
                    gate_l = gate_l + self.gate_bias
                first_gate_logit = gate_l
                first_tgt_logits = tgt_l

            p_act = float(torch.sigmoid(gate_l[0]).item())
            if force_first_target is not None and k == 0:
                do_act = True
                tgt_slot = int(force_first_target)
                tot_lp += float(F.logsigmoid(gate_l[0]).item())
                tot_lp += float(F.log_softmax(tgt_l[0], dim=-1)[tgt_slot].item())
            else:
                do_act = p_act >= self.gate_threshold
                if not do_act:
                    tot_lp += float(F.logsigmoid(-gate_l[0]).item())
                    break
                tot_lp += float(F.logsigmoid(gate_l[0]).item())
                tgt_slot = int(torch.argmax(tgt_l[0]).item())
                tot_lp += float(F.log_softmax(tgt_l[0], dim=-1)[tgt_slot].item())

            t_ten = torch.tensor([tgt_slot], dtype=torch.long, device=self.device)
            sel_ex, legal_sel = compute_gen8_sel_extra_batch(
                t_ten, rem_ships, batch["raw_ships"], batch["raw_x"], batch["raw_y"],
                batch["raw_p_rad"], batch["raw_p_ships"], batch["raw_p_own_sign"],
                batch["ftgt"], batch["sel_mask"], used_fleet, tok8, committed,
                batch["map_diag"], batch["fleet_speed"], P,
            )
            if not bool(legal_sel.any()):
                break

            prim_l, sec_l = net.decode_sources(
                h_cls_k, h_ent, t_ten, sel_ex, legal_sel, P, h_own=h_own
            )
            prim_i = int(torch.argmax(prim_l[0]).item())
            p_prim = torch.tensor([prim_i], dtype=torch.long, device=self.device)
            pct_l = net.decode_pct(h_cls_k, h_ent, t_ten, p_prim, sel_ex)
            pct_b = int(torch.argmax(pct_l[0]).item())

            sec_p = torch.sigmoid(sec_l[0]).cpu().numpy()
            leg_np = legal_sel[0].cpu().numpy()
            thr = np.full(T, self.sel_threshold, dtype=np.float32)
            if T > P:
                thr[P:] = self.redir_threshold
            sel_bits = leg_np & (sec_p >= thr)
            sel_bits[prim_i] = True
            suborders.append((tgt_slot, pct_b, sel_bits))

            # Update dynamic remaining ships, used targets, and used fleets for next sub-order
            used_tgt[0, tgt_slot] = True
            pct_val = float((pct_b + 1) * 5)
            sel_t = torch.from_numpy(sel_bits).to(self.device)
            pl_sel = sel_t[:P]
            sent_p = torch.floor(rem_ships[0, :P] * (pct_val / 100.0) + 0.5) * pl_sel.float()
            rem_ships[0, :P] = (rem_ships[0, :P] - sent_p).clamp(min=0.0)
            comm_add = sent_p.sum()
            if T > P:
                fl_sel = sel_t[P:]
                used_fleet[0, P:] = used_fleet[0, P:] | fl_sel
                comm_add = comm_add + (rem_ships[0, P:] * fl_sel.float()).sum()
            committed[0, tgt_slot] = committed[0, tgt_slot] + comm_add

        return suborders, tot_lp, first_gate_logit, first_tgt_logits

    def _decode_ar_suborders_batch(
        self,
        h_cls_all: torch.Tensor,
        h_ent_all: torch.Tensor,
        h_own_all: torch.Tensor,
        h_cls0_all: torch.Tensor,
        tok8_all: torch.Tensor,
        root_batch: Dict[str, Any],
        src_rows: Sequence[int],
        forced_tgts: Sequence[int],
        *,
        k_max: int,
        model: Optional[GalconGen8Transformer] = None,
    ) -> List[List[Tuple[int, int, np.ndarray]]]:
        """Batched greedy AR decoding for ``B = len(src_rows)`` forced-first-target branches.

        Produces bit-exact identical suborders to calling ``_decode_ar_suborders`` in a loop,
        reusing pre-encoded ``(h_cls_all, h_ent_all, h_own_all, h_cls0_all)`` and skipping
        stopped branches on steps ``k >= 1``.
        """
        B = len(src_rows)
        if B == 0:
            return []
        net = model if model is not None else self.main_model
        P = int(root_batch["max_p"])
        T = int(tok8_all.shape[1])
        dev = self.device
        idx = torch.tensor(list(src_rows), dtype=torch.long, device=dev)

        b_h_cls = h_cls_all[idx]
        b_h_ent = h_ent_all[idx]
        b_h_own = h_own_all[idx]
        b_h_cls0 = h_cls0_all[idx]
        b_tok8 = tok8_all[idx]
        b_pmask = root_batch["planet_mask"][idx]
        b_smask = root_batch["sel_mask"][idx]
        b_ftgt = root_batch["ftgt"][idx]
        b_raw_sh = root_batch["raw_ships"][idx]
        b_raw_x = root_batch["raw_x"][idx]
        b_raw_y = root_batch["raw_y"][idx]
        b_raw_rad = root_batch["raw_p_rad"][idx]
        b_raw_psh = root_batch["raw_p_ships"][idx]
        b_raw_own = root_batch["raw_p_own_sign"][idx]
        b_mdiag = root_batch["map_diag"][idx]
        b_fspd = root_batch["fleet_speed"][idx]
        b_glob = root_batch["glob"][idx]

        rem_ships = b_raw_sh.clone()
        init_my_ships = (b_raw_sh[:, :P] * (b_raw_own > 0.5).float()).sum(dim=1).clamp(min=1.0)
        used_tgt = torch.zeros((B, P), dtype=torch.bool, device=dev)
        used_fleet = torch.zeros((B, T), dtype=torch.bool, device=dev)
        committed = torch.zeros((B, P), dtype=torch.float32, device=dev)
        open_smooth = torch.exp(-b_glob[:, 0] * 6.0)
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        forced_t0 = torch.tensor(list(forced_tgts), dtype=torch.long, device=dev)

        out: List[List[Tuple[int, int, np.ndarray]]] = [[] for _ in range(B)]
        thr = np.full(T, self.sel_threshold, dtype=np.float32)
        if T > P:
            thr[P:] = self.redir_threshold

        for k in range(int(k_max)):
            if k == 0:
                a_pos = torch.arange(B, dtype=torch.long, device=dev)
                h_cls_a = b_h_cls0
                tslot_a = forced_t0
            else:
                alive_idx = alive.nonzero(as_tuple=False).squeeze(-1)
                if alive_idx.numel() == 0:
                    break
                lt_sub = compute_dynamic_legal_targets(
                    b_pmask[alive_idx], b_smask[alive_idx], rem_ships[alive_idx],
                    used_tgt[alive_idx], used_fleet[alive_idx], b_ftgt[alive_idx], P,
                )
                has_lt = lt_sub.any(dim=-1)
                if not bool(has_lt.any()):
                    break
                can_sub = has_lt.nonzero(as_tuple=False).squeeze(-1)
                can_idx = alive_idx[can_sub]
                lt_c = lt_sub[can_sub]
                rem_my_c = (rem_ships[can_idx, :P] * (b_raw_own[can_idx] > 0.5).float()).sum(dim=1)
                step_sum_c = torch.stack(
                    [
                        (rem_my_c / init_my_ships[can_idx]).clamp(0.0, 1.0),
                        (committed[can_idx].sum(dim=1) / 100.0).clamp(0.0, 5.0),
                        _legal_target_fraction(lt_c),
                        open_smooth[can_idx],
                    ],
                    dim=-1,
                )
                h_cls_c = net.make_step_cls(b_h_cls[can_idx], k, step_sum_c)
                gate_l_c, tgt_l_c = net.decode_gate_and_target(
                    h_cls_c, b_h_ent[can_idx], b_pmask[can_idx], lt_c, k,
                    committed_to_tgt=committed[can_idx], used_tgt=used_tgt[can_idx],
                )
                do_act_c = torch.sigmoid(gate_l_c.float()) >= self.gate_threshold
                alive.zero_()
                if not bool(do_act_c.any()):
                    break
                act_sub = do_act_c.nonzero(as_tuple=False).squeeze(-1)
                a_pos = can_idx[act_sub]
                alive[a_pos] = True
                h_cls_a = h_cls_c[act_sub]
                tslot_a = tgt_l_c[act_sub].argmax(dim=-1)

            full_batch = a_pos.numel() == B
            if full_batch:
                ex_a, leg_a = compute_gen8_sel_extra_batch(
                    tslot_a, rem_ships, b_raw_sh, b_raw_x, b_raw_y, b_raw_rad, b_raw_psh, b_raw_own,
                    b_ftgt, b_smask, used_fleet, b_tok8, committed, b_mdiag, b_fspd, P,
                )
                h_ent_a, h_own_a = b_h_ent, b_h_own
            else:
                ex_a, leg_a = compute_gen8_sel_extra_batch(
                    tslot_a, rem_ships[a_pos], b_raw_sh[a_pos], b_raw_x[a_pos], b_raw_y[a_pos],
                    b_raw_rad[a_pos], b_raw_psh[a_pos], b_raw_own[a_pos], b_ftgt[a_pos], b_smask[a_pos],
                    used_fleet[a_pos], b_tok8[a_pos], committed[a_pos], b_mdiag[a_pos], b_fspd[a_pos], P,
                )
                h_ent_a, h_own_a = b_h_ent[a_pos], b_h_own[a_pos]

            has_leg = leg_a.any(dim=-1)
            if not bool(has_leg.any()):
                break
            if not bool(has_leg.all()):
                keep_l = has_leg.nonzero(as_tuple=False).squeeze(-1)
                a_pos = a_pos[keep_l]
                h_cls_a = h_cls_a[keep_l]
                h_ent_a = h_ent_a[keep_l]
                h_own_a = h_own_a[keep_l]
                tslot_a = tslot_a[keep_l]
                ex_a = ex_a[keep_l]
                leg_a = leg_a[keep_l]
                alive.zero_()
                alive[a_pos] = True

            prim_l_a, sec_l_a = net.decode_sources(h_cls_a, h_ent_a, tslot_a, ex_a, leg_a, P, h_own=h_own_a)
            prim_a = prim_l_a.argmax(dim=-1)
            pct_l_a = net.decode_pct(h_cls_a, h_ent_a, tslot_a, prim_a, ex_a)
            pct_a = pct_l_a.argmax(dim=-1)

            sec_p_np = torch.sigmoid(sec_l_a.float()).cpu().numpy()
            leg_np = leg_a.cpu().numpy()
            prim_np = prim_a.cpu().numpy()
            pct_np = pct_a.cpu().numpy()
            tslot_np = tslot_a.cpu().numpy()
            apos_np = a_pos.cpu().numpy()

            for j in range(len(apos_np)):
                bi = int(apos_np[j])
                ts_j = int(tslot_np[j])
                pb_j = int(pct_np[j])
                pr_j = int(prim_np[j])
                sel_bits = leg_np[j] & (sec_p_np[j] >= thr)
                sel_bits[pr_j] = True
                out[bi].append((ts_j, pb_j, sel_bits))

                if k + 1 < int(k_max):
                    used_tgt[bi, ts_j] = True
                    pct_val = float((pb_j + 1) * 5)
                    sel_t = torch.from_numpy(sel_bits).to(dev)
                    pl_sel = sel_t[:P]
                    sent_p = torch.floor(rem_ships[bi, :P] * (pct_val / 100.0) + 0.5) * pl_sel.float()
                    rem_ships[bi, :P] = (rem_ships[bi, :P] - sent_p).clamp(min=0.0)
                    comm_add = sent_p.sum()
                    if T > P:
                        fl_sel = sel_t[P:]
                        used_fleet[bi, P:] = used_fleet[bi, P:] | fl_sel
                        comm_add = comm_add + (rem_ships[bi, P:] * fl_sel.float()).sum()
                    committed[bi, ts_j] = committed[bi, ts_j] + comm_add

        return out

    @torch.no_grad()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if not any(p.owner == player for p in sim.planets.values()) and not any(
            fl.owner == player for fl in sim.fleets.values()
        ):
            return []
        mx, my = self._get_mirror(sim, player)
        enc = _extract_gen8_cpp_one(sim, player, mx, my)
        if len(enc.planet_ids) == 0 or not np.any(enc.legal_targets):
            return []

        net = self.active_model(sim)
        batch = _enc7_to_batch_tensors([enc], self.device)
        tok8, glob8, pair_feat = augment_gen8_batch(
            batch["tok"], batch["coords"], batch["ftgt"], batch["glob"],
            batch["tok_mask"], batch["planet_mask"], batch["raw_ships"],
            batch["raw_x"], batch["raw_y"], batch["raw_p_rad"], batch["raw_p_ships"],
            batch["raw_p_own_sign"], batch["map_diag"], batch["fleet_speed"],
        )
        h_cls, h_ent = net.encode(tok8, pair_feat, glob8, batch["tok_mask"])
        match_t = float(sim.tick) * float(sim.tick_dt)
        k_max = self.opening_k_max if match_t < self.opening_swap_t else self.midgame_k_max
        suborders, _, _, _ = self._decode_ar_suborders(enc, h_cls, h_ent, tok8, batch, k_max=k_max, model=net)
        if not suborders:
            return []
        return decode_gen8_suborders_to_orders(sim, enc, suborders)


def _make_tick0_split_candidate(sim: GalconSim, player: int) -> List[Order]:
    """Fast opening multi-neutral split proposal (top-2/3 highest-ROI nearby neutrals on t < 6s)."""
    if float(sim.tick) * float(sim.tick_dt) >= 6.0:
        return []
    my_p = [p for p in sim.planets.values() if p.owner == player and p.ships >= 25.0]
    if not my_p:
        return []
    home = max(my_p, key=lambda p: p.ships)
    speed = max(1.0, float(sim.fleet_speed))
    inc_my: Dict[int, float] = {}
    for fl in sim.fleets.values():
        if fl.owner == player:
            inc_my[fl.target] = inc_my.get(fl.target, 0.0) + float(fl.ships)
    cands: List[Tuple[float, Any, float]] = []
    for p in sim.planets.values():
        if p.owner != 0:
            continue
        need = float(p.ships) - inc_my.get(p.id, 0.0) + 2.0
        if need <= 0.5 or need > home.ships * 0.70:
            continue
        eta = max(0.0, math.hypot(p.x - home.x, p.y - home.y) - p.radius - home.radius) / speed
        if eta > 8.5:
            continue
        roi = (float(p.production) + 12.0) / (need + 5.0 * eta + 6.0)
        cands.append((roi, p, need))
    cands.sort(key=lambda x: -x[0])
    orders: List[Order] = []
    rem = float(home.ships)
    for _, tp, need in cands[:3]:
        if rem < need + 8.0:
            continue
        pct = max(5, min(95, int(round((need / max(1.0, rem)) * 20.0)) * 5))
        sent = float(math.floor(rem * pct / 100.0 + 0.5))
        if sent >= need * 0.85 and rem - sent >= 4.0:
            orders.append(SendOrder(src_id=home.id, dst_id=tp.id, percent=pct))
            rem -= sent
    return orders if len(orders) >= 2 else []


def _make_tactical_redirect_candidate(
    sim: GalconSim,
    player: int,
    ar_orders: List[Order],
    enc: EncodedGen7State,
    tok8: torch.Tensor,
    max_p: int,
) -> List[Order]:
    """Symmetric tactical fleet-redirect candidate for Search v3_clean (mirrors ExIt c6)."""
    if not getattr(sim, "allow_redirect", True):
        return []
    p_cnt = len(enc.planet_ids)
    f_cnt = len(enc.fleet_ids)
    if p_cnt == 0 or f_cnt == 0 or tok8.shape[1] <= max_p:
        return []
    f_avail = min(f_cnt, int(tok8.shape[1]) - max_p)
    if f_avail <= 0:
        return []

    t8 = tok8[0].detach().cpu().numpy()
    proj8 = t8[:p_cnt, 28] * 100.0
    tneed = t8[:p_cnt, 34] * 100.0
    fl_surp = t8[max_p : max_p + f_avail, 41]
    fl_crit = t8[max_p : max_p + f_avail, 45]
    pid_to_slot = {int(pid): idx for idx, pid in enumerate(enc.planet_ids)}
    spd = max(1.0, float(sim.fleet_speed))

    div_fleets: List[Tuple[int, float, int, int, Any]] = []  # (prio, ships, fid, cur_slot, fl)
    for fi in range(f_avail):
        fid = int(enc.fleet_ids[fi])
        fl = sim.fleets.get(fid)
        if fl is None or fl.owner != player:
            continue
        sh_f = float(fl.ships)
        if sh_f < 3.0:
            continue
        ct = pid_to_slot.get(int(fl.target), -1)
        is_surplus = float(fl_surp[fi]) > 0.5
        is_doomed = (float(fl_crit[fi]) < 0.5) and (0 <= ct < p_cnt) and (float(proj8[ct]) < -4.0)
        if is_surplus or is_doomed:
            div_fleets.append((2, sh_f, fid, ct, fl))
        elif sh_f >= 4.0:
            div_fleets.append((1, sh_f, fid, ct, fl))
    if not div_fleets:
        return []
    div_fleets.sort(key=lambda x: (-x[0], -x[1]))

    best_score = -1.0
    best_pid = -1
    best_fids: List[int] = []
    for pj in range(p_cnt):
        if not enc.legal_targets[pj]:
            continue
        pid = int(enc.planet_ids[pj])
        p = sim.planets.get(pid)
        if p is None:
            continue
        avail_f = [(prio, sh_f, fid, fl) for prio, sh_f, fid, ct, fl in div_fleets if ct != pj]
        if not avail_f:
            continue
        pr8_j = float(proj8[pj])
        need_j = float(tneed[pj])
        is_rescue = (p.owner == player) and (pr8_j < -1.0)
        if not is_rescue and p.owner == player:
            continue
        target_need = (-pr8_j + 2.0) if is_rescue else (need_j + 2.0)
        chosen: List[int] = []
        tot_sh = 0.0
        eta_sum = 0.0
        has_free = False
        for prio, sh_f, fid, fl in avail_f[:3]:
            chosen.append(fid)
            tot_sh += sh_f
            if prio >= 2:
                has_free = True
            d_f = math.hypot(float(p.x) - float(fl.x), float(p.y) - float(fl.y))
            eta_sum += max(0.25, max(0.0, d_f - float(p.radius) - 4.0) / spd)
            if tot_sh >= target_need * 1.15:
                break
        if not chosen:
            continue
        mean_eta = eta_sum / len(chosen)
        if is_rescue:
            if tot_sh + pr8_j < -3.0:
                continue
            sc = 100.0 + (float(p.production) + 15.0) / (mean_eta + 1.5)
        else:
            min_cov = 0.60 if has_free else 0.85
            if target_need < 1.0 or tot_sh < target_need * min_cov:
                continue
            sc = (float(p.production) + 10.0) / ((target_need + 6.0) * (mean_eta + 1.5))
            if has_free:
                sc *= 1.5
        if sc > best_score:
            best_score = sc
            best_pid = pid
            best_fids = chosen

    if best_pid < 0 or not best_fids:
        return []

    used_fids = set(best_fids)
    # Pair tactical redirects with non-conflicting AR orders (drop any existing RedirOrder on same fleet)
    out: List[Order] = [
        o for o in ar_orders if not (isinstance(o, RedirOrder) and int(o.fleet_id) in used_fids)
    ]
    for fid in best_fids:
        out.append(RedirOrder(fleet_id=fid, dst_id=best_pid))
    return out


class GalconGen8SearchAgent(GalconGen8Agent):
    """Fast opening-aware, C++-accelerated 1-ply (optional 2-ply) lookahead search over ``GalconGen8Transformer``."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        *,
        model: Optional[GalconGen8Transformer] = None,
        opening_model: Optional[GalconGen8Transformer] = None,
        opening_swap_t: float = GEN8_OPENING_SWAP_T,
        gate_bias: float = 0.0,
        gate_threshold: float = GEN8_DEFAULT_GATE_THRESHOLD,
        sel_threshold: float = GEN8_DEFAULT_SEL_THRESHOLD,
        redir_threshold: float = GEN8_DEFAULT_REDIR_THRESHOLD,
        search_start_t: float = 2.0,
        top_k: int = 3,
        max_candidates: int = 8,
        rollout_horizon_open: int = 10,
        rollout_horizon_mid: int = 8,
        heur_horizon: int = 24,
        val_weight: float = 0.95,
        val_weight_open: float = 0.88,
        wdl_temp: float = 1.0,
        prior_weight: float = 0.025,
        conf_skip_prob: float = 0.94,
        enable_opp_reply: bool = True,
        enable_2ply_tiebreak: bool = True,
        override_margin_1ply: float = 0.035,
        override_margin_2ply: float = 0.025,
        ply2_step: int = 3,
        ply2_horizon: int = 6,
        tiebreak_margin: float = 0.035,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(
            checkpoint_path=checkpoint_path,
            model=model,
            opening_model=opening_model,
            opening_swap_t=opening_swap_t,
            gate_bias=gate_bias,
            gate_threshold=gate_threshold,
            sel_threshold=sel_threshold,
            redir_threshold=redir_threshold,
            device=device,
        )
        self.search_start_t = float(search_start_t)
        self.top_k = max(2, int(top_k))
        self.max_candidates = max(3, int(max_candidates))
        self.rollout_horizon_open = max(4, int(rollout_horizon_open))
        self.rollout_horizon_mid = max(2, int(rollout_horizon_mid))
        self.heur_horizon = max(4, int(heur_horizon))
        self.val_weight = float(val_weight)
        self.val_weight_open = float(val_weight_open)
        self.wdl_temp = max(0.25, float(wdl_temp))
        self.prior_weight = float(prior_weight)
        self.conf_skip_prob = float(conf_skip_prob)
        self.enable_opp_reply = bool(enable_opp_reply)
        self.enable_2ply_tiebreak = bool(enable_2ply_tiebreak)
        self.override_margin_1ply = float(override_margin_1ply)
        self.override_margin_2ply = float(override_margin_2ply)
        self.ply2_step = max(1, int(ply2_step))
        self.ply2_horizon = max(2, int(ply2_horizon))
        self.tiebreak_margin = float(tiebreak_margin)

    @torch.no_grad()
    def _eval_candidates_batch(
        self,
        sim: GalconSim,
        player: int,
        enc: EncodedGen7State,
        mx: bool,
        my: bool,
        ordered: Sequence[Tuple[List[Order], float]],
        opp_orders: List[Order],
        horizon: int,
        opp_enc: Optional[EncodedGen7State] = None,
    ) -> Dict[int, float]:
        opp_player = 2 if player == 1 else 1
        match_t = float(sim.tick) * float(sim.tick_dt)
        vw = self.val_weight_open if match_t < GEN8_OPENING_SWAP_T else self.val_weight

        terminal_scores: Dict[int, float] = {}
        leaf_heur: List[float] = []
        leaf_cand_idx: List[int] = []
        leaf_batch_dict: Optional[Dict[str, torch.Tensor]] = None

        if HAS_FAST_SIM_CPP and _LIB is not None and FastGalconCppSim.can_represent(sim):
            root_cpp = FastGalconCppSim.from_sim(sim)
            try:
                C = len(ordered)
                mp = max(1, len(enc.planet_ids))
                mf = GEN8_MAX_FLEETS
                mt = mp + mf
                km = GEN8_MAX_SUBORDERS

                c_ptrs = (ctypes.c_void_p * C)(*[root_cpp._require_handle() for _ in range(C)])
                pl_arr = np.full(C, int(player), dtype=np.int32)
                mx_arr = np.full(C, 1 if mx else 0, dtype=np.int32)
                my_arr = np.full(C, 1 if my else 0, dtype=np.int32)
                h_arr = np.full(C, int(horizon), dtype=np.int32)

                cand_tgt = np.full((C, km), -1, dtype=np.int32)
                cand_pct = np.full((C, km), 9, dtype=np.int32)
                cand_sel = np.zeros((C, km, mt), dtype=np.uint8)
                cand_fids = np.zeros((C, mf), dtype=np.int32)
                fc_root = min(mf, len(enc.fleet_ids))
                if fc_root > 0:
                    cand_fids[:, :fc_root] = np.asarray(enc.fleet_ids[:fc_root], dtype=np.int32)
                cand_fcnt = np.full(C, fc_root, dtype=np.int32)

                for ci, (ords, _) in enumerate(ordered):
                    subs = orders_to_gen8_suborders(enc, ords, k_max=km)
                    for k, (ts, pb, sb) in enumerate(subs[:km]):
                        cand_tgt[ci, k] = int(ts)
                        cand_pct[ci, k] = int(pb)
                        cand_sel[ci, k, :mp] = sb[:mp].astype(np.uint8)
                        if fc_root > 0:
                            cand_sel[ci, k, mp : mp + fc_root] = sb[mp : mp + fc_root].astype(np.uint8)

                opp_tgt = np.full((C, km), -1, dtype=np.int32)
                opp_pct = np.full((C, km), 9, dtype=np.int32)
                opp_sel = np.zeros((C, km, mt), dtype=np.uint8)
                opp_fids = np.zeros((C, mf), dtype=np.int32)
                opp_fcnt = np.zeros(C, dtype=np.int32)
                if opp_orders:
                    opp_enc_tmp = opp_enc if opp_enc is not None else _extract_gen8_cpp_one(sim, opp_player, False, False)
                    o_fc = min(mf, len(opp_enc_tmp.fleet_ids))
                    if o_fc > 0:
                        opp_fids[:, :o_fc] = np.asarray(opp_enc_tmp.fleet_ids[:o_fc], dtype=np.int32)
                    opp_fcnt[:] = o_fc
                    o_subs = orders_to_gen8_suborders(opp_enc_tmp, opp_orders, k_max=km)
                    for k, (ts, pb, sb) in enumerate(o_subs[:km]):
                        opp_tgt[:, k] = int(ts)
                        opp_pct[:, k] = int(pb)
                        opp_sel[:, k, :mp] = sb[:mp].astype(np.uint8)
                        if o_fc > 0:
                            opp_sel[:, k, mp : mp + o_fc] = sb[mp : mp + o_fc].astype(np.uint8)

                out_done = np.zeros(C, dtype=np.int32)
                out_win = np.zeros(C, dtype=np.int32)
                out_heur = np.zeros(C, dtype=np.float32)
                out_tok = np.zeros((C, mt, GEN7_TOKEN_DIM), dtype=np.float32)
                out_coords = np.zeros((C, mt, 2), dtype=np.float32)
                out_ftgt = np.full((C, mt), -1, dtype=np.int32)
                out_sel = np.zeros((C, mt), dtype=np.uint8)
                out_tmask = np.zeros((C, mt), dtype=np.uint8)
                out_pmask = np.zeros((C, mp), dtype=np.uint8)
                out_ltgt = np.zeros((C, mp), dtype=np.uint8)
                out_glob = np.zeros((C, GEN7_GLOB_DIM), dtype=np.float32)
                out_rsh = np.zeros((C, mt), dtype=np.float32)
                out_rx = np.zeros((C, mt), dtype=np.float32)
                out_ry = np.zeros((C, mt), dtype=np.float32)
                out_prad = np.zeros((C, mp), dtype=np.float32)
                out_psh = np.zeros((C, mp), dtype=np.float32)
                out_pown = np.zeros((C, mp), dtype=np.float32)
                out_pc = np.zeros(C, dtype=np.int32)
                out_fc = np.zeros(C, dtype=np.int32)

                _LIB.sim_batch_lookahead_gen8(
                    0, C, ctypes.addressof(c_ptrs),
                    pl_arr.ctypes.data, mx_arr.ctypes.data, my_arr.ctypes.data, h_arr.ctypes.data,
                    int(self.heur_horizon), mp, mf, km,
                    cand_tgt.ctypes.data, cand_pct.ctypes.data, cand_sel.ctypes.data,
                    cand_fids.ctypes.data, cand_fcnt.ctypes.data,
                    opp_tgt.ctypes.data, opp_pct.ctypes.data, opp_sel.ctypes.data,
                    opp_fids.ctypes.data, opp_fcnt.ctypes.data,
                    out_done.ctypes.data, out_win.ctypes.data, out_heur.ctypes.data,
                    out_tok.ctypes.data, out_coords.ctypes.data, out_ftgt.ctypes.data,
                    out_sel.ctypes.data, out_tmask.ctypes.data, out_pmask.ctypes.data, out_ltgt.ctypes.data,
                    out_glob.ctypes.data, out_rsh.ctypes.data, out_rx.ctypes.data, out_ry.ctypes.data,
                    out_prad.ctypes.data, out_psh.ctypes.data, out_pown.ctypes.data,
                    out_pc.ctypes.data, out_fc.ctypes.data,
                )
                for ci in range(C):
                    if out_done[ci]:
                        w = int(out_win[ci])
                        terminal_scores[ci] = 2.0 if w == player else (0.0 if w == 0 else -2.0)
                    else:
                        leaf_cand_idx.append(ci)
                        leaf_heur.append(float(out_heur[ci]))

                if leaf_cand_idx:
                    idx_a = np.asarray(leaf_cand_idx, dtype=np.int64)
                    cur_f = int(out_fc[idx_a].max()) if idx_a.size > 0 else 0
                    cur_t = mp + cur_f
                    leaf_batch_dict = {
                        "tok": torch.from_numpy(out_tok[idx_a, :cur_t]).to(self.device),
                        "coords": torch.from_numpy(out_coords[idx_a, :cur_t]).to(self.device),
                        "ftgt": torch.from_numpy(out_ftgt[idx_a, :cur_t].astype(np.int64)).to(self.device),
                        "tok_mask": torch.from_numpy(out_tmask[idx_a, :cur_t].astype(np.bool_)).to(self.device),
                        "planet_mask": torch.from_numpy(out_pmask[idx_a].astype(np.bool_)).to(self.device),
                        "glob": torch.from_numpy(out_glob[idx_a]).to(self.device),
                        "raw_ships": torch.from_numpy(out_rsh[idx_a, :cur_t]).to(self.device),
                        "raw_x": torch.from_numpy(out_rx[idx_a, :cur_t]).to(self.device),
                        "raw_y": torch.from_numpy(out_ry[idx_a, :cur_t]).to(self.device),
                        "raw_p_rad": torch.from_numpy(out_prad[idx_a]).to(self.device),
                        "raw_p_ships": torch.from_numpy(out_psh[idx_a]).to(self.device),
                        "raw_p_own_sign": torch.from_numpy(out_pown[idx_a]).to(self.device),
                        "map_diag": torch.full((len(leaf_cand_idx),), float(enc.map_diag), device=self.device),
                        "fleet_speed": torch.full((len(leaf_cand_idx),), float(enc.fleet_speed), device=self.device),
                    }
            finally:
                root_cpp.close()
        else:
            leaf_encs: List[EncodedGen7State] = []
            for ci, (ords, _) in enumerate(ordered):
                wsim = sim.clone()
                wsim.step({player: ords, opp_player: opp_orders})
                for _ in range(max(0, int(horizon) - 1)):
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
            if leaf_encs:
                leaf_batch_dict = _enc7_to_batch_tensors(leaf_encs, self.device)

        val_by_ci: Dict[int, float] = dict(terminal_scores)
        if leaf_batch_dict is not None and leaf_cand_idx:
            ltok8, lglob8, lpair = augment_gen8_batch(
                leaf_batch_dict["tok"], leaf_batch_dict["coords"], leaf_batch_dict["ftgt"],
                leaf_batch_dict["glob"], leaf_batch_dict["tok_mask"], leaf_batch_dict["planet_mask"],
                leaf_batch_dict["raw_ships"], leaf_batch_dict["raw_x"], leaf_batch_dict["raw_y"],
                leaf_batch_dict["raw_p_rad"], leaf_batch_dict["raw_p_ships"], leaf_batch_dict["raw_p_own_sign"],
                leaf_batch_dict["map_diag"], leaf_batch_dict["fleet_speed"],
            )
            lh_cls, lh_ent = self.main_model.encode(ltok8, lpair, lglob8, leaf_batch_dict["tok_mask"])
            v_np = self.main_model.decode_value_only(lh_cls, lh_ent, leaf_batch_dict["tok_mask"], wdl_temp=self.wdl_temp).cpu().numpy()
            for j, ci in enumerate(leaf_cand_idx):
                val_by_ci[ci] = vw * float(v_np[j]) + (1.0 - vw) * float(leaf_heur[j])
        return val_by_ci

    @torch.no_grad()
    def _eval_ply2_batch(
        self,
        wsims_info: Sequence[Tuple[int, GalconSim, List[Order], List[Order], EncodedGen7State]],
        player: int,
        mx: bool,
        my: bool,
        horizon: int = 6,
    ) -> Dict[int, float]:
        """Batch ply-2 rollout + leaf value scoring across close top-2 candidates in ONE encode call."""
        opp_player = 2 if player == 1 else 1
        val_by_ci: Dict[int, float] = {}
        if not wsims_info:
            return val_by_ci

        first_sim = wsims_info[0][1]
        match_t = float(first_sim.tick) * float(first_sim.tick_dt)
        vw = self.val_weight_open if match_t < GEN8_OPENING_SWAP_T else self.val_weight

        leaf_heur: List[float] = []
        leaf_cis: List[int] = []
        leaf_batch_dict: Optional[Dict[str, torch.Tensor]] = None

        can_cpp = (
            HAS_FAST_SIM_CPP
            and _LIB is not None
            and all(FastGalconCppSim.can_represent(ws) for _, ws, _, _, _ in wsims_info)
        )
        if can_cpp:
            root_cpps = [FastGalconCppSim.from_sim(ws) for _, ws, _, _, _ in wsims_info]
            try:
                C = len(wsims_info)
                mp = max(1, len(wsims_info[0][4].planet_ids))
                mf = GEN8_MAX_FLEETS
                mt = mp + mf
                km = GEN8_MAX_SUBORDERS

                c_ptrs = (ctypes.c_void_p * C)(*[rc._require_handle() for rc in root_cpps])
                pl_arr = np.full(C, int(player), dtype=np.int32)
                mx_arr = np.full(C, 1 if mx else 0, dtype=np.int32)
                my_arr = np.full(C, 1 if my else 0, dtype=np.int32)
                h_arr = np.full(C, int(horizon), dtype=np.int32)

                cand_tgt = np.full((C, km), -1, dtype=np.int32)
                cand_pct = np.full((C, km), 9, dtype=np.int32)
                cand_sel = np.zeros((C, km, mt), dtype=np.uint8)
                cand_fids = np.zeros((C, mf), dtype=np.int32)
                cand_fcnt = np.zeros(C, dtype=np.int32)

                opp_tgt = np.full((C, km), -1, dtype=np.int32)
                opp_pct = np.full((C, km), 9, dtype=np.int32)
                opp_sel = np.zeros((C, km, mt), dtype=np.uint8)
                opp_fids = np.zeros((C, mf), dtype=np.int32)
                opp_fcnt = np.zeros(C, dtype=np.int32)

                for row_i, (_ci, ws, o_self, o_opp, enc_s) in enumerate(wsims_info):
                    fc_s = min(mf, len(enc_s.fleet_ids))
                    if fc_s > 0:
                        cand_fids[row_i, :fc_s] = np.asarray(enc_s.fleet_ids[:fc_s], dtype=np.int32)
                    cand_fcnt[row_i] = fc_s
                    if o_self:
                        subs = orders_to_gen8_suborders(enc_s, o_self, k_max=km)
                        for k, (ts, pb, sb) in enumerate(subs[:km]):
                            cand_tgt[row_i, k] = int(ts)
                            cand_pct[row_i, k] = int(pb)
                            cand_sel[row_i, k, :mp] = sb[:mp].astype(np.uint8)
                            if fc_s > 0:
                                cand_sel[row_i, k, mp : mp + fc_s] = sb[mp : mp + fc_s].astype(np.uint8)
                    if o_opp:
                        opp_enc_tmp = _extract_gen8_cpp_one(ws, opp_player, False, False)
                        o_fc = min(mf, len(opp_enc_tmp.fleet_ids))
                        if o_fc > 0:
                            opp_fids[row_i, :o_fc] = np.asarray(opp_enc_tmp.fleet_ids[:o_fc], dtype=np.int32)
                        opp_fcnt[row_i] = o_fc
                        o_subs = orders_to_gen8_suborders(opp_enc_tmp, o_opp, k_max=km)
                        for k, (ts, pb, sb) in enumerate(o_subs[:km]):
                            opp_tgt[row_i, k] = int(ts)
                            opp_pct[row_i, k] = int(pb)
                            opp_sel[row_i, k, :mp] = sb[:mp].astype(np.uint8)
                            if o_fc > 0:
                                opp_sel[row_i, k, mp : mp + o_fc] = sb[mp : mp + o_fc].astype(np.uint8)

                out_done = np.zeros(C, dtype=np.int32)
                out_win = np.zeros(C, dtype=np.int32)
                out_heur = np.zeros(C, dtype=np.float32)
                out_tok = np.zeros((C, mt, GEN7_TOKEN_DIM), dtype=np.float32)
                out_coords = np.zeros((C, mt, 2), dtype=np.float32)
                out_ftgt = np.full((C, mt), -1, dtype=np.int32)
                out_sel = np.zeros((C, mt), dtype=np.uint8)
                out_tmask = np.zeros((C, mt), dtype=np.uint8)
                out_pmask = np.zeros((C, mp), dtype=np.uint8)
                out_ltgt = np.zeros((C, mp), dtype=np.uint8)
                out_glob = np.zeros((C, GEN7_GLOB_DIM), dtype=np.float32)
                out_rsh = np.zeros((C, mt), dtype=np.float32)
                out_rx = np.zeros((C, mt), dtype=np.float32)
                out_ry = np.zeros((C, mt), dtype=np.float32)
                out_prad = np.zeros((C, mp), dtype=np.float32)
                out_psh = np.zeros((C, mp), dtype=np.float32)
                out_pown = np.zeros((C, mp), dtype=np.float32)
                out_pc = np.zeros(C, dtype=np.int32)
                out_fc = np.zeros(C, dtype=np.int32)

                _LIB.sim_batch_lookahead_gen8(
                    0, C, ctypes.addressof(c_ptrs),
                    pl_arr.ctypes.data, mx_arr.ctypes.data, my_arr.ctypes.data, h_arr.ctypes.data,
                    int(self.heur_horizon), mp, mf, km,
                    cand_tgt.ctypes.data, cand_pct.ctypes.data, cand_sel.ctypes.data,
                    cand_fids.ctypes.data, cand_fcnt.ctypes.data,
                    opp_tgt.ctypes.data, opp_pct.ctypes.data, opp_sel.ctypes.data,
                    opp_fids.ctypes.data, opp_fcnt.ctypes.data,
                    out_done.ctypes.data, out_win.ctypes.data, out_heur.ctypes.data,
                    out_tok.ctypes.data, out_coords.ctypes.data, out_ftgt.ctypes.data,
                    out_sel.ctypes.data, out_tmask.ctypes.data, out_pmask.ctypes.data, out_ltgt.ctypes.data,
                    out_glob.ctypes.data, out_rsh.ctypes.data, out_rx.ctypes.data, out_ry.ctypes.data,
                    out_prad.ctypes.data, out_psh.ctypes.data, out_pown.ctypes.data,
                    out_pc.ctypes.data, out_fc.ctypes.data,
                )
                live_rows: List[int] = []
                for row_i, (ci, _ws, _os, _oo, _es) in enumerate(wsims_info):
                    if out_done[row_i]:
                        w = int(out_win[row_i])
                        val_by_ci[ci] = 2.0 if w == player else (0.0 if w == 0 else -2.0)
                    else:
                        live_rows.append(row_i)
                        leaf_cis.append(ci)
                        leaf_heur.append(float(out_heur[row_i]))

                if live_rows:
                    idx_a = np.asarray(live_rows, dtype=np.int64)
                    cur_f = int(out_fc[idx_a].max()) if idx_a.size > 0 else 0
                    cur_t = mp + cur_f
                    ref_enc = wsims_info[live_rows[0]][4]
                    leaf_batch_dict = {
                        "tok": torch.from_numpy(out_tok[idx_a, :cur_t]).to(self.device),
                        "coords": torch.from_numpy(out_coords[idx_a, :cur_t]).to(self.device),
                        "ftgt": torch.from_numpy(out_ftgt[idx_a, :cur_t].astype(np.int64)).to(self.device),
                        "tok_mask": torch.from_numpy(out_tmask[idx_a, :cur_t].astype(np.bool_)).to(self.device),
                        "planet_mask": torch.from_numpy(out_pmask[idx_a].astype(np.bool_)).to(self.device),
                        "glob": torch.from_numpy(out_glob[idx_a]).to(self.device),
                        "raw_ships": torch.from_numpy(out_rsh[idx_a, :cur_t]).to(self.device),
                        "raw_x": torch.from_numpy(out_rx[idx_a, :cur_t]).to(self.device),
                        "raw_y": torch.from_numpy(out_ry[idx_a, :cur_t]).to(self.device),
                        "raw_p_rad": torch.from_numpy(out_prad[idx_a]).to(self.device),
                        "raw_p_ships": torch.from_numpy(out_psh[idx_a]).to(self.device),
                        "raw_p_own_sign": torch.from_numpy(out_pown[idx_a]).to(self.device),
                        "map_diag": torch.full((len(live_rows),), float(ref_enc.map_diag), device=self.device),
                        "fleet_speed": torch.full((len(live_rows),), float(ref_enc.fleet_speed), device=self.device),
                    }
            finally:
                for rc in root_cpps:
                    rc.close()
        else:
            leaf_encs: List[EncodedGen7State] = []
            for ci, ws, o_self, o_opp, _es in wsims_info:
                w2 = ws.clone()
                w2.step({player: o_self, opp_player: o_opp})
                for _ in range(max(0, int(horizon) - 1)):
                    if w2.done or w2.tick >= w2.max_ticks:
                        break
                    w2.step({})
                if w2.done:
                    w = w2.winner()
                    val_by_ci[ci] = 2.0 if w == player else (0.0 if w == 0 else -2.0)
                else:
                    leaf_encs.append(extract_gen7_state(w2, player, mirror_x=mx, mirror_y=my))
                    leaf_heur.append(_py_heuristic_fallback(w2, player))
                    leaf_cis.append(ci)
            if leaf_encs:
                leaf_batch_dict = _enc7_to_batch_tensors(leaf_encs, self.device)

        if leaf_batch_dict is not None and leaf_cis:
            ltok8, lglob8, lpair = augment_gen8_batch(
                leaf_batch_dict["tok"], leaf_batch_dict["coords"], leaf_batch_dict["ftgt"],
                leaf_batch_dict["glob"], leaf_batch_dict["tok_mask"], leaf_batch_dict["planet_mask"],
                leaf_batch_dict["raw_ships"], leaf_batch_dict["raw_x"], leaf_batch_dict["raw_y"],
                leaf_batch_dict["raw_p_rad"], leaf_batch_dict["raw_p_ships"], leaf_batch_dict["raw_p_own_sign"],
                leaf_batch_dict["map_diag"], leaf_batch_dict["fleet_speed"],
            )
            lh_cls, lh_ent = self.main_model.encode(ltok8, lpair, lglob8, leaf_batch_dict["tok_mask"])
            v_np = self.main_model.decode_value_only(
                lh_cls, lh_ent, leaf_batch_dict["tok_mask"], wdl_temp=self.wdl_temp
            ).cpu().numpy()
            for j, ci in enumerate(leaf_cis):
                val_by_ci[ci] = vw * float(v_np[j]) + (1.0 - vw) * float(leaf_heur[j])
        return val_by_ci

    @torch.no_grad()
    def _search_root(self, sim: GalconSim, player: int) -> Tuple[Optional[List[Order]], Optional[Dict[str, Any]]]:
        """Build the root candidate set shared by Search v3 and v4.

        Returns ``(orders, None)`` when the move is decided without search (early tick, nothing
        to move, confident policy, single candidate), else ``(None, ctx)`` with the encoded root,
        the ordered candidate list (policy at slot 0, HOLD pinned) and the opponent's policy reply.
        """
        match_t = float(sim.tick) * float(sim.tick_dt)
        if match_t < self.search_start_t:
            return GalconGen8Agent.act(self, sim, player), None
        if not any(p.owner == player for p in sim.planets.values()) and not any(
            fl.owner == player for fl in sim.fleets.values()
        ):
            return [], None

        mx, my = self._get_mirror(sim, player)
        enc = _extract_gen8_cpp_one(sim, player, mx, my)
        p_cnt = len(enc.planet_ids)
        if p_cnt == 0 or not np.any(enc.legal_targets):
            return [], None

        opp_player = 2 if player == 1 else 1
        net = self.active_model(sim)
        k_max = self.opening_k_max if match_t < self.opening_swap_t else self.midgame_k_max

        use_opp = self.enable_opp_reply and (
            any(p.owner == opp_player for p in sim.planets.values())
            or any(fl.owner == opp_player for fl in sim.fleets.values())
        )
        opp_enc: Optional[EncodedGen7State] = None
        if use_opp:
            omx, omy = self._get_mirror(sim, opp_player)
            opp_enc = _extract_gen8_cpp_one(sim, opp_player, omx, omy)
            if len(opp_enc.planet_ids) == 0 or not np.any(opp_enc.legal_targets):
                opp_enc = None
                use_opp = False

        # Batch [enc, opp_enc] into ONE root transformer encode call (2x faster root inference!)
        root_encs = [enc, opp_enc] if (use_opp and opp_enc is not None) else [enc]
        root_batch = _enc7_to_batch_tensors(root_encs, self.device)
        tok8_all, glob8_all, pair_all = augment_gen8_batch(
            root_batch["tok"], root_batch["coords"], root_batch["ftgt"], root_batch["glob"],
            root_batch["tok_mask"], root_batch["planet_mask"], root_batch["raw_ships"],
            root_batch["raw_x"], root_batch["raw_y"], root_batch["raw_p_rad"], root_batch["raw_p_ships"],
            root_batch["raw_p_own_sign"], root_batch["map_diag"], root_batch["fleet_speed"],
        )
        h_cls_all, h_ent_all = net.encode(tok8_all, pair_all, glob8_all, root_batch["tok_mask"])

        # Preserve exact compatibility if a test or subclass overrides/monkeypatches _decode_ar_suborders
        use_fast_batch_dec = (
            type(self)._decode_ar_suborders is GalconGen8Agent._decode_ar_suborders
            and "_decode_ar_suborders" not in self.__dict__
        )
        if not use_fast_batch_dec:
            batch = {k: (v[0:1] if isinstance(v, torch.Tensor) else v) for k, v in root_batch.items()}
            tok8 = tok8_all[0:1]
            h_cls = h_cls_all[0:1]
            h_ent = h_ent_all[0:1]
            ar_subs, _ar_lp, gate0_l, tgt0_l = self._decode_ar_suborders(
                enc, h_cls, h_ent, tok8, batch, k_max=k_max, model=net
            )
            ar_orders = decode_gen8_suborders_to_orders(sim, enc, ar_subs) if ar_subs else []
            if self.conf_skip_prob < 1.0:
                p_act0 = float(torch.sigmoid(gate0_l[0]).item())
                if not ar_orders and (1.0 - p_act0) >= self.conf_skip_prob:
                    return [], None
                if ar_orders and match_t >= self.opening_swap_t and p_act0 >= self.conf_skip_prob:
                    top1_tp = float(F.softmax(tgt0_l[0], dim=-1).max().item())
                    if (p_act0 * top1_tp) >= self.conf_skip_prob:
                        return ar_orders, None
            act0_lp = float(F.logsigmoid(gate0_l[0]).item())
            hold_lp = float(F.logsigmoid(-gate0_l[0]).item())
            tgt0_logp = F.log_softmax(tgt0_l[0], dim=-1)
            ar_tgt0 = int(ar_subs[0][0]) if ar_subs else -1
            ar_tgt0_lp = float(tgt0_logp[ar_tgt0].item()) if ar_tgt0 >= 0 else float(tgt0_logp.max().item())
            ar_key = _orders_canonical_key(ar_orders)
            cands_by_key: Dict[Tuple[Tuple[int, int, int, int], ...], Tuple[List[Order], float]] = {}

            def _add_fb(ords: List[Order], rel_lp: float) -> None:
                key = _orders_canonical_key(ords)
                rel_c = max(-1.5, min(0.0, float(rel_lp)))
                prev = cands_by_key.get(key)
                if prev is None or rel_c > prev[1]:
                    cands_by_key[key] = (ords, rel_c)

            def _add_syn_fb(ords: List[Order], rel_lp: float) -> None:
                subs = orders_to_gen8_suborders(enc, ords)
                if decode_gen8_suborders_to_orders(sim, enc, subs) == ords:
                    _add_fb(ords, rel_lp)

            _add_fb(ar_orders, 0.0)
            _add_fb([], 0.0 if not ar_orders else min(0.0, hold_lp - act0_lp))
            top_k_n = min(self.top_k, p_cnt)
            top_idxs = torch.topk(tgt0_l[0], k=top_k_n).indices.tolist()
            alt_orders_list: List[Tuple[List[Order], float]] = []
            for t_idx in top_idxs:
                if not enc.legal_targets[t_idx]:
                    continue
                s_alt, _, _, _ = self._decode_ar_suborders(
                    enc, h_cls, h_ent, tok8, batch, k_max=k_max, force_first_target=int(t_idx), model=net
                )
                o_alt = decode_gen8_suborders_to_orders(sim, enc, s_alt)
                if o_alt:
                    rel_t = (
                        float(tgt0_logp[t_idx].item()) - ar_tgt0_lp
                        if ar_orders
                        else (act0_lp - hold_lp) + (float(tgt0_logp[t_idx].item()) - ar_tgt0_lp)
                    )
                    rel_t = min(-0.05, rel_t)
                    _add_fb(o_alt, rel_t)
                    alt_orders_list.append((o_alt, rel_t))
            if len(alt_orders_list) >= 2:
                comp = _combine_disjoint_orders(alt_orders_list[0][0], alt_orders_list[1][0])
                if len(comp) > len(alt_orders_list[0][0]):
                    _add_syn_fb(comp, max(alt_orders_list[0][1], alt_orders_list[1][1]) - 0.12)
            t0_split = _make_tick0_split_candidate(sim, player)
            if t0_split:
                _add_syn_fb(t0_split, -0.20)
            if any(isinstance(o, RedirOrder) for o in ar_orders):
                _add_fb([o for o in ar_orders if not isinstance(o, RedirOrder)], -0.08)
            c_tact = _make_tactical_redirect_candidate(sim, player, ar_orders, enc, tok8, int(batch["max_p"]))
            if c_tact:
                _add_syn_fb(c_tact, -0.10)
            pinned_keys = [ar_key]
            hold_key = _orders_canonical_key([])
            if hold_key != ar_key:
                pinned_keys.append(hold_key)
            ordered = [cands_by_key[k] for k in pinned_keys]
            rest = sorted((v for k, v in cands_by_key.items() if k not in pinned_keys), key=lambda kv: -kv[1])
            ordered.extend(rest[: max(0, self.max_candidates - len(ordered))])
            if len(ordered) <= 1:
                return ar_orders, None
            opp_orders = []
            opp_gate0_l = opp_tgt0_l = opp_h_cls = opp_h_ent = opp_tok8 = opp_batch = None
            if use_opp and opp_enc is not None:
                opp_batch = {k: (v[1:2] if isinstance(v, torch.Tensor) else v) for k, v in root_batch.items()}
                opp_h_cls, opp_h_ent, opp_tok8 = h_cls_all[1:2], h_ent_all[1:2], tok8_all[1:2]
                opp_subs, _, opp_gate0_l, opp_tgt0_l = self._decode_ar_suborders(
                    opp_enc, opp_h_cls, opp_h_ent, opp_tok8, opp_batch, k_max=k_max, model=net
                )
                if opp_subs:
                    opp_orders = decode_gen8_suborders_to_orders(sim, opp_enc, opp_subs)
            return None, {
                "match_t": match_t, "enc": enc, "mx": mx, "my": my, "net": net, "k_max": k_max,
                "ar_orders": ar_orders, "ar_subs": ar_subs, "ordered": ordered, "opp_orders": opp_orders,
                "use_opp": use_opp, "opp_enc": opp_enc, "opp_player": opp_player,
                "gate0_l": gate0_l, "opp_gate0_l": opp_gate0_l, "opp_tgt0_l": opp_tgt0_l,
                "opp_h_cls": opp_h_cls, "opp_h_ent": opp_h_ent, "opp_tok8": opp_tok8, "opp_batch": opp_batch,
            }

        # Batched k=0 gate + target evaluation for [player, opp] in ONE call
        M_root = len(root_encs)
        P_root = int(root_batch["max_p"])
        T_root = int(tok8_all.shape[1])
        used_tgt0 = torch.zeros((M_root, P_root), dtype=torch.bool, device=self.device)
        used_fl0 = torch.zeros((M_root, T_root), dtype=torch.bool, device=self.device)
        comm0 = torch.zeros((M_root, P_root), dtype=torch.float32, device=self.device)
        lt0_all = compute_dynamic_legal_targets(
            root_batch["planet_mask"], root_batch["sel_mask"], root_batch["raw_ships"],
            used_tgt0, used_fl0, root_batch["ftgt"], P_root,
        )
        init_my0 = (
            root_batch["raw_ships"][:, :P_root] * (root_batch["raw_p_own_sign"] > 0.5).float()
        ).sum(dim=1).clamp(min=1.0)
        rem_my0 = (
            root_batch["raw_ships"][:, :P_root] * (root_batch["raw_p_own_sign"] > 0.5).float()
        ).sum(dim=1)
        step_sum0 = torch.stack(
            [
                (rem_my0 / init_my0).clamp(0.0, 1.0),
                torch.zeros(M_root, dtype=torch.float32, device=self.device),
                _legal_target_fraction(lt0_all),
                torch.exp(-root_batch["glob"][:, 0] * 6.0),
            ],
            dim=-1,
        )
        h_cls0_all = net.make_step_cls(h_cls_all, 0, step_sum0)
        gate0_all, tgt0_all = net.decode_gate_and_target(
            h_cls0_all, h_ent_all, root_batch["planet_mask"], lt0_all, 0,
            committed_to_tgt=comm0, used_tgt=used_tgt0,
        )
        if self.gate_bias != 0.0:
            gate0_all = gate0_all + self.gate_bias

        gate0_l = gate0_all[0:1]
        tgt0_l = tgt0_all[0:1]
        p_act0 = float(torch.sigmoid(gate0_l[0]).item())
        my_has_lt0 = bool(lt0_all[0].any())
        my_do_act0 = my_has_lt0 and (p_act0 >= self.gate_threshold)
        my_best_t0 = int(torch.argmax(tgt0_l[0]).item()) if my_do_act0 else -1

        # High-confidence early skip BEFORE decoding alt candidates or opponent reply!
        if self.conf_skip_prob < 1.0:
            if (not my_do_act0) and (1.0 - p_act0) >= self.conf_skip_prob:
                return [], None
            if my_do_act0 and match_t >= self.opening_swap_t and p_act0 >= self.conf_skip_prob:
                top1_tp = float(F.softmax(tgt0_l[0], dim=-1).max().item())
                if (p_act0 * top1_tp) >= self.conf_skip_prob:
                    h_own0 = net.sel_own_proj(h_ent_all[0:1])
                    ar_subs_skip = self._decode_ar_suborders_batch(
                        h_cls_all[0:1], h_ent_all[0:1], h_own0, h_cls0_all[0:1], tok8_all[0:1],
                        {k: (v[0:1] if isinstance(v, torch.Tensor) else v) for k, v in root_batch.items()},
                        [0], [my_best_t0], k_max=k_max, model=net,
                    )[0]
                    ar_ords_skip = decode_gen8_suborders_to_orders(sim, enc, ar_subs_skip) if ar_subs_skip else []
                    if ar_ords_skip:
                        return ar_ords_skip, None

        # Precompute sel_own_proj ONCE for [player, opp], then decode ALL root branches in ONE batched pass!
        h_own_all = net.sel_own_proj(h_ent_all)
        top_k_n = min(self.top_k, p_cnt)
        top_idxs = torch.topk(tgt0_l[0], k=top_k_n).indices.tolist()

        dec_rows: List[int] = []
        dec_tgts: List[int] = []
        ar_bidx = -1
        if my_do_act0:
            ar_bidx = len(dec_rows)
            dec_rows.append(0)
            dec_tgts.append(my_best_t0)

        alt_slots: List[Tuple[int, int]] = []  # (t_idx, batch_idx)
        for t_idx in top_idxs:
            if not enc.legal_targets[t_idx]:
                continue
            if my_do_act0 and int(t_idx) == my_best_t0:
                alt_slots.append((int(t_idx), ar_bidx))
            else:
                b_i = len(dec_rows)
                dec_rows.append(0)
                dec_tgts.append(int(t_idx))
                alt_slots.append((int(t_idx), b_i))

        opp_bidx = -1
        opp_gate0_l: Optional[torch.Tensor] = None
        opp_tgt0_l: Optional[torch.Tensor] = None
        opp_h_cls: Optional[torch.Tensor] = None
        opp_h_ent: Optional[torch.Tensor] = None
        opp_tok8: Optional[torch.Tensor] = None
        opp_batch: Optional[Dict[str, Any]] = None
        if use_opp and opp_enc is not None:
            opp_batch = {k: (v[1:2] if isinstance(v, torch.Tensor) else v) for k, v in root_batch.items()}
            opp_h_cls = h_cls_all[1:2]
            opp_h_ent = h_ent_all[1:2]
            opp_tok8 = tok8_all[1:2]
            opp_gate0_l = gate0_all[1:2]
            opp_tgt0_l = tgt0_all[1:2]
            if bool(lt0_all[1].any()) and float(torch.sigmoid(opp_gate0_l[0]).item()) >= self.gate_threshold:
                opp_bidx = len(dec_rows)
                dec_rows.append(1)
                dec_tgts.append(int(torch.argmax(opp_tgt0_l[0]).item()))

        decoded_all = self._decode_ar_suborders_batch(
            h_cls_all, h_ent_all, h_own_all, h_cls0_all, tok8_all, root_batch,
            dec_rows, dec_tgts, k_max=k_max, model=net,
        )

        ar_subs = decoded_all[ar_bidx] if ar_bidx >= 0 else []
        ar_orders = decode_gen8_suborders_to_orders(sim, enc, ar_subs) if ar_subs else []
        if self.conf_skip_prob < 1.0 and (not ar_orders) and (1.0 - p_act0) >= self.conf_skip_prob:
            return [], None

        # Calibrated apples-to-apples relative priors anchored at ar_orders = 0.0
        # (prevents multi-order AR log-prob sum from penalizing sends vs single-Bernoulli HOLD)
        act0_lp = float(F.logsigmoid(gate0_l[0]).item())
        hold_lp = float(F.logsigmoid(-gate0_l[0]).item())
        tgt0_logp = F.log_softmax(tgt0_l[0], dim=-1)
        ar_tgt0 = int(ar_subs[0][0]) if ar_subs else -1
        ar_tgt0_lp = float(tgt0_logp[ar_tgt0].item()) if ar_tgt0 >= 0 else float(tgt0_logp.max().item())
        ar_key = _orders_canonical_key(ar_orders)

        cands_by_key: Dict[Tuple[Tuple[int, int, int, int], ...], Tuple[List[Order], float]] = {}

        def _add(ords: List[Order], rel_lp: float) -> None:
            key = _orders_canonical_key(ords)
            rel_c = max(-1.5, min(0.0, float(rel_lp)))
            prev = cands_by_key.get(key)
            if prev is None or rel_c > prev[1]:
                cands_by_key[key] = (ords, rel_c)

        def _add_synthetic(ords: List[Order], rel_lp: float) -> None:
            # Unlike AR outputs, merged and tactical orders may exceed the slot budget
            # or mix percentages at one target. Order matters for sequential sends.
            subs = orders_to_gen8_suborders(enc, ords)
            if decode_gen8_suborders_to_orders(sim, enc, subs) == ords:
                _add(ords, rel_lp)

        _add(ar_orders, 0.0)
        hold_rel = 0.0 if not ar_orders else min(0.0, hold_lp - act0_lp)
        _add([], hold_rel)

        alt_orders_list: List[Tuple[List[Order], float]] = []
        for t_idx, b_i in alt_slots:
            o_alt = ar_orders if b_i == ar_bidx else decode_gen8_suborders_to_orders(sim, enc, decoded_all[b_i])
            if o_alt:
                if ar_orders:
                    rel_t = float(tgt0_logp[t_idx].item()) - ar_tgt0_lp
                else:
                    rel_t = (act0_lp - hold_lp) + (float(tgt0_logp[t_idx].item()) - ar_tgt0_lp)
                rel_t = min(-0.05, rel_t)
                _add(o_alt, rel_t)
                alt_orders_list.append((o_alt, rel_t))

        if len(alt_orders_list) >= 2:
            comp = _combine_disjoint_orders(alt_orders_list[0][0], alt_orders_list[1][0])
            if len(comp) > len(alt_orders_list[0][0]):
                _add_synthetic(comp, max(alt_orders_list[0][1], alt_orders_list[1][1]) - 0.12)

        t0_split = _make_tick0_split_candidate(sim, player)
        if t0_split:
            _add_synthetic(t0_split, -0.20)

        # Redirect discipline candidates: c2 (redirect-stripped AR) + c6 (tactical fleet redirect)
        if any(isinstance(o, RedirOrder) for o in ar_orders):
            c_noredir = [o for o in ar_orders if not isinstance(o, RedirOrder)]
            _add(c_noredir, -0.08)
        tok8 = tok8_all[0:1]
        c_tact_redir = _make_tactical_redirect_candidate(
            sim, player, ar_orders, enc, tok8, P_root
        )
        if c_tact_redir:
            _add_synthetic(c_tact_redir, -0.10)

        # Pin BOTH ar_orders (slot 0) and HOLD so multi-order policy moves are never evicted
        pinned_keys = [ar_key]
        hold_key = _orders_canonical_key([])
        if hold_key != ar_key:
            pinned_keys.append(hold_key)
        ordered: List[Tuple[List[Order], float]] = [cands_by_key[k] for k in pinned_keys]
        rest = sorted((v for k, v in cands_by_key.items() if k not in pinned_keys), key=lambda kv: -kv[1])
        ordered.extend(rest[: max(0, self.max_candidates - len(ordered))])
        if len(ordered) <= 1:
            return ar_orders, None

        opp_orders: List[Order] = []
        if opp_bidx >= 0 and opp_enc is not None:
            opp_subs = decoded_all[opp_bidx]
            if opp_subs:
                opp_orders = decode_gen8_suborders_to_orders(sim, opp_enc, opp_subs)

        return None, {
            "match_t": match_t, "enc": enc, "mx": mx, "my": my, "net": net, "k_max": k_max,
            "ar_orders": ar_orders, "ar_subs": ar_subs, "ordered": ordered, "opp_orders": opp_orders,
            "use_opp": use_opp, "opp_enc": opp_enc, "opp_player": opp_player,
            "gate0_l": gate0_l, "opp_gate0_l": opp_gate0_l, "opp_tgt0_l": opp_tgt0_l,
            "opp_h_cls": opp_h_cls, "opp_h_ent": opp_h_ent, "opp_tok8": opp_tok8, "opp_batch": opp_batch,
        }

    @torch.no_grad()
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        early, ctx = self._search_root(sim, player)
        if ctx is None:
            return early if early is not None else []
        match_t = ctx["match_t"]
        enc, mx, my = ctx["enc"], ctx["mx"], ctx["my"]
        ar_orders, ordered, opp_orders = ctx["ar_orders"], ctx["ordered"], ctx["opp_orders"]
        opp_player = ctx["opp_player"]
        horizon = self.rollout_horizon_open if match_t < self.opening_swap_t else self.rollout_horizon_mid
        val_by_ci = self._eval_candidates_batch(
            sim, player, enc, mx, my, ordered, opp_orders, horizon, opp_enc=ctx.get("opp_enc")
        )

        # ar_orders is always slot 0; only challenge when 1-ply beats ar_orders by >= override_margin_1ply
        s_by_ci = {ci: val_by_ci[ci] + self.prior_weight * ordered[ci][1] for ci in range(len(ordered))}
        scored = sorted(((sc, ci) for ci, sc in s_by_ci.items()), key=lambda x: -x[0])
        best_sc, best_ci = scored[0]
        if best_ci == 0 or (best_sc - s_by_ci[0]) < self.override_margin_1ply:
            return ar_orders

        # Active 2-ply reactive override verification: confirm challenger vs ar_orders with both seats replying at t+ply2_step
        if self.enable_2ply_tiebreak and match_t >= 2.0:
            pair_cis = [0, best_ci]
            v2_by_ci: Dict[int, float] = {}
            live_wsims: Dict[int, Tuple[GalconSim, EncodedGen7State]] = {}
            ply2_encs: List[EncodedGen7State] = []
            ply2_meta: List[Tuple[int, int, GalconSim, EncodedGen7State]] = []  # (ci, pl, wsim, enc)

            for ci in pair_cis:
                wsim = sim.clone()
                wsim.step({player: ordered[ci][0], opp_player: opp_orders})
                for _ in range(max(0, self.ply2_step - 1)):
                    if wsim.done:
                        break
                    wsim.step({})
                if wsim.done:
                    w = wsim.winner()
                    v2_by_ci[ci] = 2.0 if w == player else (0.0 if w == 0 else -2.0)
                    continue
                enc_s = _extract_gen8_cpp_one(wsim, player, mx, my)
                live_wsims[ci] = (wsim, enc_s)
                if len(enc_s.planet_ids) > 0 and np.any(enc_s.legal_targets) and (
                    any(p.owner == player for p in wsim.planets.values())
                    or any(fl.owner == player for fl in wsim.fleets.values())
                ):
                    ply2_encs.append(enc_s)
                    ply2_meta.append((ci, player, wsim, enc_s))
                if self.enable_opp_reply and (
                    any(p.owner == opp_player for p in wsim.planets.values())
                    or any(fl.owner == opp_player for fl in wsim.fleets.values())
                ):
                    omx2, omy2 = self._get_mirror(wsim, opp_player)
                    enc_o = _extract_gen8_cpp_one(wsim, opp_player, omx2, omy2)
                    if len(enc_o.planet_ids) > 0 and np.any(enc_o.legal_targets):
                        ply2_encs.append(enc_o)
                        ply2_meta.append((ci, opp_player, wsim, enc_o))

            orders_2: Dict[Tuple[int, int], List[Order]] = {}
            if ply2_encs:
                net2 = self.active_model(ply2_meta[0][2])
                t2 = float(ply2_meta[0][2].tick) * float(ply2_meta[0][2].tick_dt)
                k2 = self.opening_k_max if t2 < self.opening_swap_t else self.midgame_k_max
                p2_batch = _enc7_to_batch_tensors(ply2_encs, self.device)
                t8_2, g8_2, pr_2 = augment_gen8_batch(
                    p2_batch["tok"], p2_batch["coords"], p2_batch["ftgt"], p2_batch["glob"],
                    p2_batch["tok_mask"], p2_batch["planet_mask"], p2_batch["raw_ships"],
                    p2_batch["raw_x"], p2_batch["raw_y"], p2_batch["raw_p_rad"], p2_batch["raw_p_ships"],
                    p2_batch["raw_p_own_sign"], p2_batch["map_diag"], p2_batch["fleet_speed"],
                )
                hc2, he2 = net2.encode(t8_2, pr_2, g8_2, p2_batch["tok_mask"])
                for row_i, (ci, pl, wsim, e_row) in enumerate(ply2_meta):
                    sub_b = {k: (v[row_i : row_i + 1] if isinstance(v, torch.Tensor) else v) for k, v in p2_batch.items()}
                    s2, _, _, _ = self._decode_ar_suborders(
                        e_row, hc2[row_i : row_i + 1], he2[row_i : row_i + 1],
                        t8_2[row_i : row_i + 1], sub_b, k_max=k2, model=net2,
                    )
                    orders_2[(ci, pl)] = decode_gen8_suborders_to_orders(wsim, e_row, s2) if s2 else []

            if live_wsims:
                wsims_info = [
                    (ci, wsim, orders_2.get((ci, player), []), orders_2.get((ci, opp_player), []), enc_s)
                    for ci, (wsim, enc_s) in live_wsims.items()
                ]
                v2_by_ci.update(self._eval_ply2_batch(wsims_info, player, mx, my, horizon=self.ply2_horizon))

            s2_ar = v2_by_ci.get(0, val_by_ci[0])
            s2_ch = v2_by_ci.get(best_ci, val_by_ci[best_ci]) + self.prior_weight * ordered[best_ci][1]
            if (s2_ch - s2_ar) < self.override_margin_2ply:
                return ar_orders

        return ordered[best_ci][0]


__all__ = [
    "GEN8_AUX_HORIZONS",
    "GEN8_DEFAULT_GATE_THRESHOLD",
    "GEN8_DEFAULT_REDIR_THRESHOLD",
    "GEN8_DEFAULT_SEL_THRESHOLD",
    "GEN8_GLOB_DIM",
    "GEN8_MARGIN_HORIZONS",
    "GEN8_MAX_FLEETS",
    "GEN8_MAX_PLANETS",
    "GEN8_MAX_SUBORDERS",
    "GEN8_MIDGAME_K_MAX",
    "GEN8_NUM_PCT_BUCKETS",
    "GEN8_OPENING_K_MAX",
    "GEN8_OPENING_SWAP_T",
    "GEN8_PAIR_DIM",
    "GEN8_SEL_EXTRA_DIM",
    "GEN8_TOKEN_DIM",
    "GalconGen8Agent",
    "GalconGen8SearchAgent",
    "GalconGen8Transformer",
    "augment_gen8_batch",
    "build_galcon_gen8_transformer",
    "compute_dynamic_legal_targets",
    "compute_gen8_sel_extra_batch",
    "decode_gen8_suborders_to_orders",
    "is_gen8_checkpoint",
    "load_gen8_bundle",
    "load_gen8_full_bundle",
    "load_gen8_state_dict",
    "orders_to_gen8_suborders",
    "save_gen8_checkpoint",
]
