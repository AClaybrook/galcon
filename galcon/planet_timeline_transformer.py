"""Gen 2-4 ``PlanetTimelineTransformer`` trunk used by Galcon's legacy (pre-Gen 5) checkpoints.

Vendored verbatim (network classes only) from ``orbit_wars_bot/planet_transformer.py`` in
``AClaybrook/orbit-wars-lightzero`` so this repo has no dependency on the Orbit Wars package.
Checkpoints store ``state_dict`` + ``model_config``, so they load unchanged.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PLANET_FEAT_DIM = 22
TIMELINE_FEAT_DIM = 8
EDGE_FEAT_DIM = 12


class _ResConv1dBlock(nn.Module):
    """Residual 1D convolution + GELU + LayerNorm over planet timeline channels."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        pad = int(kernel_size) // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=int(kernel_size), padding=pad)
        self.res_proj = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None
        self.norm = nn.LayerNorm(out_ch)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        mask_ntc: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        res = self.res_proj(x) if self.res_proj is not None else x
        y = F.gelu(self.conv(x)) + res
        is_cpu = y.device.type == "cpu"
        y_t = y.transpose(1, 2)
        if is_cpu:
            y_t = y_t.contiguous()
        y_t = self.norm(y_t)
        if mask_ntc is not None:
            y_t = y_t * mask_ntc
            out = y_t.transpose(1, 2)
            return out.contiguous() if is_cpu else out
        out = y_t.transpose(1, 2)
        if is_cpu:
            out = out.contiguous()
        if mask is not None:
            out = out * mask
        return out


class _EdgeBiasedTransformerLayer(nn.Module):
    """Pre-LN Multi-Head Self-Attention block with directed pairwise edge bias."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        dim_ff: int = 256,
        edge_dim: int = EDGE_FEAT_DIM,
        use_geglu: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_geglu = bool(use_geglu)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_bias = nn.Linear(edge_dim, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        if self.use_geglu:
            self.ffn_wi = nn.Linear(d_model, 2 * dim_ff)
            self.ffn_wo = nn.Linear(dim_ff, d_model)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(d_model, dim_ff),
                nn.GELU(),
                nn.Linear(dim_ff, d_model),
            )

    def forward(self, x: torch.Tensor, edge_feats: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D), edge_feats: (B, N, N, E), pad_mask: (B, N) True where valid
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, N, H, Dh)
        q = q.transpose(1, 2)  # (B, H, N, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        # Add learned pairwise edge attention bias
        bias = self.edge_bias(edge_feats).permute(0, 3, 1, 2)  # (B, H, N, N)
        attn = attn + bias

        # Mask out padded planet slots
        key_mask = (~pad_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
        neg_inf = -1e4 if attn.dtype == torch.float16 else -1e9
        attn = attn.masked_fill(key_mask, neg_inf)
        probs = F.softmax(attn, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.out_proj(out)
        if self.use_geglu:
            a, b = self.ffn_wi(self.norm2(x)).chunk(2, dim=-1)
            x = x + self.ffn_wo(F.gelu(a) * b)
        else:
            x = x + self.ffn(self.norm2(x))
        return x


class PlanetTimelineTransformer(nn.Module):
    """Entity-level Planet-Timeline Transformer with per-planet action & global value heads."""

    def __init__(
        self,
        planet_dim: int = PLANET_FEAT_DIM,
        timeline_dim: int = TIMELINE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        dim_ff: int = 256,
        use_aux_future: bool = False,
        feature_version: int = 1,
        arch_version: int = 1,
        target_cond_launch: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.use_aux_future = bool(use_aux_future)
        self.timeline_dim = int(timeline_dim)
        self.feature_version = int(feature_version)
        self.arch_version = int(arch_version)
        self.target_cond_launch = bool(target_cond_launch)
        self.n_heads = int(n_heads)
        self.head_dim = int(d_model // n_heads)
        self.config = {
            "planet_dim": planet_dim,
            "timeline_dim": timeline_dim,
            "edge_dim": edge_dim,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "dim_ff": dim_ff,
        }
        if self.use_aux_future:
            self.config["use_aux_future"] = True
        if self.feature_version > 1:
            self.config["feature_version"] = self.feature_version
        if self.arch_version > 1:
            self.config["arch_version"] = self.arch_version
        if self.target_cond_launch:
            self.config["target_cond_launch"] = True

        # 1D-CNN encoder over the 20-step arrival & ownership timeline per planet
        if self.arch_version >= 3:
            tl_in_ch = timeline_dim + 5  # + [lin_ships, lin_my_in, lin_en_in, lin_cap, prod]
            self.timeline_blocks = nn.ModuleList(
                [
                    _ResConv1dBlock(tl_in_ch, 128, kernel_size=5),
                    _ResConv1dBlock(128, 128, kernel_size=5),
                    _ResConv1dBlock(128, 128, kernel_size=5),
                    _ResConv1dBlock(128, 128, kernel_size=5),
                ]
            )
            tl_pool_dim = 256
        elif self.arch_version >= 2:
            self.timeline_blocks = nn.ModuleList(
                [
                    _ResConv1dBlock(timeline_dim, 64, kernel_size=3),
                    _ResConv1dBlock(64, 64, kernel_size=3),
                    _ResConv1dBlock(64, 64, kernel_size=3),
                ]
            )
            tl_pool_dim = 128
        else:
            self.timeline_conv = nn.Sequential(
                nn.Conv1d(timeline_dim, 48, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(48, 64, kernel_size=3, padding=1),
                nn.GELU(),
            )
            tl_pool_dim = 128
        self.node_in = nn.Sequential(
            nn.Linear(planet_dim + tl_pool_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        use_geglu = self.arch_version >= 2
        self.layers = nn.ModuleList(
            [_EdgeBiasedTransformerLayer(d_model, n_heads, dim_ff, edge_dim, use_geglu=use_geglu) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.src_proj = nn.Linear(d_model, d_model // 2)
        self.dst_proj = nn.Linear(d_model, d_model // 2)
        self.edge_proj = nn.Linear(edge_dim, d_model // 2)
        if self.arch_version >= 2:
            self.launch_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )
            self.tgt_q = nn.Linear(d_model, d_model)
            self.tgt_k = nn.Linear(d_model, d_model)
            self.tgt_head_weights = nn.Parameter(torch.zeros(n_heads))
            self.edge_target_head = nn.Sequential(
                nn.Linear(edge_dim, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )
            self.frac_head = nn.Sequential(
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )
            self.launch_ctx_head: Optional[nn.Module] = None
            if self.target_cond_launch:
                # Zero-initialized target-aware residual on launch logit for bit-exact PT-v3 warm-start
                self.launch_ctx_head = nn.Sequential(
                    nn.Linear(2 * d_model + edge_dim + 3, d_model // 2),
                    nn.GELU(),
                    nn.Linear(d_model // 2, 1),
                )
                nn.init.zeros_(self.launch_ctx_head[-1].weight)
                nn.init.zeros_(self.launch_ctx_head[-1].bias)
        else:
            # Per-planet HOLD logit
            self.hold_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
            )
            # Pairwise target logit & send-fraction head conditioned on (h_src, h_dst, edge_feat)
            self.pair_head = nn.Sequential(
                nn.GELU(),
                nn.Linear(d_model // 2, 2),  # [target_logit, frac_logit]
            )

        # Global value head (attention + mean pooled in PT-v3; attention pooled in PT-v1/v2)
        self.val_attn = nn.Linear(d_model, 1)
        if self.arch_version >= 3:
            self.val_head = nn.Sequential(
                nn.Linear(2 * d_model, 128),
                nn.GELU(),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
        else:
            self.val_head = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

        # Optional training-only auxiliary future-state world-model head (inspired by #7 Audun):
        # predicts [owner_mine, owner_enemy, owner_neutral, log1p_ships_norm] at t + 10.
        # Never invoked during inference -> zero latency cost.
        self.aux_future_head: Optional[nn.Module] = None
        if self.use_aux_future:
            self.aux_future_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 4),
            )

    def _compute_value(self, h: torch.Tensor, pad_mask: torch.Tensor, neg_inf: float, detach_value: bool) -> torch.Tensor:
        h_v = h.detach() if detach_value else h
        va = self.val_attn(h_v).squeeze(-1).masked_fill(~pad_mask, neg_inf)
        vw = F.softmax(va, dim=-1).unsqueeze(-1)
        pooled_attn = (h_v * vw).sum(dim=1)
        if self.arch_version >= 3:
            pm_f = pad_mask.unsqueeze(-1).to(h_v.dtype)
            pooled_mean = (h_v * pm_f).sum(dim=1) / pm_f.sum(dim=1).clamp_min(1.0)
            pooled = torch.cat([pooled_attn, pooled_mean], dim=-1)
        else:
            pooled = pooled_attn
        return torch.tanh(self.val_head(pooled).squeeze(-1))

    def forward(
        self,
        planet_feats: torch.Tensor,
        timeline_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        pad_mask: torch.Tensor,
        *,
        return_aux: bool = False,
        legal_edges: Optional[torch.Tensor] = None,
        compute_frac: bool = True,
        value_only: bool = False,
        detach_value: bool = False,
    ):
        """Forward pass.

        Args:
            planet_feats: ``(B, N, PLANET_FEAT_DIM)``
            timeline_feats: ``(B, N, T, TIMELINE_FEAT_DIM)``
            edge_feats: ``(B, N, N, EDGE_FEAT_DIM)``
            pad_mask: ``(B, N)`` bool, True for valid planets.
            return_aux: When ``True`` (and ``use_aux_future=True``), returns a 4-tuple
                including ``aux_future`` of shape ``(B, N, 4)``.
            legal_edges: Optional ``(B, N, N)`` bool mask for legal targets in ``arch_version >= 2``.
            detach_value: When ``True``, stops gradients from ``val_head`` into the shared trunk.

        Returns:
            action_logits: ``(B, N, N + 1)`` where index ``0`` is HOLD and ``1 + j`` is target ``j``.
            frac_preds: ``(B, N, N)`` in ``(0, 1)`` predicted send fraction for ``(i -> j)``.
            value: ``(B,)`` predicted outcome in ``[-1, +1]``.
        """
        if timeline_feats.shape[-1] > self.timeline_dim:
            timeline_feats = timeline_feats[..., : self.timeline_dim]
        B, N, T, Ct = timeline_feats.shape
        neg_inf = -1e4 if planet_feats.dtype == torch.float16 else -1e9
        if self.arch_version >= 3:
            zeros_bn = torch.zeros((B, N), dtype=planet_feats.dtype, device=planet_feats.device)
            if Ct >= 14:
                t0_en = (planet_feats[..., 13] + planet_feats[..., 14] + planet_feats[..., 15]).clamp(0.0, 1.0)
                t0_ships_lin = (torch.exp((planet_feats[..., 10] * 6.0).clamp(0.0, 9.0)) - 1.0).clamp_min(0.0)
                t0_cap_log = torch.where(
                    planet_feats[..., 12] > 0.5,
                    zeros_bn,
                    torch.log1p(t0_ships_lin + 1.0) / 6.0,
                )
                t0_slice = torch.stack(
                    [
                        planet_feats[..., 11],
                        planet_feats[..., 12],
                        t0_en,
                        planet_feats[..., 10],
                        zeros_bn,
                        zeros_bn,
                        zeros_bn,
                        zeros_bn,
                        planet_feats[..., 0],
                        planet_feats[..., 1],
                        planet_feats[..., 4] * (50.0 / 70.0),
                        pad_mask.to(planet_feats.dtype),
                        t0_cap_log,
                        planet_feats[..., 16],
                    ],
                    dim=-1,
                ).unsqueeze(2)  # (B, N, 1, 14)
                tl_seq = torch.cat([t0_slice, timeline_feats], dim=2)  # (B, N, T+1, 14)
                t_valid = (tl_seq[..., 11] > 0.5) & pad_mask.unsqueeze(-1)
                lin_cap = ((torch.exp((tl_seq[..., 12] * 6.0).clamp(0.0, 9.0)) - 1.0) / 100.0).clamp(0.0, 10.0)
            else:
                tl_seq = timeline_feats
                t_valid = pad_mask.unsqueeze(-1).expand(B, N, T)
                lin_cap = torch.zeros((B, N, T), dtype=planet_feats.dtype, device=planet_feats.device)

            T_eff = tl_seq.shape[2]
            if Ct >= 14:
                lin_src = torch.cat([tl_seq[..., 3:6], tl_seq[..., 12:13]], dim=-1)
                lin_4 = ((torch.exp((lin_src * 6.0).clamp(0.0, 9.0)) - 1.0) / 100.0).clamp(0.0, 10.0)
            else:
                lin_3 = ((torch.exp((tl_seq[..., 3:6] * 6.0).clamp(0.0, 9.0)) - 1.0) / 100.0).clamp(0.0, 10.0)
                lin_4 = torch.cat([lin_3, lin_cap.unsqueeze(-1)], dim=-1)
            prod_seq = planet_feats[..., 9:10].unsqueeze(2).expand(B, N, T_eff, 1)
            tl_aug = torch.cat([tl_seq, lin_4, prod_seq], dim=-1)  # (B, N, T_eff, Ct+5)
            t_valid_bn = t_valid.reshape(B * N, 1, T_eff)
            t_valid_f = t_valid_bn.to(tl_aug.dtype)
            t_valid_ntc = t_valid_f.transpose(1, 2)
            tl_in = tl_aug.reshape(B * N, T_eff, -1).transpose(1, 2) * t_valid_f
            if tl_in.device.type == "cpu":
                tl_in = tl_in.contiguous()
                t_valid_ntc = t_valid_ntc.contiguous()

            # On CPU inference/rollouts with padded boards, pack only valid planets before 4x Conv1D
            # (cuts Conv1D compute proportionally to padding with zero shader-cache overhead).
            if (not tl_in.requires_grad) and tl_in.device.type == "cpu":
                flat_pm = pad_mask.reshape(-1)
                if not bool(flat_pm.all()):
                    v_idx = flat_pm.nonzero(as_tuple=False).squeeze(-1)
                    if v_idx.numel() == 0:
                        tl_pool = torch.zeros((B, N, 256), dtype=tl_in.dtype, device=tl_in.device)
                    else:
                        tl_sub = tl_in.index_select(0, v_idx)
                        tv_sub_f = t_valid_f.index_select(0, v_idx)
                        tv_sub_ntc = t_valid_ntc.index_select(0, v_idx)
                        tv_sub_bn = t_valid_bn.index_select(0, v_idx)
                        tl_h = tl_sub
                        for blk in self.timeline_blocks:
                            tl_h = blk(tl_h, mask_ntc=tv_sub_ntc)
                        tl_mean = tl_h.sum(dim=-1) / tv_sub_f.sum(dim=-1).clamp_min(1.0)
                        any_v = tv_sub_bn.any(dim=-1)
                        tl_max_raw = tl_h.masked_fill(~tv_sub_bn, neg_inf).amax(dim=-1)
                        tl_max = torch.where(any_v, tl_max_raw, torch.zeros_like(tl_mean))
                        pool_sub = torch.cat([tl_mean, tl_max], dim=-1)
                        pool_full = torch.zeros((B * N, 256), dtype=pool_sub.dtype, device=pool_sub.device)
                        pool_full.index_copy_(0, v_idx, pool_sub)
                        tl_pool = pool_full.view(B, N, 256)
                else:
                    tl_h = tl_in
                    for blk in self.timeline_blocks:
                        tl_h = blk(tl_h, mask_ntc=t_valid_ntc)
                    tl_mean = tl_h.sum(dim=-1) / t_valid_f.sum(dim=-1).clamp_min(1.0)
                    any_v = t_valid_bn.any(dim=-1)
                    tl_max_raw = tl_h.masked_fill(~t_valid_bn, neg_inf).amax(dim=-1)
                    tl_max = torch.where(any_v, tl_max_raw, torch.zeros_like(tl_mean))
                    tl_pool = torch.cat([tl_mean, tl_max], dim=-1).view(B, N, 256)
            else:
                tl_h = tl_in
                for blk in self.timeline_blocks:
                    tl_h = blk(tl_h, mask_ntc=t_valid_ntc)
                tl_mean = tl_h.sum(dim=-1) / t_valid_f.sum(dim=-1).clamp_min(1.0)
                any_v = t_valid_bn.any(dim=-1)  # (B*N, 1)
                tl_max_raw = tl_h.masked_fill(~t_valid_bn, neg_inf).amax(dim=-1)
                tl_max = torch.where(any_v, tl_max_raw, torch.zeros_like(tl_mean))
                tl_pool = torch.cat([tl_mean, tl_max], dim=-1).view(B, N, 256)
        elif self.arch_version >= 2:
            tl = timeline_feats.reshape(B * N, T, Ct).transpose(1, 2)  # (B*N, Ct, T)
            tl_h = tl
            for blk in self.timeline_blocks:
                tl_h = blk(tl_h)
            tl_pool = torch.cat([tl_h.mean(dim=-1), tl_h.amax(dim=-1)], dim=-1).view(B, N, 128)
        else:
            tl = timeline_feats.reshape(B * N, T, Ct).transpose(1, 2)  # (B*N, Ct, T)
            tl_h = self.timeline_conv(tl)  # (B*N, 64, T)
            tl_pool = torch.cat([tl_h.mean(dim=-1), tl_h.amax(dim=-1)], dim=-1).view(B, N, 128)

        x = self.node_in(torch.cat([planet_feats, tl_pool], dim=-1))
        if self.arch_version >= 3:
            x = x * pad_mask.unsqueeze(-1).to(x.dtype)
        for layer in self.layers:
            x = layer(x, edge_feats, pad_mask)
        h = self.final_norm(x)  # (B, N, D)
        if self.arch_version >= 3:
            h = h * pad_mask.unsqueeze(-1).to(h.dtype)

        if value_only:
            value = self._compute_value(h, pad_mask, neg_inf, detach_value=detach_value)
            if return_aux and self.aux_future_head is not None:
                return None, None, value, self.aux_future_head(h)
            return None, None, value

        if self.arch_version >= 2:
            q = self.tgt_q(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.tgt_k(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            hw = F.softmax(self.tgt_head_weights, dim=0).view(1, self.n_heads, 1, 1)
            raw_tgt = (scores * hw).sum(dim=1) + self.edge_target_head(edge_feats).squeeze(-1)

            if legal_edges is not None:
                tgt_mask = legal_edges.bool()
            else:
                tgt_mask = (
                    pad_mask.unsqueeze(2)
                    & pad_mask.unsqueeze(1)
                    & (~torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0))
                )
            has_legal = tgt_mask.any(dim=-1, keepdim=True)
            safe_mask = tgt_mask | (~has_legal)
            log_p_tgt = F.log_softmax(raw_tgt.masked_fill(~safe_mask, neg_inf), dim=-1).masked_fill(~tgt_mask, neg_inf)

            launch_logit = self.launch_head(h)  # (B, N, 1)
            if self.launch_ctx_head is not None:
                p_tgt = log_p_tgt.exp().masked_fill(~tgt_mask, 0.0)
                h_tgt = torch.bmm(p_tgt, h)
                e_tgt = (p_tgt.unsqueeze(-1) * edge_feats).sum(dim=2)
                max_p_tgt = p_tgt.amax(dim=-1, keepdim=True)
                safe_lp_tgt = log_p_tgt.masked_fill(~tgt_mask, 0.0)
                tgt_ent = -(p_tgt * safe_lp_tgt).sum(dim=-1, keepdim=True)
                best_raw = raw_tgt.masked_fill(~safe_mask, neg_inf).amax(dim=-1, keepdim=True)
                best_raw = torch.where(has_legal, best_raw.clamp(-10.0, 10.0) * 0.1, torch.zeros_like(best_raw))
                launch_ctx = torch.cat([h, h_tgt, e_tgt, max_p_tgt, tgt_ent, best_raw], dim=-1)
                launch_logit = launch_logit + self.launch_ctx_head(launch_ctx) * pad_mask.unsqueeze(-1).to(h.dtype)

            launch_lp2 = F.log_softmax(torch.cat([torch.zeros_like(launch_logit), launch_logit], dim=-1), dim=-1)
            log_p_hold = launch_lp2[..., :1]
            log_p_launch = launch_lp2[..., 1:2]
            action_logits = torch.cat([log_p_hold, log_p_launch + log_p_tgt], dim=-1)
            if compute_frac:
                pair_in = (
                    self.src_proj(h).unsqueeze(2)
                    + self.dst_proj(h).unsqueeze(1)
                    + self.edge_proj(edge_feats)
                )  # (B, N, N, D/2)
                frac_preds = torch.sigmoid(self.frac_head(pair_in).squeeze(-1))
            else:
                frac_preds = None
        else:
            pair_in = (
                self.src_proj(h).unsqueeze(2)
                + self.dst_proj(h).unsqueeze(1)
                + self.edge_proj(edge_feats)
            )  # (B, N, N, D/2)
            hold_logit = self.hold_head(h)  # (B, N, 1)
            pair_out = self.pair_head(pair_in)  # (B, N, N, 2)
            target_logits = pair_out[..., 0]  # (B, N, N)
            frac_preds = torch.sigmoid(pair_out[..., 1])  # (B, N, N)
            action_logits = torch.cat([hold_logit, target_logits], dim=-1)  # (B, N, N + 1)

        value = self._compute_value(h, pad_mask, neg_inf, detach_value=detach_value)
        if return_aux and self.aux_future_head is not None:
            aux_future = self.aux_future_head(h)  # (B, N, 4)
            return action_logits, frac_preds, value, aux_future
        return action_logits, frac_preds, value


