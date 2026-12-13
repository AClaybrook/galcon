#!/usr/bin/env python3
"""Exact function-preserving depth expansion (Net2DeeperNet) for Gen 8 transformers.

Copies all weights of a trained ``GalconGen8Transformer`` (e.g. ``4L x 128d``) into a
deeper model (e.g. ``6L x 128d``) with zero-initialized residual output projections
(``out_proj`` and ``ffn.w_down``) on the newly appended Pre-Norm transformer blocks.

Because ``Gen7RelationalBlock`` is pure Pre-Norm residual (``x + out_proj(...)``,
``x + ffn(...)``), the expanded checkpoint matches the source model's encodings, value
predictions, and autoregressive policy logits to floating-point precision on Step 0,
allowing RL to warm-start at full champion strength with zero catch-up games.

Example:
    python3 scripts/expand_gen8_depth.py \
        --in-ckpt checkpoints/galcon_gen8_pure.pt \
        --target-layers 6 \
        --reset-games \
        --out /tmp/galcon_gen8_6l128_warm.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from galcon.gen8_model import (
    GEN8_GLOB_DIM,
    GEN8_TOKEN_DIM,
    GalconGen8Transformer,
    load_gen8_full_bundle,
    save_gen8_checkpoint,
)


def _source_layer_index(new_layer_idx: int, src_layers: int, dst_layers: int) -> int:
    """Map an appended layer index to a distinct late source layer for symmetry breaking."""
    offset_from_end = dst_layers - new_layer_idx
    return (src_layers - offset_from_end) % src_layers


def expand_gen8_depth(
    src_model: GalconGen8Transformer,
    target_layers: int,
    *,
    init_mode: str = "copy_tail",
) -> GalconGen8Transformer:
    """Return a deeper ``GalconGen8Transformer`` that is functionally identical to ``src_model``."""
    src_layers = int(src_model.n_layers)
    dst_layers = int(target_layers)
    if dst_layers <= src_layers:
        raise ValueError(f"target_layers ({dst_layers}) must be greater than source n_layers ({src_layers}).")
    if init_mode not in ("copy_tail", "fresh"):
        raise ValueError(f"Unsupported init_mode={init_mode!r}; expected 'copy_tail' or 'fresh'.")

    cfg = {k: v for k, v in dict(src_model.config).items() if k != "model_class"}
    cfg["n_layers"] = dst_layers
    dst_model = GalconGen8Transformer(**cfg)

    src_sd = src_model.state_dict()
    dst_sd = dst_model.state_dict()
    heads = int(src_model.n_heads)

    with torch.no_grad():
        # Copy every exact-shape parameter/buffer (encoders, layers[0:L_src], final_norm, all heads)
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)

        # Expand per-layer pairwise edge bias parameters along the layer axis
        if bool(src_model.per_layer_pair_bias):
            for p_key in ("pair_mlp.2.weight", "pair_mlp.2.bias"):
                s_t = src_sd[p_key]
                d_t = dst_sd[p_key]
                d_t[: src_layers * heads].copy_(s_t)
                for li in range(src_layers, dst_layers):
                    s_li = _source_layer_index(li, src_layers, dst_layers)
                    d_t[li * heads : (li + 1) * heads].copy_(s_t[s_li * heads : (s_li + 1) * heads])

            for c_key in ("w_cls_to_ent", "w_ent_to_cls"):
                s_t = src_sd[c_key]
                d_t = dst_sd[c_key]
                d_t[:src_layers].copy_(s_t)
                for li in range(src_layers, dst_layers):
                    s_li = _source_layer_index(li, src_layers, dst_layers)
                    d_t[li].copy_(s_t[s_li])

        dst_model.load_state_dict(dst_sd)

        # Initialize appended Pre-Norm residual blocks with zeroed residual projections
        for li in range(src_layers, dst_layers):
            blk = dst_model.layers[li]
            if init_mode == "copy_tail":
                s_li = _source_layer_index(li, src_layers, dst_layers)
                src_blk = src_model.layers[s_li]
                blk.norm1.load_state_dict(src_blk.norm1.state_dict())
                blk.qkv.load_state_dict(src_blk.qkv.state_dict())
                blk.norm2.load_state_dict(src_blk.norm2.state_dict())
                blk.ffn.w_gate_up.load_state_dict(src_blk.ffn.w_gate_up.state_dict())

            blk.out_proj.weight.zero_()
            if blk.out_proj.bias is not None:
                blk.out_proj.bias.zero_()
            blk.ffn.w_down.weight.zero_()
            if blk.ffn.w_down.bias is not None:
                blk.ffn.w_down.bias.zero_()

    return dst_model


def verify_depth_expansion_parity(
    src_model: GalconGen8Transformer,
    dst_model: GalconGen8Transformer,
    *,
    batch_size: int = 4,
    n_entities: int = 34,
    seed: int = 0,
    atol: float = 1e-6,
) -> Dict[str, float]:
    """Assert exact encoding and value parity between ``src_model`` and ``dst_model``."""
    src_was_train = src_model.training
    dst_was_train = dst_model.training
    src_model.eval()
    dst_model.eval()
    try:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        B, T = int(batch_size), int(n_entities)
        tok8 = torch.randn((B, T, GEN8_TOKEN_DIM), generator=gen)
        pair_feat = torch.randn((B, T, T, int(src_model.pair_dim)), generator=gen)
        glob8 = torch.randn((B, GEN8_GLOB_DIM), generator=gen)
        tok_mask = torch.ones((B, T), dtype=torch.bool)
        tok_mask[:, -3:] = False

        with torch.no_grad():
            s_cls, s_ent = src_model.encode(tok8, pair_feat, glob8, tok_mask)
            d_cls, d_ent = dst_model.encode(tok8, pair_feat, glob8, tok_mask)
            s_wdl = src_model.decode_wdl_logits(s_cls, s_ent, tok_mask)
            d_wdl = dst_model.decode_wdl_logits(d_cls, d_ent, tok_mask)
            s_val = src_model.decode_value_only(s_cls, s_ent, tok_mask)
            d_val = dst_model.decode_value_only(d_cls, d_ent, tok_mask)

            p_cnt = min(26, T)
            p_mask = tok_mask[:, :p_cnt]
            step_sum = torch.zeros((B, 4))
            s_step = src_model.make_step_cls(s_cls, 0, step_sum)
            d_step = dst_model.make_step_cls(d_cls, 0, step_sum)
            s_gate, s_tgt = src_model.decode_gate_and_target(s_step, s_ent, p_mask, p_mask, 0)
            d_gate, d_tgt = dst_model.decode_gate_and_target(d_step, d_ent, p_mask, p_mask, 0)

        diffs = {
            "h_cls": float((s_cls - d_cls).abs().max().item()),
            "h_ent": float((s_ent - d_ent).abs().max().item()),
            "val_wdl": float((s_wdl - d_wdl).abs().max().item()),
            "val": float((s_val - d_val).abs().max().item()),
            "gate": float((s_gate - d_gate).abs().max().item()),
            "tgt": float((s_tgt - d_tgt).abs().max().item()),
        }
        max_diff = max(diffs.values())
        diffs["max"] = max_diff
        if max_diff > float(atol):
            raise AssertionError(f"Depth expansion parity failed: max_abs_diff={max_diff:.3e} > atol={atol:.3e} ({diffs})")
        return diffs
    finally:
        src_model.train(src_was_train)
        dst_model.train(dst_was_train)


def expand_gen8_checkpoint(
    in_ckpt: str | Path,
    out_ckpt: str | Path,
    target_layers: int,
    *,
    init_mode: str = "copy_tail",
    reset_games: bool = False,
    include_aux: Optional[bool] = None,
    fp16: bool = False,
    verify: bool = True,
) -> Tuple[Path, Dict[str, float]]:
    """Expand a Gen 8 checkpoint to ``target_layers`` and write it to ``out_ckpt``."""
    in_p = Path(in_ckpt)
    src_main, src_open, swap_t, src_meta = load_gen8_full_bundle(in_p, device="cpu")
    raw_blob = torch.load(str(in_p), map_location="cpu", weights_only=False)
    src_has_aux = any(k.startswith("aux_own_head.") for k in raw_blob.get("model_state_dict", {}).keys())
    save_aux = src_has_aux if include_aux is None else bool(include_aux)

    dst_main = expand_gen8_depth(src_main, target_layers=int(target_layers), init_mode=init_mode)
    diffs: Dict[str, float] = {}
    if verify:
        diffs = verify_depth_expansion_parity(src_main, dst_main)

    dst_open = None
    if src_open is not None:
        dst_open = expand_gen8_depth(src_open, target_layers=int(target_layers), init_mode=init_mode)
        if verify:
            verify_depth_expansion_parity(src_open, dst_open)

    meta = dict(src_meta or {})
    meta["warm_start_from"] = in_p.name
    meta["warm_start_src_layers"] = int(src_main.n_layers)
    meta["warm_start_dst_layers"] = int(dst_main.n_layers)
    meta["warm_start_init_mode"] = str(init_mode)
    meta["warm_start_source_games"] = int(src_meta.get("total_games", 0))
    if reset_games:
        meta["total_games"] = 0
        meta["iter"] = 0

    out_p = save_gen8_checkpoint(
        out_ckpt,
        dst_main,
        opening_model=dst_open,
        opening_swap_t=float(swap_t),
        meta=meta,
        fp16=bool(fp16),
        include_aux=bool(save_aux),
    )
    return out_p, diffs


def main() -> int:
    parser = argparse.ArgumentParser(description="Function-preserving depth expansion for Gen 8 checkpoints.")
    parser.add_argument("--in-ckpt", required=True, help="Source Gen 8 checkpoint path.")
    parser.add_argument("--out", required=True, help="Output expanded checkpoint path.")
    parser.add_argument("--target-layers", type=int, required=True, help="Target transformer layer count (> source).")
    parser.add_argument(
        "--init-mode",
        choices=("copy_tail", "fresh"),
        default="copy_tail",
        help="Input-side initialization for appended residual blocks (output projections are always zeroed).",
    )
    parser.add_argument(
        "--reset-games",
        action="store_true",
        help="Reset total_games and iter metadata to 0 while recording warm_start_source_games.",
    )
    parser.add_argument("--include-aux", action="store_true", help="Force saving aux heads even if absent in source.")
    parser.add_argument("--fp16", action="store_true", help="Save weights in fp16.")
    parser.add_argument("--no-verify", action="store_true", help="Skip Step-0 parity verification.")
    args = parser.parse_args()

    out_p, diffs = expand_gen8_checkpoint(
        args.in_ckpt,
        args.out,
        args.target_layers,
        init_mode=args.init_mode,
        reset_games=bool(args.reset_games),
        include_aux=True if args.include_aux else None,
        fp16=bool(args.fp16),
        verify=not bool(args.no_verify),
    )
    n_params = sum(p.numel() for p in load_gen8_full_bundle(out_p, device="cpu")[0].parameters())
    print(
        f"[expand] {Path(args.in_ckpt).name} -> {out_p} (target_layers={args.target_layers}, "
        f"params={n_params:,}, max_parity_diff={diffs.get('max', -1.0):.3e})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
