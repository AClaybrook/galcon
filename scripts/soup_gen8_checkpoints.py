#!/usr/bin/env python3
"""Uniform or weighted Model Soup / SWA averaging for Gen 8 / Gen 8.6 checkpoints.

Averages weights of compatible Gen 8 checkpoints (identical architecture config)
into a single zero-overhead inference checkpoint, following the Model Soup / SWA
approach for variance reduction once training enters its late plateau phase.

Examples:
    python3 scripts/soup_gen8_checkpoints.py \
        --checkpoints ckpt_a.pt ckpt_b.pt ckpt_c.pt \
        --out checkpoints/galcon_gen8_soup.pt

    python3 scripts/soup_gen8_checkpoints.py \
        --glob "outputs/snaps/gen8_snap_*.pt" --last-k 5 \
        --out checkpoints/galcon_gen8_soup.pt
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from galcon.gen8_model import (
    GalconGen8Agent,
    GalconGen8Transformer,
    load_gen8_full_bundle,
    save_gen8_checkpoint,
)


def _average_models(
    models: Sequence[GalconGen8Transformer],
    weights: Sequence[float],
) -> GalconGen8Transformer:
    if len(models) < 2:
        raise ValueError(f"Need at least 2 models to soup, got {len(models)}.")
    if len(models) != len(weights):
        raise ValueError(f"Model count ({len(models)}) != weights count ({len(weights)}).")
    if any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
        raise ValueError(f"Weights must be non-negative with positive sum, got {list(weights)}.")

    w_sum = float(sum(weights))
    norm_w = [float(w) / w_sum for w in weights]

    base_cfg = dict(models[0].config)
    for idx, m in enumerate(models[1:], start=1):
        if dict(m.config) != base_cfg:
            raise ValueError(
                f"Config mismatch at checkpoint #{idx}: {dict(m.config)} != {base_cfg}"
            )

    base_sd = models[0].state_dict()
    other_sds = [m.state_dict() for m in models[1:]]
    merged_sd: Dict[str, torch.Tensor] = {}

    for k, t0 in base_sd.items():
        if t0.is_floating_point():
            acc = t0.detach().to(dtype=torch.float64) * norm_w[0]
            for sd, w in zip(other_sds, norm_w[1:]):
                if k not in sd or sd[k].shape != t0.shape:
                    raise ValueError(f"Tensor key/shape mismatch for {k!r}.")
                acc.add_(sd[k].detach().to(dtype=torch.float64), alpha=w)
            merged_sd[k] = acc.to(dtype=t0.dtype)
        else:
            merged_sd[k] = t0.detach().clone()

    out_model = GalconGen8Transformer(**{
        k: v for k, v in base_cfg.items() if k != "model_class"
    })
    out_model.load_state_dict(merged_sd, strict=True)
    out_model.eval()
    return out_model


def soup_gen8_checkpoints(
    checkpoint_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    weights: Optional[Sequence[float]] = None,
    fp16: bool = False,
    verify: bool = True,
) -> Path:
    paths = [Path(p) for p in checkpoint_paths]
    if len(paths) < 2:
        raise ValueError(f"Need at least 2 checkpoints to soup, got {len(paths)}.")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")

    w_list = [1.0] * len(paths) if weights is None else [float(x) for x in weights]
    w_sum = sum(w_list)
    norm_w = [x / w_sum for x in w_list]

    main_models: List[GalconGen8Transformer] = []
    open_models: List[Optional[GalconGen8Transformer]] = []
    swap_ts: List[float] = []
    metas: List[Dict] = []

    for p in paths:
        main_m, open_m, swap_t, meta_p = load_gen8_full_bundle(p, device="cpu")
        main_models.append(main_m)
        open_models.append(open_m)
        swap_ts.append(float(swap_t))
        metas.append(dict(meta_p or {}))

    soup_main = _average_models(main_models, norm_w)

    soup_open: Optional[GalconGen8Transformer] = None
    if all(m is not None for m in open_models):
        soup_open = _average_models([m for m in open_models if m is not None], norm_w)
    elif any(m is not None for m in open_models):
        print(
            "[soup] WARNING: only some checkpoints have an opening_model; omitting opening_model from soup.",
            flush=True,
        )

    saved = save_gen8_checkpoint(
        out_path,
        soup_main,
        opening_model=soup_open,
        opening_swap_t=swap_ts[0],
        meta={
            "stage": "gen8_soup",
            # Training progress of the newest source, so total_games-based reporting keeps working.
            "total_games": max(int(m.get("total_games", 0)) for m in metas),
            "iter": max(int(m.get("iter", 0)) for m in metas),
            "soup_sources": [p.name for p in paths],
            "soup_source_games": [int(m.get("total_games", 0)) for m in metas],
            "soup_weights": [round(w, 6) for w in norm_w],
        },
        fp16=fp16,
    )

    if verify:
        agent = GalconGen8Agent(saved, device="cpu")
        if dict(agent.main_model.config) != dict(soup_main.config):
            raise RuntimeError("Saved soup checkpoint config verification failed.")

    return saved


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Model Soup / SWA weight averaging for Gen 8 / Gen 8.6 checkpoints.")
    ap.add_argument("--checkpoints", nargs="*", default=[], help="Explicit checkpoint paths to average.")
    ap.add_argument("--glob", dest="glob_pattern", default="", help="Glob pattern of checkpoints (sorted lexicographically).")
    ap.add_argument("--last-k", type=int, default=0, help="If >0 with --glob, take only the last K matching checkpoints.")
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="Optional non-negative weights (auto-normalized).")
    ap.add_argument("--out", required=True, help="Output checkpoint path.")
    ap.add_argument("--fp16", action="store_true", help="Save averaged weights in fp16.")
    ap.add_argument("--no-verify", action="store_true", help="Skip reload verification.")
    args = ap.parse_args(argv)

    paths: List[str] = list(args.checkpoints)
    if args.glob_pattern:
        matched = sorted(glob.glob(args.glob_pattern))
        if args.last_k > 0:
            matched = matched[-args.last_k :]
        paths.extend(matched)

    if len(paths) < 2:
        ap.error(f"Need at least 2 checkpoints (got {len(paths)}). Pass --checkpoints or --glob.")

    saved = soup_gen8_checkpoints(
        paths,
        args.out,
        weights=args.weights,
        fp16=bool(args.fp16),
        verify=not bool(args.no_verify),
    )
    print(f"Saved Gen 8 soup ({len(paths)} checkpoints) -> {saved}")
    for p in paths:
        print(f"  + {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
