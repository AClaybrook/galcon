#!/usr/bin/env python3
"""Train Gen 8 / Hydra via Beam-Search Soft-ExIt Distillation on AMD DirectML (or CUDA/CPU).

Loads sharded ``.npz`` trajectory buffers produced by ``scripts/collect_beam_exit.py``,
fine-tunes ``GalconGen8Transformer`` with:
  - Weighted multi-step AR policy NLL (higher weight on beam-search override ticks)
  - Bellman-blended WDL + MSE value loss (exact game outcome + backed-up 4-ply beam value)
  - KataGo multi-horizon foresight & margin auxiliary losses
  - L2-SP anchor regularization toward the frozen parent checkpoint (prevents drift/deadlocks)
  - Optional gentle GPU duty-cycle pacing (``--gpu-duty 0.50``) to keep local GPUs cool & safe

Saves per-epoch checkpoints plus uniform weight-space soups (``soup_123.pt``, ``soup_0123.pt``)
and logs live held-out policy/value health on ``checkpoints/gen8_val_probe_tape.npz``.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from galcon.gen8_model import (
    GalconGen8Transformer,
    augment_gen8_batch,
    compute_dynamic_legal_targets,
    compute_gen8_sel_extra_batch,
    load_gen8_full_bundle,
    save_gen8_checkpoint,
)
from galcon.gen8_train import _bce_with_logits_none, _make_ar_step_summary, _v_to_soft_wdl
from galcon.gen8_watchdog import evaluate_gen8_policy_and_value_health


def _dml_logsigmoid(x: torch.Tensor) -> torch.Tensor:
    # Exact log(sigmoid(x)) = -softplus(-x) using DirectML-native ops (no CPU fallback).
    neg_x = -x
    return -(F.relu(neg_x) + torch.log1p(torch.exp(-neg_x.abs())))


def _dml_binary_kl(ref_logit: torch.Tensor, stu_logit: torch.Tensor) -> torch.Tensor:
    """Exact KL(sigmoid(ref) || sigmoid(stu)) using DirectML-native ops."""
    p_ref = torch.sigmoid(ref_logit).clamp(1e-6, 1.0 - 1e-6)
    h_ref = -(p_ref * torch.log(p_ref) + (1.0 - p_ref) * torch.log(1.0 - p_ref))
    ce = -(p_ref * _dml_logsigmoid(stu_logit) + (1.0 - p_ref) * _dml_logsigmoid(-stu_logit))
    return (ce - h_ref).clamp_min(0.0)


def _dml_cat_kl(ref_logits: torch.Tensor, stu_logits: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact KL(softmax(ref) || softmax(stu)) over masked legal actions."""
    lp_ref = F.log_softmax(ref_logits, dim=-1)
    lp_stu = F.log_softmax(stu_logits, dim=-1)
    p_ref = lp_ref.exp()
    if mask is not None:
        p_ref = torch.where(mask, p_ref, torch.zeros_like(p_ref))
    return (p_ref * (lp_ref - lp_stu).clamp(-40.0, 40.0)).sum(dim=-1).clamp_min(0.0)


def _decode_k0_step(
    model: GalconGen8Transformer,
    h_cls: torch.Tensor,
    h_ent: torch.Tensor,
    bt: Dict[str, torch.Tensor],
    max_p: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode k=0 step_cls, gate logit, and target logits cleanly."""
    B, T = bt["tok_mask"].shape
    dev = h_cls.device
    rem_ships = bt["raw_ships"]
    used_tgt = torch.zeros((B, max_p), dtype=torch.bool, device=dev)
    used_fleet = torch.zeros((B, T), dtype=torch.bool, device=dev)
    committed = torch.zeros((B, max_p), dtype=torch.float32, device=dev)
    my_own = bt["raw_p_own_sign"] > 0.5
    init_my_ships = (rem_ships[:, :max_p] * my_own.float()).sum(dim=-1).clamp_min(1.0)
    open_smooth = torch.exp(-bt["glob"][:, 0] * 6.0)
    eff_lt = compute_dynamic_legal_targets(
        bt["planet_mask"], bt["sel_mask"], rem_ships, used_tgt, used_fleet, bt["ftgt"], max_p
    )
    step_sum = _make_ar_step_summary(
        rem_ships, bt["raw_p_own_sign"], init_my_ships, committed, eff_lt, open_smooth, max_p
    )
    h_cls0 = model.make_step_cls(h_cls, 0, step_sum)
    g0, t0 = model.decode_gate_and_target(
        h_cls0, h_ent, bt["planet_mask"], eff_lt, 0, committed_to_tgt=committed, used_tgt=used_tgt
    )
    return g0.float(), t0.float(), eff_lt, h_cls0, used_fleet, committed, rem_ships


def _resolve_device(dev_str: str) -> Tuple[torch.device, bool]:
    s = str(dev_str).lower().strip()
    if s == "dml":
        import torch_directml

        if torch_directml.device_count() <= 0:
            raise RuntimeError("Requested --device dml, but no DirectML GPU found.")
        return torch_directml.device(), True
    if s == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda"), False
        try:
            import torch_directml

            if torch_directml.device_count() > 0:
                return torch_directml.device(), True
        except Exception:
            pass
        return torch.device("cpu"), False
    return torch.device(s), False


def _load_shard(path: Path) -> Dict[str, np.ndarray]:
    with np.load(str(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _slice_shard_minibatch(
    sh: Dict[str, np.ndarray],
    idx: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Slice a shard minibatch, trim trailing padded fleets, run fast CPU C++ augment, then transfer to GPU."""
    max_p = int(sh["max_p"])
    tm_np = sh["tok_mask"][idx]
    if tm_np.shape[1] > max_p:
        nz = np.flatnonzero(tm_np[:, max_p:].any(axis=0))
        t_lim = max_p + (int(nz[-1]) + 1 if nz.size > 0 else 0)
    else:
        t_lim = max_p

    # Prepare CPU tensors first so augment_gen8_batch runs our 4.3x faster C++ kernel!
    tok_c = torch.from_numpy(sh["tok"][idx, :t_lim].astype(np.float32, copy=False))
    coords_c = torch.from_numpy(sh["coords"][idx, :t_lim].astype(np.float32, copy=False))
    ftgt_c = torch.from_numpy(sh["ftgt"][idx, :t_lim].astype(np.int64, copy=False))
    glob_c = torch.from_numpy(sh["glob"][idx].astype(np.float32, copy=False))
    tmask_c = torch.from_numpy(tm_np[:, :t_lim].astype(np.bool_, copy=False))
    pmask_c = torch.from_numpy(sh["planet_mask"][idx].astype(np.bool_, copy=False))
    rsh_c = torch.from_numpy(sh["raw_ships"][idx, :t_lim].astype(np.float32, copy=False))
    rx_c = torch.from_numpy(sh["raw_x"][idx, :t_lim].astype(np.float32, copy=False))
    ry_c = torch.from_numpy(sh["raw_y"][idx, :t_lim].astype(np.float32, copy=False))
    prad_c = torch.from_numpy(sh["raw_p_rad"][idx].astype(np.float32, copy=False))
    psh_c = torch.from_numpy(sh["raw_p_ships"][idx].astype(np.float32, copy=False))
    pown_c = torch.from_numpy(sh["raw_p_own_sign"][idx].astype(np.float32, copy=False))
    md_c = torch.from_numpy(sh["map_diag"][idx].astype(np.float32, copy=False))
    fs_c = torch.from_numpy(sh["fleet_speed"][idx].astype(np.float32, copy=False))

    with torch.no_grad():
        tok8_c, glob8_c, pair_c = augment_gen8_batch(
            tok_c, coords_c, ftgt_c, glob_c, tmask_c, pmask_c,
            rsh_c, rx_c, ry_c, prad_c, psh_c, pown_c, md_c, fs_c,
        )

    bt = {
        "tok": tok_c.to(device),
        "coords": coords_c.to(device),
        "ftgt": ftgt_c.to(device),
        "glob": glob_c.to(device),
        "tok_mask": tmask_c.to(device),
        "planet_mask": pmask_c.to(device),
        "sel_mask": torch.from_numpy(sh["sel_mask"][idx, :t_lim].astype(np.bool_, copy=False)).to(device),
        "raw_ships": rsh_c.to(device),
        "raw_x": rx_c.to(device),
        "raw_y": ry_c.to(device),
        "raw_p_rad": prad_c.to(device),
        "raw_p_ships": psh_c.to(device),
        "raw_p_own_sign": pown_c.to(device),
        "map_diag": md_c.to(device),
        "fleet_speed": fs_c.to(device),
        "k_tgt": torch.from_numpy(sh["k_tgt"][idx].astype(np.int64, copy=False)).to(device),
        "k_pct": torch.from_numpy(sh["k_pct"][idx].astype(np.int64, copy=False)).to(device),
        "k_prim": torch.from_numpy(sh["k_prim"][idx].astype(np.int64, copy=False)).to(device),
        "k_sel": torch.from_numpy(sh["k_sel"][idx, :, :t_lim].astype(np.bool_, copy=False)).to(device),
        "has_policy": torch.from_numpy(sh["has_policy"][idx].astype(np.bool_, copy=False)).to(device),
        "exit_weight": torch.from_numpy(sh["exit_weight"][idx].astype(np.float32, copy=False)).to(device),
        "has_exit_val": torch.from_numpy(sh["has_exit_val"][idx].astype(np.bool_, copy=False)).to(device),
        "exit_val": torch.from_numpy(sh["exit_val"][idx].astype(np.float32, copy=False)).to(device),
        "ret": torch.from_numpy(sh["ret"][idx].astype(np.float32, copy=False)).to(device),
        "wdl": torch.from_numpy(sh["wdl"][idx].astype(np.int64, copy=False)).to(device),
        "has_wdl": torch.from_numpy(sh["has_wdl"][idx].astype(np.bool_, copy=False)).to(device),
        "aux_own": torch.from_numpy(sh["aux_own"][idx].astype(np.int64, copy=False)).to(device),
        "aux_prod": torch.from_numpy(sh["aux_prod"][idx].astype(np.float32, copy=False)).to(device),
        "aux_valid": torch.from_numpy(sh["aux_valid"][idx].astype(np.bool_, copy=False)).to(device),
        "aux_margin": torch.from_numpy(sh["aux_margin"][idx].astype(np.float32, copy=False)).to(device),
        "aux_margin_valid": torch.from_numpy(sh["aux_margin_valid"][idx].astype(np.bool_, copy=False)).to(device),
    }
    return bt, tok8_c.to(device), glob8_c.to(device), pair_c.to(device), max_p


def _eval_probe(model: GalconGen8Transformer, tape: Optional[Dict[str, np.ndarray]]) -> str:
    if tape is None:
        return "probe=n/a"
    cpu_copy = GalconGen8Transformer(**{k: v for k, v in model.config.items() if k != "model_class"})
    cpu_copy.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    cpu_copy.eval()
    h = evaluate_gen8_policy_and_value_health(cpu_copy, tape, device="cpu")
    return (
        f"vsign={100*h['val_sign_acc']:.1f}% vmse={h['val_mse']:.3f} vbias={h['val_bias']:+.3f} "
        f"hold_o/m={100*h['p_hold_open']:.0f}/{100*h['p_hold_mid']:.0f}% "
        f"ent_g/t={h['ent_gate_mid']:.2f}/{h['ent_tgt_mid']:.2f} rdr_f={100*h['sec_fleet_fire_mid']:.1f}%"
    )


def _save_soup(out_path: Path, model_cfg: Dict[str, Any], state_dicts: List[Dict[str, torch.Tensor]], meta: Dict[str, Any]) -> None:
    avg_sd: Dict[str, torch.Tensor] = {}
    n = float(len(state_dicts))
    for k in state_dicts[0]:
        if state_dicts[0][k].is_floating_point():
            acc = sum(sd[k].float() for sd in state_dicts) / n
            avg_sd[k] = acc.to(state_dicts[0][k].dtype)
        else:
            avg_sd[k] = state_dicts[-1][k].clone()
    m = GalconGen8Transformer(**{k: v for k, v in model_cfg.items() if k != "model_class"})
    m.load_state_dict(avg_sd)
    save_gen8_checkpoint(out_path, m, meta=meta, include_aux=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=str(REPO_ROOT / "checkpoints" / "galcon_gen8_pure.pt"))
    ap.add_argument("--shards-dir", nargs="+", required=True, help="One or more directories containing shard_*.npz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="dml", choices=("dml", "cuda", "cpu", "auto"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=160)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--lr-end", type=float, default=4.0e-6)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--anchor-l2", type=float, default=0.25, help="Decoupled L2-SP pull toward frozen parent (AdamW-style)")
    ap.add_argument("--kl-coef", type=float, default=1.0, help="Frozen-parent full-head KL(parent||student) anchor weight")
    ap.add_argument("--val-kl-coef", type=float, default=0.15, help="Frozen-parent WDL value KL anchor (prevents forgetting rare off-policy positions)")
    ap.add_argument("--ovr-nll-coef", type=float, default=1.0, help="Surgical k=0 beam-override NLL weight")
    ap.add_argument("--trunk-tether", type=float, default=0.10, help="Gentle latent MSE tether keeping k>=1 heads aligned")
    ap.add_argument("--value-head-only", action="store_true", help="Freeze trunk & all policy heads; train ONLY the 124k-param val_* head (0.0 policy drift)")
    ap.add_argument("--exit-val-blend", type=float, default=0.45)
    ap.add_argument("--max-shards-per-dir", type=int, default=0, help="Optional cap on shards loaded from each --shards-dir (0 = all)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional max steps per epoch (0 = full epoch)")
    ap.add_argument("--gpu-duty", type=float, default=0.50, help="Target GPU duty cycle (0.50 = 50% active, 50% cool sleep)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    dev, is_dml = _resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: List[Path] = []
    for sd in args.shards_dir:
        found = sorted(Path(sd).glob("shard_*.npz"))
        if int(args.max_shards_per_dir) > 0:
            found = found[: int(args.max_shards_per_dir)]
        shard_paths.extend(found)
    if not shard_paths:
        raise SystemExit(f"No shard_*.npz found in {args.shards_dir}")

    print(f"=== Beam-ExIt Training | device={dev} (dml={is_dml}) | gpu_duty={args.gpu_duty:.2f} ===", flush=True)
    print(f"Parent: {args.checkpoint} | shards={len(shard_paths)} | out={out_dir}", flush=True)

    # Load validation probe tape if available
    tape_path = REPO_ROOT / "checkpoints" / "gen8_val_probe_tape.npz"
    tape = None
    if tape_path.is_file():
        with np.load(str(tape_path), allow_pickle=False) as z:
            tape = {k: z[k] for k in z.files}

    model, _, _, parent_meta = load_gen8_full_bundle(args.checkpoint, device=dev)
    parent_cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"Baseline probe | {_eval_probe(model, tape)}", flush=True)

    # Frozen parent model on device for exact full-head KL(parent || student) preservation
    parent_model = GalconGen8Transformer(**{k: v for k, v in model.config.items() if k != "model_class"})
    parent_model.load_state_dict(parent_cpu_sd)
    parent_model.to(dev)
    parent_model.eval()
    for p in parent_model.parameters():
        p.requires_grad_(False)

    # Freeze parent parameter copies on device for L2-SP anchor regularization
    if args.value_head_only:
        n_train = 0
        for name, p in model.named_parameters():
            is_val = name.startswith("val_")
            p.requires_grad_(is_val)
            if is_val:
                n_train += p.numel()
        print(f"Value-head-only mode: frozen trunk & policy, training {n_train:,} val_* params (0.0 policy drift)", flush=True)

    anchor_params: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    if args.anchor_l2 > 0.0:
        for p in model.parameters():
            if p.requires_grad:
                anchor_params.append((p, p.detach().clone()))

    # CRITICAL for DirectML: build DMLAdamW AFTER model.to(dev)!
    train_params = [p for p in model.parameters() if p.requires_grad]
    if is_dml:
        from galcon.train import DMLAdamW

        opt: torch.optim.Optimizer = DMLAdamW(train_params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=args.weight_decay)

    # Estimate total steps across all shards for cosine schedule
    total_rows = 0
    for sp in shard_paths:
        with np.load(str(sp), allow_pickle=False) as z:
            total_rows += int(z["ret"].shape[0])
    est_steps_per_ep = max(1, total_rows // args.batch_size)
    total_steps = max(1, est_steps_per_ep * args.epochs)
    print(f"Dataset: {total_rows:,} positions (~{est_steps_per_ep:,} steps/ep, {total_steps:,} total steps)", flush=True)

    duty = max(0.15, min(1.0, float(args.gpu_duty)))
    sleep_ratio = (1.0 / duty - 1.0) if duty < 0.99 else 0.0

    global_step = 0
    ep_sds: List[Dict[str, torch.Tensor]] = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        t_ep0 = time.time()
        model.train()
        sh_order = list(shard_paths)
        rng.shuffle(sh_order)

        ep_pol = ep_kl = ep_vmse = ep_vwdl = ep_aux = 0.0
        ep_steps = 0
        nonfinite = 0
        stop_ep = False

        for sh_i, sp in enumerate(sh_order, 1):
            if stop_ep:
                break
            sh = _load_shard(sp)
            N = int(sh["ret"].shape[0])
            if N < 4:
                continue
            lengths = sh["tok_mask"].sum(axis=1).astype(np.int32)
            order = np.argsort(lengths, kind="mergesort")
            chunk = max(args.batch_size * 4, 256)
            batches: List[np.ndarray] = []
            for s0 in range(0, N, chunk):
                blk = order[s0 : s0 + chunk].copy()
                np.random.shuffle(blk)
                for b0 in range(0, len(blk), args.batch_size):
                    mb_i = blk[b0 : b0 + args.batch_size]
                    if len(mb_i) >= 4:
                        batches.append(mb_i)
            rng.shuffle(batches)

            for mb_i in batches:
                t_st0 = time.perf_counter()
                # Cosine LR decay
                frac = min(1.0, float(global_step) / float(max(1, total_steps - 1)))
                lr_now = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                bt, tok8, glob8, pair, max_p = _slice_shard_minibatch(sh, mb_i, dev)
                opt.zero_grad(set_to_none=True)

                zero = torch.zeros((), dtype=torch.float32, device=dev)
                if args.value_head_only:
                    with torch.no_grad():
                        h_cls, h_ent = model.encode(tok8, pair, glob8, bt["tok_mask"])
                        wdl_ref = parent_model.decode_wdl_logits(h_cls, h_ent, bt["tok_mask"]).float()
                    wdl_logits = model.decode_wdl_logits(h_cls, h_ent, bt["tok_mask"]).float()
                    pol_loss = kl_loss = tether_loss = aux_loss = zero
                    logit_reg = F.relu(wdl_logits.abs() - 12.0).pow(2).mean()
                    wdl_p = F.softmax(wdl_logits, dim=-1)
                    v_pred = (wdl_p[:, 2] - wdl_p[:, 0]).clamp(-1.0, 1.0)
                    has_ev = bt["has_exit_val"]
                    bw = float(args.exit_val_blend)
                    if bool(bt["has_wdl"].any()):
                        hm = bt["has_wdl"]
                        ret_tgt = torch.where(has_ev[hm], (1.0 - bw) * bt["ret"][hm] + bw * bt["exit_val"][hm], bt["ret"][hm]).clamp(-1.0, 1.0)
                        val_mse = F.mse_loss(v_pred[hm], ret_tgt)
                        wdl_i = bt["wdl"][hm].clamp(0, 2).unsqueeze(1)
                        z_oh = (wdl_i == torch.arange(3, device=dev, dtype=wdl_i.dtype).unsqueeze(0)).float()
                        ev_soft = _v_to_soft_wdl(bt["exit_val"][hm])
                        w_tgt = torch.where(has_ev[hm].unsqueeze(1), (1.0 - bw) * z_oh + bw * ev_soft, z_oh)
                        val_wdl = -(w_tgt * F.log_softmax(wdl_logits[hm], dim=-1)).sum(dim=-1).mean()
                    else:
                        val_mse = zero
                        val_wdl = zero
                    val_kl = float(args.val_kl_coef) * _dml_cat_kl(wdl_ref, wdl_logits).mean() if float(args.val_kl_coef) > 0.0 else zero
                    loss = 0.60 * val_mse + 0.50 * val_wdl + val_kl + 1.0e-4 * logit_reg
                else:
                    h_cls, h_ent = model.encode(tok8, pair, glob8, bt["tok_mask"])
                    wdl_logits = model.decode_wdl_logits(h_cls, h_ent, bt["tok_mask"]).float()
                    aux_own_l, aux_prod_p, aux_margin_p = model.decode_aux(h_cls, h_ent, max_p, detach_trunk=False)
                    g0_stu, t0_stu, lt0, h_cls0_stu, used_fl0, comm0, rem0 = _decode_k0_step(model, h_cls, h_ent, bt, max_p)

                    with torch.no_grad():
                        hp_cls, hp_ent = parent_model.encode(tok8, pair, glob8, bt["tok_mask"])
                        g0_ref, t0_ref, _, h_cls0_ref, _, _, _ = _decode_k0_step(parent_model, hp_cls, hp_ent, bt, max_p)
                        wdl_ref = parent_model.decode_wdl_logits(hp_cls, hp_ent, bt["tok_mask"]).float()

                    B_now = int(h_cls.shape[0])
                    ar_b = torch.arange(B_now, device=dev)
                    hp = bt["has_policy"]
                    has_kl = lt0.any(dim=-1)
                    has_g0 = has_kl & hp
                    is_ovr = bt["exit_weight"] > 1.5
                    ovr_g0 = has_g0 & is_ovr

                    # 1. Surgical k=0 Beam-ExIt Override NLL (ONLY on ticks where 4-ply beam beat Hydra v1!)
                    # Zero corrupted _choose_primary / orders_to_gen8_suborders hard NLL on sub-heads!
                    pol_loss = zero
                    if float(args.ovr_nll_coef) > 0.0 and bool(ovr_g0.any()):
                        tgt_k0 = bt["k_tgt"][:, 0]
                        tgt_cl = tgt_k0.clamp(0, max_p - 1)
                        acted_k0 = (tgt_k0 >= 0) & lt0[ar_b, tgt_cl]
                        nll_g0 = _bce_with_logits_none(g0_stu, acted_k0.float())
                        l_g0 = nll_g0[ovr_g0].mean()
                        ovr_act = ovr_g0 & acted_k0
                        if bool(ovr_act.any()):
                            lp_t0 = F.log_softmax(t0_stu[ovr_act], dim=-1)
                            ar_oa = torch.arange(int(ovr_act.sum().item()), device=dev)
                            l_t0 = -lp_t0[ar_oa, tgt_cl[ovr_act]].mean()
                        else:
                            l_t0 = zero
                        pol_loss = float(args.ovr_nll_coef) * (l_g0 + l_t0)

                    # 1b. Exact Full-Head Parent KL(parent || student) Preservation across ALL heads:
                    #     k=0 gate + k=0 target + prim + sec_p + sec_f (redirects!) + pct (send %!)
                    kl_loss = zero
                    if float(args.kl_coef) > 0.0 and bool(has_kl.any()):
                        w_kl = torch.where(ovr_g0, torch.full_like(bt["exit_weight"], 0.15), torch.ones_like(bt["exit_weight"]))
                        wk0 = w_kl[has_kl]
                        wk0_s = wk0.sum().clamp_min(1e-6)
                        kl_g0 = _dml_binary_kl(g0_ref, g0_stu)
                        kl_t0 = _dml_cat_kl(t0_ref, t0_stu, lt0)
                        kl_k0 = (kl_g0[has_kl] * wk0).sum() / wk0_s + (kl_t0[has_kl] * wk0).sum() / wk0_s

                        # Evaluate prim, sec_p, sec_f, pct on ALL valid board states (including diverse league opponent states!)
                        # This keeps every policy head cleanly anchored to Hydra v1 even on off-distribution board geometries!
                        a_pos = has_kl.nonzero(as_tuple=False).squeeze(-1)
                        tgt_ref_sel = t0_ref[a_pos].argmax(dim=-1)
                        ex_a, leg_a = compute_gen8_sel_extra_batch(
                            tgt_ref_sel,
                            rem0[a_pos],
                            bt["raw_ships"][a_pos],
                            bt["raw_x"][a_pos],
                            bt["raw_y"][a_pos],
                            bt["raw_p_rad"][a_pos],
                            bt["raw_p_ships"][a_pos],
                            bt["raw_p_own_sign"][a_pos],
                            bt["ftgt"][a_pos],
                            bt["sel_mask"][a_pos],
                            used_fl0[a_pos],
                            tok8[a_pos],
                            comm0[a_pos],
                            bt["map_diag"][a_pos],
                            bt["fleet_speed"][a_pos],
                            max_p,
                        )
                        valid_a = leg_a.any(dim=-1)
                        kl_sub = zero
                        if bool(valid_a.any()):
                            vp = a_pos[valid_a]
                            ts_v = tgt_ref_sel[valid_a]
                            ex_v = ex_a[valid_a]
                            lg_v = leg_a[valid_a]
                            row_v = torch.arange(int(vp.numel()), device=dev)
                            with torch.no_grad():
                                hp_own = parent_model.sel_own_proj(hp_ent[vp])
                                pr_ref, sc_ref = parent_model.decode_sources(
                                    h_cls0_ref[vp], hp_ent[vp], ts_v, ex_v, lg_v, max_p, h_own=hp_own
                                )
                                pr_ref, sc_ref = pr_ref.float(), sc_ref.float()
                                prim_sel = pr_ref.argmax(dim=-1)
                                pc_ref = parent_model.decode_pct(h_cls0_ref[vp], hp_ent[vp], ts_v, prim_sel, ex_v).float()

                            h_own_v = model.sel_own_proj(h_ent[vp])
                            pr_stu, sc_stu = model.decode_sources(
                                h_cls0_stu[vp], h_ent[vp], ts_v, ex_v, lg_v, max_p, h_own=h_own_v
                            )
                            pr_stu, sc_stu = pr_stu.float(), sc_stu.float()
                            pc_stu = model.decode_pct(h_cls0_stu[vp], h_ent[vp], ts_v, prim_sel, ex_v).float()

                            kl_prim = _dml_cat_kl(pr_ref, pr_stu, lg_v).mean()
                            kl_pct = _dml_cat_kl(pc_ref, pc_stu).mean()
                            sec_m = lg_v.clone()
                            sec_m[row_v, prim_sel] = False
                            kl_sec_all = _dml_binary_kl(sc_ref, sc_stu)
                            smp = sec_m[:, :max_p]
                            kl_sp = (kl_sec_all[:, :max_p] * smp.float()).sum() / smp.float().sum().clamp_min(1.0)
                            if sc_stu.shape[1] > max_p:
                                smf = sec_m[:, max_p:]
                                kl_sf = (kl_sec_all[:, max_p:] * smf.float()).sum() / smf.float().sum().clamp_min(1.0)
                            else:
                                kl_sf = zero
                            kl_sub = 0.80 * kl_prim + 0.80 * kl_pct + 1.00 * kl_sp + 1.50 * kl_sf

                        kl_loss = float(args.kl_coef) * (kl_k0 + kl_sub)

                    # Gentle latent trunk tether keeps k=1/k=2 multi-order heads seamlessly aligned with Hydra v1
                    tether_loss = zero
                    if float(args.trunk_tether) > 0.0:
                        tm_f = bt["tok_mask"].unsqueeze(-1).float()
                        ent_mse = ((h_ent.float() - hp_ent.float()).pow(2) * tm_f).sum() / (tm_f.sum() * h_ent.shape[-1]).clamp_min(1.0)
                        cls_mse = F.mse_loss(h_cls.float(), hp_cls.float())
                        tether_loss = float(args.trunk_tether) * (cls_mse + ent_mse)

                    logit_reg = (
                        (F.relu(g0_stu.abs() - 12.0).pow(2) * has_g0.float()).mean()
                        + F.relu(torch.where(lt0, t0_stu, torch.zeros_like(t0_stu)).abs() - 12.0).pow(2).mean()
                        + F.relu(wdl_logits.abs() - 12.0).pow(2).mean()
                    )

                    # 2. Unbiased Bellman-Blended Value Head Loss + Gentle Parent WDL KL Anchor
                    wdl_p = F.softmax(wdl_logits, dim=-1)
                    v_pred = (wdl_p[:, 2] - wdl_p[:, 0]).clamp(-1.0, 1.0)
                    has_ev = bt["has_exit_val"]
                    bw = float(args.exit_val_blend)
                    if bool(bt["has_wdl"].any()):
                        hm = bt["has_wdl"]
                        ret_tgt = torch.where(has_ev[hm], (1.0 - bw) * bt["ret"][hm] + bw * bt["exit_val"][hm], bt["ret"][hm]).clamp(-1.0, 1.0)
                        val_mse = F.mse_loss(v_pred[hm], ret_tgt)
                        wdl_i = bt["wdl"][hm].clamp(0, 2).unsqueeze(1)
                        z_oh = (wdl_i == torch.arange(3, device=dev, dtype=wdl_i.dtype).unsqueeze(0)).float()
                        ev_soft = _v_to_soft_wdl(bt["exit_val"][hm])
                        w_tgt = torch.where(has_ev[hm].unsqueeze(1), (1.0 - bw) * z_oh + bw * ev_soft, z_oh)
                        val_wdl = -(w_tgt * F.log_softmax(wdl_logits[hm], dim=-1)).sum(dim=-1).mean()
                    else:
                        val_mse = zero
                        val_wdl = zero
                    val_kl = float(args.val_kl_coef) * _dml_cat_kl(wdl_ref, wdl_logits).mean() if float(args.val_kl_coef) > 0.0 else zero

                    # 3. KataGo Aux Foresight Losses
                    aux_loss = zero
                    av = bt["aux_valid"]
                    if bool(av.any()):
                        own_t = bt["aux_own"]
                        own_valid = (own_t >= 0) & av.unsqueeze(1)
                        if bool(own_valid.any()):
                            aux_loss = aux_loss + 0.15 * F.cross_entropy(aux_own_l.float()[own_valid], own_t[own_valid])
                        aux_loss = aux_loss + 0.10 * F.mse_loss(torch.sigmoid(aux_prod_p.float())[av], bt["aux_prod"][av])
                    amv = bt["aux_margin_valid"]
                    if bool(amv.any()):
                        aux_loss = aux_loss + 0.15 * F.smooth_l1_loss(aux_margin_p.float()[amv], bt["aux_margin"][amv], beta=0.25)

                    loss = (
                        pol_loss
                        + kl_loss
                        + val_kl
                        + tether_loss
                        + 0.60 * val_mse
                        + 0.50 * val_wdl
                        + aux_loss
                        + 1.0e-4 * logit_reg
                    )

                if not bool(torch.isfinite(loss).item()):
                    nonfinite += 1
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step()

                # 4. Decoupled L2-SP anchor pull toward frozen parent (zero autograd overhead on DirectML)
                if anchor_params:
                    pull = lr_now * float(args.anchor_l2)
                    with torch.no_grad():
                        for p, p0 in anchor_params:
                            p.add_(p0 - p, alpha=pull)

                ep_pol += float(pol_loss.detach().cpu())
                ep_kl += float(kl_loss.detach().cpu())
                ep_vmse += float(val_mse.detach().cpu())
                ep_vwdl += float(val_wdl.detach().cpu())
                ep_aux += float(aux_loss.detach().cpu())
                ep_steps += 1
                global_step += 1

                # Gentle GPU duty-cycle pacing (keeps RX 6950 XT cool & quiet at ~50% load)
                if sleep_ratio > 0.0:
                    step_dt = time.perf_counter() - t_st0
                    time.sleep(min(0.5, step_dt * sleep_ratio))
                if args.max_steps > 0 and ep_steps >= args.max_steps:
                    stop_ep = True
                    break

            if len(sh_order) >= 4 and (sh_i % max(1, len(sh_order) // 4) == 0 or sh_i == len(sh_order)):
                d_now = max(1, ep_steps)
                print(
                    f"  ep{ep} shard {sh_i}/{len(sh_order)} ({(time.time()-t_ep0)/60:.1f}m, {ep_steps} steps, lr={lr_now:.2e}, nf={nonfinite}) | "
                    f"pol={ep_pol/d_now:.4f} kl={ep_kl/d_now:.4f} vmse={ep_vmse/d_now:.4f} vwdl={ep_vwdl/d_now:.4f} aux={ep_aux/d_now:.4f}",
                    flush=True,
                )

        # Save epoch checkpoint and evaluate held-out policy & value probe
        ep_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ep_sds.append(ep_sd)
        ep_path = out_dir / f"hydra_exit_ep{ep}.pt"
        cpu_m = GalconGen8Transformer(**{k: v for k, v in model.config.items() if k != "model_class"})
        cpu_m.load_state_dict(ep_sd)
        meta_ep = dict(parent_meta)
        meta_ep.update(
            {
                "beam_exit_epoch": ep,
                "beam_exit_positions": total_rows,
                "beam_exit_lr": args.lr,
                "beam_exit_anchor_l2": args.anchor_l2,
            }
        )
        save_gen8_checkpoint(ep_path, cpu_m, meta=meta_ep, include_aux=True)

        # Compute RMS parameter drift from frozen parent
        sq_diff = 0.0
        n_el = 0
        for k, v in ep_sd.items():
            if v.is_floating_point():
                d = (v.float() - parent_cpu_sd[k].float())
                sq_diff += float((d * d).sum().item())
                n_el += v.numel()
        rms_drift = math.sqrt(sq_diff / max(1, n_el))

        den = max(1, ep_steps)
        probe_str = _eval_probe(model, tape)
        print(
            f"Epoch {ep}/{args.epochs} ({(time.time()-t_ep0)/60:.1f}m, {ep_steps} steps, nf={nonfinite}) | "
            f"pol={ep_pol/den:.4f} kl={ep_kl/den:.4f} vmse={ep_vmse/den:.4f} vwdl={ep_vwdl/den:.4f} aux={ep_aux/den:.4f} drift_rms={rms_drift:.5f}\n"
            f"  probe | {probe_str}",
            flush=True,
        )

    # Build clean uniform checkpoint soups (excluding & including parent anchor)
    if len(ep_sds) >= 2:
        soup_ep = out_dir / "hydra_exit_soup_eps.pt"
        _save_soup(soup_ep, model.config, ep_sds, {**parent_meta, "beam_exit_soup": "eps"})
        sm, _, _, _ = load_gen8_full_bundle(soup_ep, device="cpu")
        print(f"  {'soup_eps':12s} | {_eval_probe(sm, tape)}", flush=True)
    if len(ep_sds) >= 1:
        soup_anc = out_dir / "hydra_exit_soup_with_parent.pt"
        _save_soup(soup_anc, model.config, [parent_cpu_sd] + ep_sds, {**parent_meta, "beam_exit_soup": "parent+eps"})
        sm, _, _, _ = load_gen8_full_bundle(soup_anc, device="cpu")
        print(f"  {'soup_parent':12s} | {_eval_probe(sm, tape)}", flush=True)

    print(f"DONE training in {(time.time()-t_start)/60:.1f} min -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
