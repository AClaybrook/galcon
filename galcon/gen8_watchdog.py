"""Live Flight Recorder, Bug Watchdog, and Value-Calibration Probe for Gen 8.

Runs in ~2-5 seconds at the end of every training block to catch silent failure modes before
they waste GPU compute:
  1. Deterministic Tick-0..15 AFK Freeze & Multi-Target Opening Split Scan (20 held-out seeds).
  2. Decoupled ``act_gate`` Health & Value Calibration Probe on a cached fixed held-out tape
     (``val_mse``, ``val_sign_acc``, ``val_bias``, ``p_hold_open``, ``p_hold_mid``,
     ``gate0_logit_mid_med``, ``ent_gate_mid``, ``sec_fleet_fire_mid``, ``k2_rate_open``).
  3. PFSP League Pool Audit (pool size, min/max WR, obsolete snapshots).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

from galcon.gen6_train import DEFAULT_ARENA_ROOT, _load_sparring_bot
from galcon.gen7_model import GEN7_GLOB_DIM, GEN7_MAX_FLEETS, GEN7_TOKEN_DIM, extract_gen7_state
from galcon.gen8_model import (
    GEN8_MAX_FLEETS,
    GEN8_MAX_PLANETS,
    GalconGen8Agent,
    GalconGen8Transformer,
    _legal_target_fraction,
    augment_gen8_batch,
    compute_gen8_sel_extra_batch,
    load_gen8_bundle,
    load_gen8_full_bundle,
)
from galcon.heuristic_bot import GalconTacticalBot
from galcon.sim import GalconSim, SendOrder, generate_galcon_map

DEFAULT_FREEZE_SEEDS: Tuple[int, ...] = tuple(list(range(40000, 40010)) + list(range(50000, 50010)))
DEFAULT_TAPE_SEEDS: Tuple[int, ...] = (60000, 60001, 60002, 60003, 60004, 60005)
TAPE_SAMPLE_TICKS: Tuple[int, ...] = (0, 10, 25, 40, 60, 80, 100, 120, 140, 160, 180)


def check_opening_deadlocks_gen8(
    model: GalconGen8Transformer,
    *,
    opening_model: Optional[GalconGen8Transformer] = None,
    opening_swap_t: float = 10.0,
    seeds: Sequence[int] = DEFAULT_FREEZE_SEEDS,
    max_check_ticks: int = 16,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Scan held-out maps with greedy ``GalconGen8Agent`` for tick-0 deadlocks & multi-target splits."""
    agent = GalconGen8Agent(
        model=model,
        opening_model=opening_model,
        opening_swap_t=opening_swap_t,
        device=device,
    )
    deadlock_seeds: List[int] = []
    first_ticks: List[int] = []
    tick0_moves = 0
    tick0_multi_tgts = 0

    for sd in seeds:
        sim = GalconSim(
            generate_galcon_map(seed=int(sd), num_planets=26, width=618.0, height=412.0, symmetric=True),
            [],
            width=618.0,
            height=412.0,
            max_ticks=240,
            allow_redirect=True,
            use_cpp=True,
        )
        agent.reset()
        first_mv = -1
        for t in range(int(max_check_ticks)):
            ords = agent.act(sim, 1)
            if ords:
                first_mv = t
                if t == 0:
                    tick0_moves += 1
                    dsts = {o.dst_id for o in ords if isinstance(o, SendOrder)}
                    if len(dsts) >= 2:
                        tick0_multi_tgts += 1
                break
            sim.step({1: [], 2: []})
        if first_mv < 0:
            deadlock_seeds.append(int(sd))
            first_ticks.append(int(max_check_ticks))
        else:
            first_ticks.append(first_mv)

    n_tot = max(1, len(seeds))
    return {
        "n_seeds": len(seeds),
        "tick0_deadlocks": len(deadlock_seeds),
        "deadlock_seeds": deadlock_seeds[:8],
        "tick0_send_pct": round(100.0 * tick0_moves / n_tot, 1),
        "tick0_multi_send_pct": round(100.0 * tick0_multi_tgts / n_tot, 1),
        "first_move_tick_mean": round(float(np.mean(first_ticks)) if first_ticks else 0.0, 2),
        "first_move_tick_max": int(max(first_ticks)) if first_ticks else 0,
    }


def _make_probe_opp(opp_spec: str, arena_root: Path) -> Any:
    if arena_root.is_dir():
        try:
            return _load_sparring_bot(opp_spec, arena_root)
        except Exception:
            pass
    return GalconTacticalBot()


def build_or_load_gen8_val_probe_tape(
    tape_path: str | Path,
    *,
    ckpt_path: str | Path,
    arena_root: Path = DEFAULT_ARENA_ROOT,
    opp_spec: str = "self",
    seeds: Sequence[int] = DEFAULT_TAPE_SEEDS,
    force_rebuild: bool = False,
) -> Dict[str, np.ndarray]:
    """Create once (or load cached) a balanced pure self-play trajectory tape with full Gen 8 raw fields."""
    tp = Path(tape_path)
    req_keys = ("tok", "raw_ships", "raw_x", "raw_p_rad", "sel_mask", "outcome", "tape_version")
    if tp.is_file() and not force_rebuild:
        try:
            with np.load(str(tp)) as z:
                if (
                    all(k in z for k in req_keys)
                    and int(z["tape_version"][0]) >= 2
                    and len(z["outcome"]) >= 16
                ):
                    return {k: z[k] for k in z.files}
        except Exception:
            pass

    agent = GalconGen8Agent(ckpt_path, device="cpu")
    opp = GalconGen8Agent(ckpt_path, device="cpu") if str(opp_spec).lower() == "self" else _make_probe_opp(opp_spec, arena_root)
    max_p = GEN8_MAX_PLANETS
    max_f = GEN8_MAX_FLEETS
    max_t = max_p + max_f

    rows: Dict[str, List[Any]] = {
        "tok": [], "coords": [], "ftgt": [], "tok_mask": [],
        "planet_mask": [], "legal_tgt": [], "sel_mask": [], "glob": [],
        "raw_ships": [], "raw_x": [], "raw_y": [],
        "raw_p_rad": [], "raw_p_ships": [], "raw_p_own_sign": [],
        "map_diag": [], "fleet_speed": [], "is_open": [], "outcome": [],
    }
    sample_set = set(TAPE_SAMPLE_TICKS)

    for sd in seeds:
        for seat in (1, 2):
            opp_seat = 2 if seat == 1 else 1
            sim = GalconSim(
                generate_galcon_map(seed=int(sd), num_planets=26, width=618.0, height=412.0, symmetric=True),
                [],
                width=618.0,
                height=412.0,
                max_ticks=240,
                allow_redirect=True,
                use_cpp=True,
            )
            agent.reset()
            if hasattr(opp, "reset"):
                opp.reset()
            ep_snaps: List[Tuple[Any, bool]] = []
            while not sim.done and sim.tick < sim.max_ticks:
                t = int(sim.tick)
                if t in sample_set:
                    mx, my = agent._get_mirror(sim, seat)
                    enc = extract_gen7_state(sim, seat, mirror_x=mx, mirror_y=my, max_planets=max_p, max_fleets=max_f)
                    if len(enc.planet_ids) > 0 and np.any(enc.legal_targets):
                        ep_snaps.append((enc, t < 40))
                o_me = agent.act(sim, seat)
                o_en = opp.act(sim, opp_seat)
                sim.step({seat: o_me, opp_seat: o_en})

            w = sim.winner()
            out_v = 1.0 if w == seat else (0.0 if w == 0 else -1.0)
            for enc, is_op in ep_snaps:
                pc = len(enc.planet_ids)
                fc = min(max_f, len(enc.fleet_ids))
                tok = np.zeros((max_t, GEN7_TOKEN_DIM), dtype=np.float16)
                coords = np.zeros((max_t, 2), dtype=np.float16)
                ftgt = np.full(max_t, -1, dtype=np.int16)
                tmask = np.zeros(max_t, dtype=np.bool_)
                pmask = np.zeros(max_p, dtype=np.bool_)
                ltmask = np.zeros(max_p, dtype=np.bool_)
                smask = np.zeros(max_t, dtype=np.bool_)
                rsh = np.zeros(max_t, dtype=np.float16)
                rx = np.zeros(max_t, dtype=np.float16)
                ry = np.zeros(max_t, dtype=np.float16)
                prad = np.zeros(max_p, dtype=np.float16)
                psh = np.zeros(max_p, dtype=np.float16)
                pown = np.zeros(max_p, dtype=np.int8)

                tok[:pc] = enc.tok[:pc]
                coords[:pc] = enc.coords[:pc]
                tmask[:pc] = True
                pmask[:pc] = True
                ltmask[:pc] = enc.legal_targets[:pc]
                smask[:pc] = enc.sel_mask[:pc]
                rsh[:pc] = enc.raw_ships[:pc]
                rx[:pc] = enc.raw_x[:pc]
                ry[:pc] = enc.raw_y[:pc]
                prad[:pc] = enc.raw_p_rad[:pc]
                psh[:pc] = enc.raw_p_ships[:pc]
                pown[:pc] = np.round(enc.raw_p_own_sign[:pc]).astype(np.int8)
                if fc > 0:
                    tok[max_p : max_p + fc] = enc.tok[pc : pc + fc]
                    coords[max_p : max_p + fc] = enc.coords[pc : pc + fc]
                    ftgt[max_p : max_p + fc] = enc.ftgt[pc : pc + fc]
                    tmask[max_p : max_p + fc] = True
                    smask[max_p : max_p + fc] = enc.sel_mask[pc : pc + fc]
                    rsh[max_p : max_p + fc] = enc.raw_ships[pc : pc + fc]
                    rx[max_p : max_p + fc] = enc.raw_x[pc : pc + fc]
                    ry[max_p : max_p + fc] = enc.raw_y[pc : pc + fc]

                rows["tok"].append(tok)
                rows["coords"].append(coords)
                rows["ftgt"].append(ftgt)
                rows["tok_mask"].append(tmask)
                rows["planet_mask"].append(pmask)
                rows["legal_tgt"].append(ltmask)
                rows["sel_mask"].append(smask)
                rows["glob"].append(enc.glob.astype(np.float32))
                rows["raw_ships"].append(rsh)
                rows["raw_x"].append(rx)
                rows["raw_y"].append(ry)
                rows["raw_p_rad"].append(prad)
                rows["raw_p_ships"].append(psh)
                rows["raw_p_own_sign"].append(pown)
                rows["map_diag"].append(float(enc.map_diag))
                rows["fleet_speed"].append(float(enc.fleet_speed))
                rows["is_open"].append(is_op)
                rows["outcome"].append(out_v)

    tape = {
        "tok": np.stack(rows["tok"], axis=0) if rows["tok"] else np.zeros((0, max_t, GEN7_TOKEN_DIM), dtype=np.float16),
        "coords": np.stack(rows["coords"], axis=0) if rows["coords"] else np.zeros((0, max_t, 2), dtype=np.float16),
        "ftgt": np.stack(rows["ftgt"], axis=0) if rows["ftgt"] else np.full((0, max_t), -1, dtype=np.int16),
        "tok_mask": np.stack(rows["tok_mask"], axis=0) if rows["tok_mask"] else np.zeros((0, max_t), dtype=np.bool_),
        "planet_mask": np.stack(rows["planet_mask"], axis=0) if rows["planet_mask"] else np.zeros((0, max_p), dtype=np.bool_),
        "legal_tgt": np.stack(rows["legal_tgt"], axis=0) if rows["legal_tgt"] else np.zeros((0, max_p), dtype=np.bool_),
        "sel_mask": np.stack(rows["sel_mask"], axis=0) if rows["sel_mask"] else np.zeros((0, max_t), dtype=np.bool_),
        "glob": np.stack(rows["glob"], axis=0) if rows["glob"] else np.zeros((0, GEN7_GLOB_DIM), dtype=np.float32),
        "raw_ships": np.stack(rows["raw_ships"], axis=0) if rows["raw_ships"] else np.zeros((0, max_t), dtype=np.float16),
        "raw_x": np.stack(rows["raw_x"], axis=0) if rows["raw_x"] else np.zeros((0, max_t), dtype=np.float16),
        "raw_y": np.stack(rows["raw_y"], axis=0) if rows["raw_y"] else np.zeros((0, max_t), dtype=np.float16),
        "raw_p_rad": np.stack(rows["raw_p_rad"], axis=0) if rows["raw_p_rad"] else np.zeros((0, max_p), dtype=np.float16),
        "raw_p_ships": np.stack(rows["raw_p_ships"], axis=0) if rows["raw_p_ships"] else np.zeros((0, max_p), dtype=np.float16),
        "raw_p_own_sign": np.stack(rows["raw_p_own_sign"], axis=0) if rows["raw_p_own_sign"] else np.zeros((0, max_p), dtype=np.int8),
        "map_diag": np.asarray(rows["map_diag"], dtype=np.float32),
        "fleet_speed": np.asarray(rows["fleet_speed"], dtype=np.float32),
        "is_open": np.asarray(rows["is_open"], dtype=np.bool_),
        "outcome": np.asarray(rows["outcome"], dtype=np.float32),
        "tape_version": np.asarray([2], dtype=np.int32),
    }
    tp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(tp), **tape)
    return tape


@torch.inference_mode()
def evaluate_gen8_policy_and_value_health(
    model: GalconGen8Transformer,
    tape: Dict[str, np.ndarray],
    *,
    opening_model: Optional[GalconGen8Transformer] = None,
    device: str | torch.device = "cpu",
) -> Dict[str, float]:
    """Score held-out value calibration, decoupled ``act_gate`` health, and redirect discipline."""
    n = int(len(tape.get("outcome", [])))
    if n == 0:
        return {
            "n_states": 0, "val_mse": 0.0, "val_sign_acc": 0.0, "val_bias": 0.0,
            "p_hold_open": 0.0, "p_hold_mid": 0.0,
            "gate0_logit_mid_med": 0.0, "gate0_logit_mid_p10": 0.0, "gate0_logit_mid_min": 0.0,
            "ent_gate_open": 0.0, "ent_gate_mid": 0.0,
            "ent_tgt_open": 0.0, "ent_tgt_mid": 0.0,
            "sec_fleet_fire_mid": 0.0,
        }

    dev = torch.device(device)
    model = model.to(dev).eval()
    max_p = int(tape["planet_mask"].shape[1])

    # Trim trailing unused fleet slots for speed
    tmask_np = tape["tok_mask"]
    if tmask_np.shape[1] > max_p:
        nz = np.flatnonzero(tmask_np[:, max_p:].any(axis=0))
        t_lim = max_p + (int(nz[-1]) + 1 if nz.size > 0 else 0)
    else:
        t_lim = max_p

    tok = torch.from_numpy(tape["tok"][:, :t_lim].astype(np.float32)).to(dev)
    coords = torch.from_numpy(tape["coords"][:, :t_lim].astype(np.float32)).to(dev)
    ftgt = torch.from_numpy(tape["ftgt"][:, :t_lim].astype(np.int64)).to(dev)
    tmask = torch.from_numpy(tmask_np[:, :t_lim]).to(dev)
    pmask = torch.from_numpy(tape["planet_mask"]).to(dev)
    ltmask = torch.from_numpy(tape["legal_tgt"]).to(dev)
    smask = torch.from_numpy(tape["sel_mask"][:, :t_lim]).to(dev)
    glob = torch.from_numpy(tape["glob"].astype(np.float32)).to(dev)
    rsh = torch.from_numpy(tape["raw_ships"][:, :t_lim].astype(np.float32)).to(dev)
    rx = torch.from_numpy(tape["raw_x"][:, :t_lim].astype(np.float32)).to(dev)
    ry = torch.from_numpy(tape["raw_y"][:, :t_lim].astype(np.float32)).to(dev)
    prad = torch.from_numpy(tape["raw_p_rad"].astype(np.float32)).to(dev)
    psh = torch.from_numpy(tape["raw_p_ships"].astype(np.float32)).to(dev)
    pown = torch.from_numpy(tape["raw_p_own_sign"].astype(np.float32)).to(dev)
    diag = torch.from_numpy(tape["map_diag"].astype(np.float32)).to(dev)
    spd = torch.from_numpy(tape["fleet_speed"].astype(np.float32)).to(dev)

    tok8, glob8, pair_feat = augment_gen8_batch(
        tok, coords, ftgt, glob, tmask, pmask, rsh, rx, ry, prad, psh, pown, diag, spd
    )
    h_cls, h_ent = model.encode(tok8, pair_feat, glob8, tmask)
    val_np = model.decode_value_only(h_cls, h_ent, tmask).float().cpu().numpy()
    out_np = tape["outcome"].astype(np.float32)

    val_mse = float(np.mean((val_np - out_np) ** 2))
    decisive = np.abs(out_np) > 0.5
    val_sign_acc = float(np.mean((val_np[decisive] > 0.0) == (out_np[decisive] > 0.0))) if np.any(decisive) else 0.5
    val_bias = float(np.mean(val_np - out_np))

    open_smooth = torch.exp(-glob[:, 0] * 6.0)
    step0_sum = torch.stack(
        [
            torch.ones(n, dtype=torch.float32, device=dev),
            torch.zeros(n, dtype=torch.float32, device=dev),
            _legal_target_fraction(ltmask),
            open_smooth,
        ],
        dim=-1,
    )
    h_cls0 = model.make_step_cls(h_cls, 0, step0_sum)
    g0_logit, tgt_l = model.decode_gate_and_target(h_cls0, h_ent, pmask, ltmask, 0)
    g0_logit = g0_logit.float()
    tgt_l = tgt_l.float()
    p_act = torch.sigmoid(g0_logit).clamp(1e-6, 1.0 - 1e-6)
    p_hold = (1.0 - p_act).cpu().numpy()
    ent_gate = (-(p_act * torch.log(p_act) + (1.0 - p_act) * torch.log(1.0 - p_act))).cpu().numpy()
    g0_np = g0_logit.cpu().numpy()

    tgt_lp = F.log_softmax(tgt_l, dim=-1)
    tgt_p = tgt_lp.exp()
    ent_tgt = (-(tgt_p * torch.where(ltmask, tgt_lp, torch.zeros_like(tgt_lp))).sum(dim=-1)).cpu().numpy()

    # Probe fleet secondary redirect firing rate on top-1 target
    top_t = tgt_l.argmax(dim=-1)
    zero_uf = torch.zeros((n, t_lim), dtype=torch.bool, device=dev)
    zero_cm = torch.zeros((n, max_p), dtype=torch.float32, device=dev)
    ex, leg = compute_gen8_sel_extra_batch(
        top_t, rsh, rsh, rx, ry, prad, psh, pown,
        ftgt, smask, zero_uf, tok8, zero_cm, diag, spd, max_p,
    )
    _, sec_l = model.decode_sources(h_cls0, h_ent, top_t, ex, leg, max_p)
    sec_p = torch.sigmoid(sec_l.float()).cpu().numpy()
    leg_np = leg.cpu().numpy()

    is_open = tape["is_open"].astype(np.bool_)
    is_mid = ~is_open
    if not np.any(is_mid):
        is_mid = np.ones(n, dtype=np.bool_)
    if not np.any(is_open):
        is_open = np.ones(n, dtype=np.bool_)

    # If a dedicated Stage 2 opening_model is bundled, evaluate opening gate/target stats with it!
    p_hold_open_arr = p_hold[is_open]
    ent_gate_open_arr = ent_gate[is_open]
    ent_tgt_open_arr = ent_tgt[is_open]
    if opening_model is not None and np.any(tape["is_open"]):
        om = opening_model.to(dev).eval()
        om_idx = torch.from_numpy(np.flatnonzero(tape["is_open"]).astype(np.int64)).to(dev)
        oh_cls, oh_ent = om.encode(tok8[om_idx], pair_feat[om_idx], glob8[om_idx], tmask[om_idx])
        oh_cls0 = om.make_step_cls(oh_cls, 0, step0_sum[om_idx])
        og0_l, otgt_l = om.decode_gate_and_target(oh_cls0, oh_ent, pmask[om_idx], ltmask[om_idx], 0)
        og0_l = og0_l.float()
        otgt_l = otgt_l.float()
        op_act = torch.sigmoid(og0_l).clamp(1e-6, 1.0 - 1e-6)
        p_hold_open_arr = (1.0 - op_act).cpu().numpy()
        ent_gate_open_arr = (-(op_act * torch.log(op_act) + (1.0 - op_act) * torch.log(1.0 - op_act))).cpu().numpy()
        ot_lp = F.log_softmax(otgt_l, dim=-1)
        ot_p = ot_lp.exp()
        ent_tgt_open_arr = (-(ot_p * torch.where(ltmask[om_idx], ot_lp, torch.zeros_like(ot_lp))).sum(dim=-1)).cpu().numpy()

    if t_lim > max_p:
        fl_leg_mid = leg_np[is_mid, max_p:]
        sec_fl_mid = sec_p[is_mid, max_p:]
        sec_fleet_fire_mid = float(np.mean(sec_fl_mid[fl_leg_mid])) if np.any(fl_leg_mid) else 0.0
    else:
        sec_fleet_fire_mid = 0.0

    return {
        "n_states": n,
        "val_mse": round(val_mse, 4),
        "val_sign_acc": round(val_sign_acc, 4),
        "val_bias": round(val_bias, 4),
        "p_hold_open": round(float(np.mean(p_hold_open_arr)), 4),
        "p_hold_mid": round(float(np.mean(p_hold[is_mid])), 4),
        "gate0_logit_mid_med": round(float(np.median(g0_np[is_mid])), 3),
        "gate0_logit_mid_p10": round(float(np.percentile(g0_np[is_mid], 10)), 3),
        "gate0_logit_mid_min": round(float(np.min(g0_np[is_mid])), 3),
        "ent_gate_open": round(float(np.mean(ent_gate_open_arr)), 4),
        "ent_gate_mid": round(float(np.mean(ent_gate[is_mid])), 4),
        "ent_tgt_open": round(float(np.mean(ent_tgt_open_arr)), 4),
        "ent_tgt_mid": round(float(np.mean(ent_tgt[is_mid])), 4),
        "sec_fleet_fire_mid": round(sec_fleet_fire_mid, 4),
    }


def audit_gen8_league_pool(state_path: Optional[str | Path]) -> Dict[str, Any]:
    if not state_path or not Path(state_path).is_file():
        return {"pool_size": 0, "min_wr": 0.0, "max_wr": 0.0, "obsolete_snaps": 0}
    try:
        blob = torch.load(str(state_path), map_location="cpu", weights_only=False)
        entries = blob.get("league_pool", {}).get("entries", [])
    except Exception:
        return {"pool_size": 0, "min_wr": 0.0, "max_wr": 0.0, "obsolete_snaps": 0}
    if not entries:
        return {"pool_size": 0, "min_wr": 0.0, "max_wr": 0.0, "obsolete_snaps": 0}
    wrs = [float(e.get("wr_ema", 0.5)) for e in entries]
    obs = sum(1 for e in entries if int(e.get("games", 0)) >= 100 and float(e.get("wr_ema", 0.5)) >= 0.92)
    return {
        "pool_size": len(entries),
        "min_wr": round(min(wrs), 4),
        "max_wr": round(max(wrs), 4),
        "obsolete_snaps": int(obs),
    }


def run_gen8_watchdog(
    ckpt_path: str | Path,
    *,
    state_path: Optional[str | Path] = None,
    tape_path: Optional[str | Path] = None,
    arena_root: Path = DEFAULT_ARENA_ROOT,
    seeds: Sequence[int] = DEFAULT_FREEZE_SEEDS,
    tape_seeds: Sequence[int] = DEFAULT_TAPE_SEEDS,
    device: str = "cpu",
    save_json: Optional[str | Path] = None,
) -> Dict[str, Any]:
    model, opening_model, swap_t, meta = load_gen8_full_bundle(ckpt_path, device=device)
    model.eval()
    if opening_model is not None:
        opening_model.eval()

    freeze = check_opening_deadlocks_gen8(
        model,
        opening_model=opening_model,
        opening_swap_t=swap_t,
        seeds=seeds,
        device=device,
    )
    tp = Path(tape_path) if tape_path is not None else Path(ckpt_path).with_name("gen8_val_probe_tape.npz")
    tape = build_or_load_gen8_val_probe_tape(
        tp, ckpt_path=ckpt_path, arena_root=arena_root, seeds=tape_seeds
    )
    health = evaluate_gen8_policy_and_value_health(
        model, tape, opening_model=opening_model, device=device
    )
    pool_audit = audit_gen8_league_pool(state_path)

    alarms: List[str] = []
    if freeze["tick0_deadlocks"] > 0:
        alarms.append(f"CRITICAL: tick0_deadlocks={freeze['tick0_deadlocks']} seeds={freeze['deadlock_seeds']}")
    if health["n_states"] > 0 and health["p_hold_mid"] < 0.03:
        alarms.append(f"CRITICAL: act_gate_collapsed (p_hold_mid={health['p_hold_mid']:.3f} < 0.03)")
    if health["n_states"] > 0 and health["p_hold_mid"] > 0.95:
        alarms.append(f"WARNING: excessive_passivity (p_hold_mid={health['p_hold_mid']:.3f} > 0.95)")
    if health["n_states"] > 0 and health["sec_fleet_fire_mid"] > 0.35:
        alarms.append(f"WARNING: redirect_spam (sec_fleet_fire_mid={health['sec_fleet_fire_mid']:.3f} > 0.35)")
    if health["n_states"] > 0 and health["val_sign_acc"] < 0.65:
        alarms.append(f"WARNING: value_undertrained (val_sign_acc={health['val_sign_acc']:.3f} < 0.65)")

    report: Dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "meta_iter": int(meta.get("iter", 0)),
        "meta_games": int(meta.get("total_games", 0)),
        "freeze": freeze,
        "health": health,
        "pool": pool_audit,
        "alarms": alarms,
        "status": "HEALTHY" if not alarms else ("CRITICAL" if any(a.startswith("CRITICAL") for a in alarms) else "WARNING"),
    }
    if save_json is not None:
        sp = Path(save_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[gen8 watchdog] status={report['status']} deadlocks={freeze['tick0_deadlocks']}/{freeze['n_seeds']} "
        f"t0_send={freeze['tick0_send_pct']:.0f}% t0_multi={freeze['tick0_multi_send_pct']:.0f}% | "
        f"val_mse={health['val_mse']:.4f} sign_acc={health['val_sign_acc']*100:.1f}% | "
        f"P(HOLD) open={health['p_hold_open']*100:.1f}% mid={health['p_hold_mid']*100:.1f}% "
        f"fl_redir_p={health['sec_fleet_fire_mid']*100:.1f}% | pool={pool_audit['pool_size']}",
        flush=True,
    )
    for a in alarms:
        print(f"  [ALARM] {a}", flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Galcon Gen 8 Live Flight Recorder & Health Watchdog")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--state", type=str, default=None)
    ap.add_argument("--tape", type=str, default=None)
    ap.add_argument("--arena-root", type=str, default=str(DEFAULT_ARENA_ROOT))
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--n-seeds", type=int, default=len(DEFAULT_FREEZE_SEEDS))
    ap.add_argument("--n-tape-seeds", type=int, default=len(DEFAULT_TAPE_SEEDS))
    ap.add_argument("--save-json", type=str, default=None)
    args = ap.parse_args(argv)

    run_gen8_watchdog(
        args.ckpt,
        state_path=args.state,
        tape_path=args.tape,
        arena_root=Path(args.arena_root),
        seeds=DEFAULT_FREEZE_SEEDS[: max(1, int(args.n_seeds))],
        tape_seeds=DEFAULT_TAPE_SEEDS[: max(1, int(args.n_tape_seeds))],
        device=args.device,
        save_json=args.save_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
