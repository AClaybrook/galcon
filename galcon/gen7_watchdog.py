"""Live Flight Recorder, Bug Watchdog, Value-Calibration Probe, and Plateau A/B Sweeper for Gen 7 / 7.5.

Runs in ~2-4 seconds at the end of every training block to catch silent failure modes before they
waste hours of compute:
  1. Deterministic Tick-0..15 AFK Freeze Scan across all 20 held-out eval seeds (40k + 50k).
  2. Policy & Action-Head Degeneracy Probe (P(HOLD), MarginTarget fire rate, hold_lp, EmptySel%, ent_act).
  3. Fixed Held-Out Value Calibration Benchmark (val_mse, val_sign_acc, val_bias on cached probe tape).
  4. PFSP League Memory & Obsolete-Snapshot Audit.
  5. Plateau Bottleneck Classifier + Automatic Zero-Training Live Inference A/B Sweeper.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

from galcon.heuristic_bot import GalconTacticalBot
from galcon.gen6_train import DEFAULT_ARENA_ROOT, _load_sparring_bot, _mp_context_for_workers
from galcon.gen7_model import (
    GEN7_GLOB_DIM,
    GEN7_MAX_FLEETS,
    GEN7_TOKEN_DIM,
    GalconGen7Agent,
    GalconGen7Transformer,
    extract_gen7_state,
    load_gen7_bundle,
    margin_target_select,
)
from galcon.sim import GalconSim, generate_galcon_map

DEFAULT_FREEZE_SEEDS: Tuple[int, ...] = tuple(list(range(40000, 40010)) + list(range(50000, 50010)))
DEFAULT_TAPE_SEEDS: Tuple[int, ...] = (60000, 60001, 60002, 60003, 60004, 60005)
TAPE_SAMPLE_TICKS: Tuple[int, ...] = (10, 25, 40, 60, 80, 100, 120, 140, 160, 180)


def check_opening_deadlocks(
    model: GalconGen7Transformer,
    *,
    seeds: Sequence[int] = DEFAULT_FREEZE_SEEDS,
    max_check_ticks: int = 16,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Scan held-out maps with greedy GalconGen7Agent for tick-0 / opening AFK deadlocks."""
    agent = GalconGen7Agent(main_model=model, device=device)
    deadlock_seeds: List[int] = []
    first_ticks: List[int] = []
    tick0_moves = 0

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


def build_or_load_val_probe_tape(
    tape_path: str | Path,
    *,
    ckpt_path: str | Path,
    arena_root: Path = DEFAULT_ARENA_ROOT,
    opp_spec: str = "arena:waffleopt",
    seeds: Sequence[int] = DEFAULT_TAPE_SEEDS,
    force_rebuild: bool = False,
) -> Dict[str, np.ndarray]:
    """Create once (or load cached) a fixed held-out trajectory tape for cross-block value calibration."""
    tp = Path(tape_path)
    if tp.is_file() and not force_rebuild:
        try:
            with np.load(str(tp)) as z:
                if "tok" in z and "outcome" in z and len(z["outcome"]) >= 16:
                    return {k: z[k] for k in z.files}
        except Exception:
            pass

    agent = GalconGen7Agent(ckpt_path, device="cpu")
    opp = _make_probe_opp(opp_spec, arena_root)
    max_p = 26
    max_t = max_p + GEN7_MAX_FLEETS

    rows_tok: List[np.ndarray] = []
    rows_coords: List[np.ndarray] = []
    rows_ftgt: List[np.ndarray] = []
    rows_tmask: List[np.ndarray] = []
    rows_pmask: List[np.ndarray] = []
    rows_ltmask: List[np.ndarray] = []
    rows_glob: List[np.ndarray] = []
    rows_is_open: List[bool] = []
    rows_outcome: List[float] = []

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
                    enc = extract_gen7_state(sim, seat, mirror_x=mx, mirror_y=my, max_planets=max_p)
                    if len(enc.planet_ids) > 0 and np.any(enc.legal_targets):
                        ep_snaps.append((enc, t < 40))
                o_me = agent.act(sim, seat)
                o_en = opp.act(sim, opp_seat)
                sim.step({seat: o_me, opp_seat: o_en})
            w = sim.winner()
            out_v = 1.0 if w == seat else (0.0 if w == 0 else -1.0)
            for enc, is_op in ep_snaps:
                pc = len(enc.planet_ids)
                fc = min(GEN7_MAX_FLEETS, len(enc.fleet_ids))
                tok = np.zeros((max_t, GEN7_TOKEN_DIM), dtype=np.float16)
                coords = np.zeros((max_t, 2), dtype=np.float16)
                ftgt = np.full(max_t, -1, dtype=np.int16)
                tmask = np.zeros(max_t, dtype=np.bool_)
                pmask = np.zeros(max_p, dtype=np.bool_)
                ltmask = np.zeros(max_p, dtype=np.bool_)
                tok[:pc] = enc.tok[:pc]
                coords[:pc] = enc.coords[:pc]
                tmask[:pc] = True
                pmask[:pc] = True
                ltmask[:pc] = enc.legal_targets[:pc]
                if fc > 0:
                    tok[max_p : max_p + fc] = enc.tok[pc : pc + fc]
                    coords[max_p : max_p + fc] = enc.coords[pc : pc + fc]
                    ftgt[max_p : max_p + fc] = enc.ftgt[pc : pc + fc]
                    tmask[max_p : max_p + fc] = True
                rows_tok.append(tok)
                rows_coords.append(coords)
                rows_ftgt.append(ftgt)
                rows_tmask.append(tmask)
                rows_pmask.append(pmask)
                rows_ltmask.append(ltmask)
                rows_glob.append(enc.glob.astype(np.float32))
                rows_is_open.append(is_op)
                rows_outcome.append(out_v)

    tape = {
        "tok": np.stack(rows_tok, axis=0) if rows_tok else np.zeros((0, max_t, GEN7_TOKEN_DIM), dtype=np.float16),
        "coords": np.stack(rows_coords, axis=0) if rows_coords else np.zeros((0, max_t, 2), dtype=np.float16),
        "ftgt": np.stack(rows_ftgt, axis=0) if rows_ftgt else np.full((0, max_t), -1, dtype=np.int16),
        "tok_mask": np.stack(rows_tmask, axis=0) if rows_tmask else np.zeros((0, max_t), dtype=np.bool_),
        "planet_mask": np.stack(rows_pmask, axis=0) if rows_pmask else np.zeros((0, max_p), dtype=np.bool_),
        "legal_tgt": np.stack(rows_ltmask, axis=0) if rows_ltmask else np.zeros((0, max_p), dtype=np.bool_),
        "glob": np.stack(rows_glob, axis=0) if rows_glob else np.zeros((0, GEN7_GLOB_DIM), dtype=np.float32),
        "is_open": np.asarray(rows_is_open, dtype=np.bool_),
        "outcome": np.asarray(rows_outcome, dtype=np.float32),
    }
    tp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(tp), **tape)
    return tape


@torch.inference_mode()
def evaluate_policy_and_value_health(
    model: GalconGen7Transformer,
    tape: Dict[str, np.ndarray],
    *,
    device: str | torch.device = "cpu",
) -> Dict[str, float]:
    """Score held-out value calibration and action-head health in one fast batched pass (~0.2s)."""
    n = int(len(tape.get("outcome", [])))
    if n == 0:
        return {
            "n_states": 0, "val_mse": 0.0, "val_sign_acc": 0.0, "val_bias": 0.0,
            "p_hold_open": 0.0, "p_hold_mid": 0.0, "margin_hold_rate": 0.0,
            "hold_lp_mean": 0.0, "hold_lp_min": 0.0,
            "hold_lp_mid_med": 0.0, "hold_lp_mid_p10": 0.0, "hold_lp_mid_min": 0.0,
            "ent_act_open": 0.0, "ent_act_mid": 0.0,
        }

    dev = torch.device(device)
    model = model.to(dev).eval()
    tok = torch.from_numpy(tape["tok"]).to(dev).float()
    coords = torch.from_numpy(tape["coords"]).to(dev).float()
    ftgt = torch.from_numpy(tape["ftgt"]).to(dev).long()
    tmask = torch.from_numpy(tape["tok_mask"]).to(dev)
    pmask = torch.from_numpy(tape["planet_mask"]).to(dev)
    ltmask = torch.from_numpy(tape["legal_tgt"]).to(dev)
    glob = torch.from_numpy(tape["glob"]).to(dev).float()

    h_cls, h_ent = model.encode(tok, coords, ftgt, glob, tmask)
    act_logits, _, val_pred = model.decode_target_and_value(h_cls, h_ent, tmask, pmask, legal_target_mask=ltmask)
    act_logits = act_logits.float()
    val_np = val_pred.float().cpu().numpy()
    out_np = tape["outcome"].astype(np.float32)

    val_mse = float(np.mean((val_np - out_np) ** 2))
    decisive = np.abs(out_np) > 0.5
    val_sign_acc = float(np.mean((val_np[decisive] > 0.0) == (out_np[decisive] > 0.0))) if np.any(decisive) else 0.5
    val_bias = float(np.mean(val_np - out_np))

    logp = F.log_softmax(act_logits, dim=-1)
    probs = logp.exp()
    p_hold = probs[:, 0].cpu().numpy()
    hold_lp = logp[:, 0].cpu().numpy()
    ent_act = -(probs * logp.clamp(min=-30.0)).sum(dim=-1).cpu().numpy()
    margin_act = margin_target_select(act_logits, ltmask).cpu().numpy()

    is_open = tape["is_open"].astype(np.bool_)
    is_mid = ~is_open
    hlp_mid = hold_lp[is_mid] if np.any(is_mid) else hold_lp
    return {
        "n_states": n,
        "val_mse": round(val_mse, 4),
        "val_sign_acc": round(val_sign_acc, 4),
        "val_bias": round(val_bias, 4),
        "p_hold_open": round(float(np.mean(p_hold[is_open])) if np.any(is_open) else float(np.mean(p_hold)), 4),
        "p_hold_mid": round(float(np.mean(p_hold[is_mid])) if np.any(is_mid) else float(np.mean(p_hold)), 4),
        "margin_hold_rate": round(float(np.mean(margin_act == 0)), 4),
        "hold_lp_mean": round(float(np.mean(hold_lp)), 3),
        "hold_lp_min": round(float(np.min(hold_lp)), 3),
        "hold_lp_mid_med": round(float(np.median(hlp_mid)), 3),
        "hold_lp_mid_p10": round(float(np.percentile(hlp_mid, 10)), 3),
        "hold_lp_mid_min": round(float(np.min(hlp_mid)), 3),
        "ent_act_open": round(float(np.mean(ent_act[is_open])) if np.any(is_open) else float(np.mean(ent_act)), 3),
        "ent_act_mid": round(float(np.mean(ent_act[is_mid])) if np.any(is_mid) else float(np.mean(ent_act)), 3),
    }


def audit_pfsp_league(league_dir: Optional[str | Path]) -> Dict[str, Any]:
    """Inspect league_state.json for narrow memory spans or stuck obsolete pinned snapshots."""
    if not league_dir:
        return {"present": False, "pool_size": 0, "game_span": 0, "obsolete_pinned": 0}
    ls_p = Path(league_dir) / "league_state.json"
    if not ls_p.is_file():
        return {"present": False, "pool_size": 0, "game_span": 0, "obsolete_pinned": 0}
    try:
        blob = json.loads(ls_p.read_text(encoding="utf-8"))
        entries = blob.get("entries", [])
    except Exception:
        return {"present": False, "pool_size": 0, "game_span": 0, "obsolete_pinned": 0}
    if not entries:
        return {"present": True, "pool_size": 0, "game_span": 0, "obsolete_pinned": 0}

    obsolete = [
        e for e in entries
        if e.get("pinned", False) and int(e.get("games", 0)) >= 100 and float(e.get("wr_ema", 0.5)) >= 0.92
    ]
    live = [e for e in entries if not (int(e.get("games", 0)) >= 100 and float(e.get("wr_ema", 0.5)) >= 0.92)]
    games_vals = [int(e.get("total_games", 0)) for e in live] or [0]
    wrs = [float(e.get("wr_ema", 0.5)) for e in live] or [0.5]
    return {
        "present": True,
        "pool_size": len(entries),
        "live_size": len(live),
        "game_span": int(max(games_vals) - min(games_vals)),
        "obsolete_pinned": len(obsolete),
        "min_wr_ema": round(min(wrs), 3),
        "max_wr_ema": round(max(wrs), 3),
    }


def _ab_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    arena_root = Path(task["arena_root"])
    opp = _make_probe_opp(str(task["opp_spec"]), arena_root)
    cfg = dict(task["variant_cfg"])
    agent = GalconGen7Agent(
        task["ckpt_path"],
        hold_bias=float(cfg.get("hold_bias", 0.0)),
        sel_threshold=float(cfg.get("sel_threshold", 0.50)),
        redir_threshold=float(cfg.get("redir_threshold", 0.50)),
        margin_hold=bool(cfg.get("margin_hold", True)),
        device="cpu",
    )
    w = d = l = 0
    lens: List[int] = []
    for sd in task["seeds"]:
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
            while not sim.done and sim.tick < sim.max_ticks:
                o1 = agent.act(sim, seat)
                o2 = opp.act(sim, opp_seat)
                sim.step({seat: o1, opp_seat: o2})
            win = sim.winner()
            if win == seat:
                w += 1
            elif win == 0:
                d += 1
            else:
                l += 1
            lens.append(int(sim.tick))
    tot = max(1, w + d + l)
    return {
        "name": str(task["name"]),
        "w": w,
        "d": d,
        "l": l,
        "win_pct": round(100.0 * (w + 0.5 * d) / tot, 1),
        "mean_len": round(float(np.mean(lens)) if lens else 0.0, 1),
    }


DEFAULT_AB_VARIANTS: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    ("baseline", {"hold_bias": 0.0, "margin_hold": True, "sel_threshold": 0.50, "redir_threshold": 0.50}),
    ("aggressive (-0.45 hold)", {"hold_bias": -0.45, "margin_hold": True, "sel_threshold": 0.50, "redir_threshold": 0.50}),
    ("patient (+0.45 hold)", {"hold_bias": 0.45, "margin_hold": True, "sel_threshold": 0.50, "redir_threshold": 0.50}),
    ("argmax_hold", {"hold_bias": 0.0, "margin_hold": False, "sel_threshold": 0.50, "redir_threshold": 0.50}),
    ("multi_surge (thr=0.38)", {"hold_bias": 0.0, "margin_hold": True, "sel_threshold": 0.38, "redir_threshold": 0.45}),
    ("focused_send (thr=0.62)", {"hold_bias": 0.0, "margin_hold": True, "sel_threshold": 0.62, "redir_threshold": 0.62}),
)


def run_live_ab_sweep(
    ckpt_path: str | Path,
    *,
    arena_root: Path = DEFAULT_ARENA_ROOT,
    opp_spec: str = "arena:waffleopt",
    seeds: Sequence[int] = (40000, 40001, 40002, 40003, 40004, 40005),
    workers: int = 4,
    variants: Sequence[Tuple[str, Dict[str, Any]]] = DEFAULT_AB_VARIANTS,
) -> List[Dict[str, Any]]:
    """Run a fast paired side-swapped decoding A/B sweep when a plateau is detected."""
    tasks = [
        {
            "name": name,
            "variant_cfg": cfg,
            "ckpt_path": str(ckpt_path),
            "arena_root": str(arena_root),
            "opp_spec": opp_spec,
            "seeds": [int(s) for s in seeds],
        }
        for name, cfg in variants
    ]
    n_w = max(1, min(int(workers), len(tasks)))
    if n_w <= 1:
        rows = [_ab_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=_mp_context_for_workers()) as ex:
            rows = [f.result() for f in as_completed([ex.submit(_ab_worker, t) for t in tasks])]

    base_wr = next((r["win_pct"] for r in rows if r["name"] == "baseline"), rows[0]["win_pct"] if rows else 0.0)
    for r in rows:
        r["delta_wr"] = round(r["win_pct"] - base_wr, 1)
    rows.sort(key=lambda r: (-r["win_pct"], r["name"]))
    return rows


def run_gen7_flight_recorder(
    ckpt_path: str | Path,
    *,
    tape_path: str | Path = "outputs/gen7_val_probe_tape.npz",
    league_dir: Optional[str | Path] = None,
    history: Optional[Sequence[Dict[str, Any]]] = None,
    summary: Optional[Dict[str, float]] = None,
    diag_md: str = "",
    arena_root: Path = DEFAULT_ARENA_ROOT,
    freeze_seeds: Sequence[int] = DEFAULT_FREEZE_SEEDS,
    tape_seeds: Sequence[int] = DEFAULT_TAPE_SEEDS,
    run_ab_on_plateau: bool = False,
    force_ab: bool = False,
    workers: int = 4,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Run full Gen 7/7.5 flight-recorder health audit, bottleneck classification, and optional plateau A/B."""
    model, _, _, _, meta = load_gen7_bundle(ckpt_path, device=device)
    freeze = check_opening_deadlocks(model, seeds=freeze_seeds, device=device)
    tape = build_or_load_val_probe_tape(
        tape_path, ckpt_path=ckpt_path, arena_root=arena_root, seeds=tape_seeds
    )
    pv = evaluate_policy_and_value_health(model, tape, device=device)
    pfsp = audit_pfsp_league(league_dir)

    red_flags: List[str] = []
    warnings: List[str] = []

    if freeze["tick0_deadlocks"] > 0:
        red_flags.append(f"tick0_deadlock ({freeze['tick0_deadlocks']}/{freeze['n_seeds']} frozen: {freeze['deadlock_seeds']})")
    if pv["n_states"] > 0:
        if pv["p_hold_mid"] < 0.03 or pv["hold_lp_mid_med"] < -5.5:
            red_flags.append(
                f"hold_head_collapsed (p_hold_mid={pv['p_hold_mid']:.3f}, hold_lp_mid_med={pv['hold_lp_mid_med']:.2f})"
            )
        if pv["ent_act_mid"] > 2.25:
            red_flags.append(f"entropy_explosion (ent_act_mid={pv['ent_act_mid']:.2f})")
        if pv["val_sign_acc"] < 0.78:
            warnings.append(f"weak_critic (val_sign_acc={pv['val_sign_acc']*100:.1f}%, val_mse={pv['val_mse']:.3f})")
    if pfsp.get("present"):
        if pfsp.get("obsolete_pinned", 0) > 0:
            warnings.append(f"obsolete_pinned_snaps={pfsp['obsolete_pinned']}")
        if pfsp.get("pool_size", 0) >= 6 and pfsp.get("game_span", 0) < 25000:
            warnings.append(f"narrow_pfsp_memory (span={pfsp['game_span']:,}g)")

    # Plateau & bottleneck classifier
    hist = list(history or [])
    pure_series = [float(r["pure_26r_avg"]) for r in hist if float(r.get("pure_26r_avg", 0.0)) > 0.0]
    if summary and float(summary.get("pure_26r_avg", 0.0)) > 0.0:
        pure_series.append(float(summary["pure_26r_avg"]))

    plateau_detected = False
    rolling_delta = 0.0
    if len(pure_series) >= 4:
        prev_best = max(pure_series[-4:-2])
        recent_best = max(pure_series[-2:])
        rolling_delta = round(recent_best - prev_best, 1)
        if rolling_delta < 8.0:
            plateau_detected = True

    search_lift = 0.0
    if summary and float(summary.get("search_26r_avg", 0.0)) > 0.0 and float(summary.get("pure_26r_avg", 0.0)) > 0.0:
        search_lift = round(float(summary["search_26r_avg"]) - float(summary["pure_26r_avg"]), 1)

    wn_t40 = None
    m_wn = re.search(r"wn t40 prod_d=([+-]?[0-9.]+)", diag_md or "")
    if m_wn:
        wn_t40 = float(m_wn.group(1))

    if red_flags:
        bottleneck = "red_flag_bug"
    elif search_lift >= 90.0 and pv["val_sign_acc"] >= 0.84:
        bottleneck = "policy_limited"
    elif pv["val_sign_acc"] < 0.80 or pv["val_mse"] > 0.36:
        bottleneck = "critic_limited"
    elif wn_t40 is not None and wn_t40 <= -60.0:
        bottleneck = "opening_limited"
    else:
        bottleneck = "healthy_climbing"

    ab_rows: List[Dict[str, Any]] = []
    if force_ab or (run_ab_on_plateau and plateau_detected):
        ab_rows = run_live_ab_sweep(ckpt_path, arena_root=arena_root, workers=workers)

    # Format concise Markdown summary
    status_icon = "ALERT" if red_flags else ("WARN" if warnings else "OK")
    lines = [
        f"### Gen 7.5 Live Flight Recorder (`{status_icon}` | bottleneck=`{bottleneck}`)",
        (
            f"- **Freeze Scan (`{freeze['n_seeds']}` eval seeds):** `{freeze['tick0_deadlocks']}` deadlocks "
            f"| tick-0 send=`{freeze['tick0_send_pct']:.0f}%` | first move mean/max=`{freeze['first_move_tick_mean']:.1f}/{freeze['first_move_tick_max']}t`"
        ),
        (
            f"- **Held-Out Value & Action Health (`{pv['n_states']}` probe states):** "
            f"`val_mse={pv['val_mse']:.3f}` | `sign_acc={pv['val_sign_acc']*100:.1f}%` | "
            f"`P(HOLD) open/mid={pv['p_hold_open']*100:.1f}%/{pv['p_hold_mid']*100:.1f}%` | "
            f"`MarginTarget={pv['margin_hold_rate']*100:.1f}%` | "
            f"`hold_lp_mid={pv['hold_lp_mid_med']:.2f} med (p10 {pv['hold_lp_mid_p10']:.2f}, mean {pv['hold_lp_mean']:.2f})` | "
            f"`ent_act open/mid={pv['ent_act_open']:.2f}/{pv['ent_act_mid']:.2f}`"
        ),
    ]
    if pfsp.get("present"):
        lines.append(
            f"- **PFSP League Health:** `pool={pfsp['pool_size']}` | `game_span={pfsp['game_span']:,}g` "
            f"| `wr_ema=[{pfsp['min_wr_ema']*100:.0f}%..{pfsp['max_wr_ema']*100:.0f}%]` | `obsolete_pinned={pfsp['obsolete_pinned']}`"
        )
    if red_flags:
        lines.append(f"- **RED FLAGS:** `{' ; '.join(red_flags)}`")
    if warnings:
        lines.append(f"- **Warnings:** `{' ; '.join(warnings)}`")
    if plateau_detected:
        lines.append(f"- **Plateau Watch:** 2-block delta `{rolling_delta:+.1f}` Elo (`search_lift={search_lift:+.1f}` Elo)")
    if ab_rows:
        lines.extend(
            [
                "",
                "#### Live Plateau Decoding A/B Sweep (`arena:waffleopt`, 12g/variant)",
                "| Variant | W-D-L | Win% | Δ vs Base | Mean Len |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for r in ab_rows:
            lines.append(f"| `{r['name']}` | {r['w']}-{r['d']}-{r['l']} | {r['win_pct']:.1f}% | {r['delta_wr']:+.1f}% | {r['mean_len']:.1f}t |")

    return {
        "status": status_icon,
        "bottleneck": bottleneck,
        "plateau_detected": plateau_detected,
        "rolling_delta": rolling_delta,
        "search_lift": search_lift,
        "red_flags": red_flags,
        "warnings": warnings,
        "freeze": freeze,
        "policy_value": pv,
        "pfsp": pfsp,
        "ab_sweep": ab_rows,
        "meta": meta,
        "markdown": "\n".join(lines),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Gen 7.5 Live Flight Recorder, Bug Watchdog & Plateau A/B Sweeper.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tape", default="outputs/gen7_val_probe_tape.npz")
    ap.add_argument("--league-dir", default="")
    ap.add_argument("--history-json", default="")
    ap.add_argument("--summary-json", default="")
    ap.add_argument("--diag-md", default="")
    ap.add_argument("--arena-root", default=str(DEFAULT_ARENA_ROOT))
    ap.add_argument("--run-ab-on-plateau", action="store_true")
    ap.add_argument("--force-ab", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-md", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)

    history = json.loads(Path(args.history_json).read_text(encoding="utf-8")) if args.history_json and Path(args.history_json).is_file() else []
    summary = json.loads(Path(args.summary_json).read_text(encoding="utf-8")) if args.summary_json and Path(args.summary_json).is_file() else None
    diag_md = Path(args.diag_md).read_text(encoding="utf-8") if args.diag_md and Path(args.diag_md).is_file() else ""

    rep = run_gen7_flight_recorder(
        args.ckpt,
        tape_path=args.tape,
        league_dir=args.league_dir or None,
        history=history,
        summary=summary,
        diag_md=diag_md,
        arena_root=Path(args.arena_root),
        run_ab_on_plateau=bool(args.run_ab_on_plateau),
        force_ab=bool(args.force_ab),
        workers=int(args.workers),
    )
    print(rep["markdown"], flush=True)
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(rep["markdown"] + "\n", encoding="utf-8")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
