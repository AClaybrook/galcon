"""Automated tick-by-tick wave diagnostics, overfit detector, and bounded auto-steer controller for Gen 6 / 6.5.

Runs a fast parallel replay probe against key sparring anchors (e.g. ``arena:wafflenn``, ``arena:waffleopt``),
combines it with held-out ``eval_arena_elo.py`` reports and session history, detects concrete failure modes
(opening production holes, midgame passivity, 35k mini-eval overfit, 16p regression, stagnation), and computes
bounded next-wave dial adjustments on top of ``configs/colab_gen6_dials.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch

from galcon.gen6_model import GalconGen6Agent, extract_gen6_state, load_gen6_bundle
from galcon.gen6_train import DEFAULT_ARENA_ROOT, _load_sparring_bot, _mp_context_for_workers
from galcon.gen7_model import GalconGen7Agent, extract_gen7_state, is_gen7_checkpoint, load_gen7_bundle
from galcon.gen8_model import GalconGen8Agent, augment_gen8_batch, is_gen8_checkpoint, load_gen8_bundle
from galcon.sim import GalconSim, RedirOrder, SendOrder, generate_galcon_map

PROBE_TICKS: Tuple[int, ...] = (10, 20, 30, 40, 60, 80)


def _probe_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    arena_root = Path(task["arena_root"])
    use_gen8 = is_gen8_checkpoint(task["ckpt_path"])
    use_gen7 = (not use_gen8) and is_gen7_checkpoint(task["ckpt_path"])
    if use_gen8:
        agent: Any = GalconGen8Agent(task["ckpt_path"], device="cpu")
    elif use_gen7:
        agent = GalconGen7Agent(task["ckpt_path"], device="cpu")
    else:
        agent = GalconGen6Agent(task["ckpt_path"], device="cpu")
    opp_spec = str(task["opp_spec"])
    opp = _load_sparring_bot(opp_spec, arena_root)

    snaps: Dict[int, Dict[str, List[float]]] = {
        t: {"ship_d": [], "prod_d": [], "pl_d": [], "my_fl": [], "en_fl": [], "val": []}
        for t in PROBE_TICKS
    }
    my_stats = {"open": Counter(), "mid": Counter()}
    en_stats = {"open": Counter(), "mid": Counter()}
    wins = losses = draws = 0
    lens: List[int] = []

    for sd, seat in task["games"]:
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
        opp.reset()
        while not sim.done and sim.tick < sim.max_ticks:
            t = int(sim.tick)
            phase = "open" if t < 40 else "mid"
            o_me = agent.act(sim, seat)
            o_en = opp.act(sim, opp_seat)
            for st_d, ords in ((my_stats[phase], o_me), (en_stats[phase], o_en)):
                st_d["ticks"] += 1
                if not ords:
                    st_d["hold"] += 1
                else:
                    sends = [o for o in ords if isinstance(o, SendOrder)]
                    redirs = [o for o in ords if isinstance(o, RedirOrder)]
                    st_d["active"] += 1
                    st_d["sends"] += len(sends)
                    st_d["redirs"] += len(redirs)
                    st_d["pct_sum"] += sum(o.percent for o in sends)
                    st_d["pct_n"] += len(sends)

            if t in snaps:
                ms, es = sim.total_ships(seat), sim.total_ships(opp_seat)
                mp, ep = sim.total_production(seat), sim.total_production(opp_seat)
                mn = sum(1 for p in sim.planets.values() if p.owner == seat)
                en = sum(1 for p in sim.planets.values() if p.owner == opp_seat)
                mfl = sum(f.ships for f in sim.fleets.values() if f.owner == seat)
                efl = sum(f.ships for f in sim.fleets.values() if f.owner == opp_seat)
                mx, my = agent._get_mirror(sim, seat)
                net = agent.main_model
                if use_gen8:
                    enc8 = extract_gen7_state(sim, seat, mirror_x=mx, mirror_y=my)
                    p_cnt = len(enc8.planet_ids)
                    tn = enc8.tok.shape[0]
                    with torch.inference_mode():
                        tmask = torch.ones((1, tn), dtype=torch.bool)
                        pmask = torch.ones((1, p_cnt), dtype=torch.bool)
                        tok8, glob8, pair_feat = augment_gen8_batch(
                            torch.from_numpy(enc8.tok).unsqueeze(0),
                            torch.from_numpy(enc8.coords).unsqueeze(0),
                            torch.from_numpy(enc8.ftgt.astype(np.int64)).unsqueeze(0),
                            torch.from_numpy(enc8.glob).unsqueeze(0),
                            tmask,
                            pmask,
                            torch.from_numpy(enc8.raw_ships).unsqueeze(0),
                            torch.from_numpy(enc8.raw_x).unsqueeze(0),
                            torch.from_numpy(enc8.raw_y).unsqueeze(0),
                            torch.from_numpy(enc8.raw_p_rad).unsqueeze(0),
                            torch.from_numpy(enc8.raw_p_ships).unsqueeze(0),
                            torch.from_numpy(enc8.raw_p_own_sign).unsqueeze(0),
                            torch.tensor([float(enc8.map_diag)], dtype=torch.float32),
                            torch.tensor([float(enc8.fleet_speed)], dtype=torch.float32),
                        )
                        hc, he = net.encode(tok8, pair_feat, glob8, tmask)
                        vt = net.decode_value_only(hc, he, tmask)
                        val = float(vt[0].item())
                elif use_gen7:
                    enc7 = extract_gen7_state(sim, seat, mirror_x=mx, mirror_y=my)
                    with torch.inference_mode():
                        hc, he = net.encode(
                            torch.from_numpy(enc7.tok).unsqueeze(0),
                            torch.from_numpy(enc7.coords).unsqueeze(0),
                            torch.from_numpy(enc7.ftgt.astype(np.int64)).unsqueeze(0),
                            torch.from_numpy(enc7.glob).unsqueeze(0),
                            torch.ones((1, enc7.tok.shape[0]), dtype=torch.bool),
                        )
                        vt = net.decode_value_only(hc, he, torch.ones((1, enc7.tok.shape[0]), dtype=torch.bool))
                        val = float(vt[0].item())
                else:
                    enc = extract_gen6_state(sim, seat, mirror_x=mx, mirror_y=my)
                    # Evaluate probe WDL with main_model across all ticks (matches GalconGen6SearchAgent._value_model)
                    with torch.inference_mode():
                        h, ge = net.encode(
                            torch.from_numpy(enc.tok).unsqueeze(0),
                            torch.from_numpy(enc.coords).unsqueeze(0),
                            torch.from_numpy(enc.ftgt.astype(np.int64)).unsqueeze(0),
                            torch.from_numpy(enc.glob).unsqueeze(0),
                            torch.ones((1, enc.tok.shape[0]), dtype=torch.bool),
                        )
                        vt = net.decode_value_only(
                            h,
                            ge,
                            torch.ones((1, enc.tok.shape[0]), dtype=torch.bool),
                        )
                        val = float(vt[0].item())
                snaps[t]["ship_d"].append(float(ms - es))
                snaps[t]["prod_d"].append(float(mp - ep))
                snaps[t]["pl_d"].append(float(mn - en))
                snaps[t]["my_fl"].append(float(mfl))
                snaps[t]["en_fl"].append(float(efl))
                snaps[t]["val"].append(val)
            sim.step({seat: o_me, opp_seat: o_en})

        w = sim.winner()
        if w == seat:
            wins += 1
        elif w == 0:
            draws += 1
        else:
            losses += 1
        lens.append(int(sim.tick))

    return {
        "opp": opp_spec,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "lens": lens,
        "snaps": snaps,
        "my_stats": {ph: dict(c) for ph, c in my_stats.items()},
        "en_stats": {ph: dict(c) for ph, c in en_stats.items()},
    }


def run_tick_probe(
    ckpt_path: str | Path,
    *,
    opponents: Sequence[str] = ("arena:wafflenn", "arena:waffleopt"),
    probe_seeds: int = 8,
    seed_base: int = 40000,
    workers: int = 2,
    arena_root: Path = DEFAULT_ARENA_ROOT,
) -> Dict[str, Any]:
    """Run parallel tick-by-tick diagnostic probes against key reference opponents."""
    n_w = max(1, int(workers))
    tasks: List[Dict[str, Any]] = []
    for opp in opponents:
        games = [(seed_base + k, seat) for k in range(int(probe_seeds)) for seat in (1, 2)]
        chunks = [games[c::n_w] for c in range(n_w) if games[c::n_w]]
        for ch in chunks:
            tasks.append(
                {
                    "ckpt_path": str(ckpt_path),
                    "opp_spec": opp,
                    "games": ch,
                    "arena_root": str(arena_root),
                }
            )

    if n_w <= 1:
        parts = [_probe_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=_mp_context_for_workers()) as ex:
            parts = [f.result() for f in as_completed([ex.submit(_probe_worker, t) for t in tasks])]

    merged: Dict[str, Any] = {}
    for opp in opponents:
        opp_parts = [p for p in parts if p["opp"] == opp]
        wins = sum(p["wins"] for p in opp_parts)
        draws = sum(p["draws"] for p in opp_parts)
        losses = sum(p["losses"] for p in opp_parts)
        lens = [ln for p in opp_parts for ln in p["lens"]]
        tot_g = max(1, wins + draws + losses)

        my_acc = {"open": Counter(), "mid": Counter()}
        en_acc = {"open": Counter(), "mid": Counter()}
        for p in opp_parts:
            for ph in ("open", "mid"):
                my_acc[ph].update(p["my_stats"][ph])
                en_acc[ph].update(p["en_stats"][ph])

        def _fmt_phase(c: Counter) -> Dict[str, float]:
            tk = max(1, c["ticks"])
            return {
                "hold_pct": round(100.0 * c["hold"] / tk, 1),
                "snd_per_t": round(c["sends"] / tk, 2),
                "rdr_per_t": round(c["redirs"] / tk, 2),
                "avg_pct": round(c["pct_sum"] / max(1, c["pct_n"]), 1),
            }

        ticks_out: Dict[str, Dict[str, float]] = {}
        for t in PROBE_TICKS:
            sd = [x for p in opp_parts for x in p["snaps"][t]["ship_d"]]
            pd = [x for p in opp_parts for x in p["snaps"][t]["prod_d"]]
            pld = [x for p in opp_parts for x in p["snaps"][t]["pl_d"]]
            mfl = [x for p in opp_parts for x in p["snaps"][t]["my_fl"]]
            efl = [x for p in opp_parts for x in p["snaps"][t]["en_fl"]]
            vv = [x for p in opp_parts for x in p["snaps"][t]["val"]]
            if sd:
                ticks_out[str(t)] = {
                    "n": len(sd),
                    "ship_d": round(float(np.mean(sd)), 1),
                    "prod_d": round(float(np.mean(pd)), 1),
                    "pl_d": round(float(np.mean(pld)), 2),
                    "my_fl": round(float(np.mean(mfl)), 1),
                    "en_fl": round(float(np.mean(efl)), 1),
                    "our_val": round(float(np.mean(vv)), 3),
                }

        merged[opp] = {
            "w": wins,
            "d": draws,
            "l": losses,
            "win_pct": round(100.0 * (wins + 0.5 * draws) / tot_g, 1),
            "mean_len": round(float(np.mean(lens)) if lens else 0.0, 1),
            "ours": {ph: _fmt_phase(my_acc[ph]) for ph in ("open", "mid")},
            "opp": {ph: _fmt_phase(en_acc[ph]) for ph in ("open", "mid")},
            "ticks": ticks_out,
        }
    return merged


def resolve_wave_eval_seed_base(ppo_cfg: Dict[str, Any], wave_v: int) -> int:
    """Resolve wave eval_seed_base across 40 disjoint rotated blocks [base+100..base+4000] when rotation is enabled."""
    base_sb = int(ppo_cfg.get("eval_seed_base", 35000))
    if not bool(ppo_cfg.get("rotate_eval_seeds", False)):
        return base_sb
    stride = max(50, int(ppo_cfg.get("eval_seed_stride", 100)))
    slots = max(1, int(ppo_cfg.get("eval_seed_slots", 40)))
    # Start at base_sb + stride so poisoned base_sb (e.g. 35000 memorized by v21..v31) is excluded from rotation
    return base_sb + stride * (1 + (int(wave_v) % slots))


def evaluate_wave_gate(
    summary: Dict[str, float],
    gate_cfg: Dict[str, Any],
    *,
    main_pure_base: float,
    main_search_base: float,
    work_pure_avg: float,
    work_search_avg: float,
    pr_gate_pure: float,
    pr_gate_search: float,
    opening_hole: bool = False,
) -> Dict[str, Any]:
    """Evaluate working-champion advancement and Draft PR promotion with main-anchored cross-metric floors."""
    pure = float(summary.get("pure_26r_avg", 0.0))
    search = float(summary.get("search_26r_avg", 0.0))
    nr = float(summary.get("pure_26nr_40k", 0.0))
    s16 = float(summary.get("pure_16r_40k", 0.0))

    guard_ok = (
        nr >= float(gate_cfg.get("min_noredir_elo", 1530.0))
        and s16 >= float(gate_cfg.get("min_s16_elo", 1180.0))
    )
    require_no_hole = bool(gate_cfg.get("require_no_opening_hole", True))
    pr_health_ok = guard_ok and ((not opening_hole) if require_no_hole else True)

    work_pure_ok = pure > work_pure_avg + float(gate_cfg.get("work_pure_margin", 2.0))
    work_search_ok = (
        search > work_search_avg + float(gate_cfg.get("work_search_margin", 4.0))
        and pure >= main_pure_base - float(gate_cfg.get("work_search_pure_tol", 10.0))
    )
    work_improved = guard_ok and (work_pure_ok or work_search_ok)

    pr_pure_ok = (
        pure > pr_gate_pure + float(gate_cfg.get("pr_pure_margin", 3.0))
        and search >= main_search_base - float(gate_cfg.get("pr_pure_search_tol", 20.0))
    )
    pr_search_ok = (
        search > pr_gate_search + float(gate_cfg.get("pr_search_margin", 5.0))
        and pure >= main_pure_base - float(gate_cfg.get("pr_search_pure_tol", 8.0))
    )
    beats_main = pr_health_ok and (pr_pure_ok or pr_search_ok)

    return {
        "guard_ok": bool(guard_ok),
        "pr_health_ok": bool(pr_health_ok),
        "work_improved": bool(work_improved),
        "beats_main": bool(beats_main),
        "work_pure_ok": bool(work_pure_ok),
        "work_search_ok": bool(work_search_ok),
        "pr_pure_ok": bool(pr_pure_ok),
        "pr_search_ok": bool(pr_search_ok),
    }


def analyze_and_steer(
    base_dials: Dict[str, Any],
    *,
    probe: Dict[str, Any],
    summary: Dict[str, float],
    reports: Dict[str, Any],
    history: Sequence[Dict[str, Any]],
    ckpt_meta: Optional[Dict[str, Any]] = None,
    current_promoted: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute diagnostic flags and bounded next-wave dial adjustments."""
    dials = copy.deepcopy(base_dials)
    flags: Dict[str, Any] = {}
    reasons: List[str] = []

    # 1. Seed variance / overfit check (40k vs 50k gap and 35k greedy_eval vs held-out trend)
    pure_40 = float(summary.get("pure_26r_40k", 0.0))
    pure_50 = float(summary.get("pure_26r_50k", 0.0))
    pure_avg = float(summary.get("pure_26r_avg", 0.5 * (pure_40 + pure_50)))
    search_40 = float(summary.get("search_26r_40k", 0.0))
    search_50 = float(summary.get("search_26r_50k", 0.0))
    s16_elo = float(summary.get("pure_16r_40k", 1190.0))
    flags["pure_seed_gap"] = round(abs(pure_40 - pure_50), 1)
    flags["search_seed_gap"] = round(abs(search_40 - search_50), 1)

    cur_greedy = float((ckpt_meta or {}).get("best_greedy_eval", (ckpt_meta or {}).get("greedy_eval", 0.0)))
    init_greedy_raw = (ckpt_meta or {}).get("init_greedy_eval", None)
    init_greedy = float(init_greedy_raw) if init_greedy_raw is not None else None
    rotate_eval = bool(dials.get("ppo", {}).get("rotate_eval_seeds", False))

    prev_greedy = 0.0
    base_pure = pure_avg
    if current_promoted is True:
        stagnation = 0
    else:
        stagnation = 1 if current_promoted is False else 0
        for row in reversed(list(history)):
            if row.get("promoted"):
                break
            stagnation += 1
    if history:
        # Compare held-out pure against the actual last promoted working champion (fallback to last row)
        base_row = next((r for r in reversed(list(history)) if r.get("promoted")), history[-1])
        prev_greedy = float(base_row.get("greedy_eval", 0.0))
        base_pure = float(base_row.get("pure_26r_avg", pure_avg))

    if init_greedy is not None and init_greedy > 0.0 and cur_greedy > 0.0:
        # Same-seed within-wave check: valid regardless of eval_seed_base rotation across waves
        eval_overfit = ((cur_greedy - init_greedy) >= 0.04) and ((pure_avg - base_pure) <= -5.0)
    elif (not rotate_eval) and cur_greedy > 0.0 and prev_greedy > 0.0:
        # Legacy cross-wave check when fixed eval_seed_base is used and init_greedy_eval is absent
        eval_overfit = ((cur_greedy - prev_greedy) >= 0.02) and ((pure_avg - base_pure) <= -5.0)
    else:
        eval_overfit = False
    flags["eval_overfit"] = bool(eval_overfit)
    flags["stagnation_waves"] = int(stagnation)
    flags["s16_dip"] = bool(s16_elo < 1180.0)

    # 2. Opening & midgame tempo diagnostics from tick probe
    wn = probe.get("arena:wafflenn", {})
    wo = probe.get("arena:waffleopt", {})
    wn_t40_prod = float(wn.get("ticks", {}).get("40", {}).get("prod_d", 0.0))
    wo_t30_prod = float(wo.get("ticks", {}).get("30", {}).get("prod_d", 0.0))
    wn_mid_rdr = float(wn.get("ours", {}).get("mid", {}).get("rdr_per_t", 1.0))
    wn_open_hold = float(wn.get("ours", {}).get("open", {}).get("hold_pct", 0.0))
    opening_hole = (wn_t40_prod < -100.0) or (wo_t30_prod < -40.0)
    midgame_passive = (wn_mid_rdr < 0.35) and bool(wn)
    flags["opening_hole"] = bool(opening_hole)
    flags["wn_t40_prod_d"] = wn_t40_prod
    flags["wo_t30_prod_d"] = wo_t30_prod
    flags["wn_open_hold_pct"] = wn_open_hold
    flags["wn_mid_rdr_per_t"] = wn_mid_rdr
    flags["midgame_passive"] = bool(midgame_passive)

    # 3. Aggregate held-out H2H win rates across pure_26r_40k + pure_26r_50k
    h2h_totals: Dict[str, List[int]] = {}
    for key in ("pure_26r_40k", "pure_26r_50k"):
        rep = reports.get(key, {})
        for r in rep.get("results", []):
            acc = h2h_totals.setdefault(str(r["opponent"]), [0, 0, 0])
            acc[0] += int(r.get("w", 0))
            acc[1] += int(r.get("d", 0))
            acc[2] += int(r.get("l", 0))
    h2h_wr = {
        k: round(100.0 * (v[0] + 0.5 * v[1]) / max(1, v[0] + v[1] + v[2]), 1)
        for k, v in h2h_totals.items()
    }
    flags["h2h_wr_pct"] = h2h_wr

    # 4. Bounded Auto-Steering Rules (applied on top of remote base_dials when auto_steer=True)
    if bool(dials.get("auto_steer", True)):
        ppo = dials.setdefault("ppo", {})
        ei = dials.setdefault("ei", {})

        # Rule A: Opening production deficit -> ensure opening net gets active RL + early-search EI updates
        if opening_hole:
            old_ols = float(ppo.get("open_lr_scale", 0.0))
            new_ols = min(0.50, max(old_ols, 0.35))
            ppo["open_lr_scale"] = round(new_ols, 3)
            ppo["open_lr_scale_even_only"] = False
            old_oe = int(ei.get("open_epochs", 0))
            if old_oe < 1:
                ei["open_epochs"] = 1
            cur_st = float(ei.get("oracle_search_start_t", 2.0))
            if wn_t40_prod < -120.0 and cur_st > 2.0:
                ei["oracle_search_start_t"] = 2.0
            elif wn_t40_prod < -160.0 and cur_st > 0.0 and stagnation >= 2:
                ei["oracle_search_start_t"] = 0.0
            reasons.append(
                f"opening_hole (wn t40 prod_d={wn_t40_prod:+.0f}, wo t30={wo_t30_prod:+.0f}): "
                f"set open_lr_scale={ppo['open_lr_scale']:.2f}, ei.open_epochs={ei['open_epochs']}, "
                f"ei.search_t={ei.get('oracle_search_start_t', 2.0):.1f}"
            )

        # Rule B: standard16 dip -> boost BOTH ppo.s16_frac and ei.s16_frac
        if flags["s16_dip"]:
            ppo["s16_frac"] = round(min(0.28, max(float(ppo.get("s16_frac", 0.18)), 0.28)), 2)
            ei["s16_frac"] = round(min(0.26, max(float(ei.get("s16_frac", 0.15)), 0.25)), 2)
            reasons.append(f"s16_dip ({s16_elo:.1f} < 1180): raised ppo.s16_frac={ppo['s16_frac']}, ei.s16_frac={ei['s16_frac']}")

        # Rule C: mini-eval overfit -> tighten KL/LR (and gently relax KL back toward 0.20 after clean promotions)
        if eval_overfit:
            ppo["kl_coef"] = round(min(0.35, float(ppo.get("kl_coef", 0.15)) + 0.05), 3)
            ppo["lr"] = round(max(1.0e-5, float(ppo.get("lr", 2.0e-5)) * 0.85), 7)
            g_ref = init_greedy if (init_greedy is not None and init_greedy > 0.0) else prev_greedy
            if not rotate_eval:
                cur_sb = int(ppo.get("eval_seed_base", 35000))
                next_sb = 35000 + ((cur_sb - 35000 + 1000) % 3000)
                ppo["eval_seed_base"] = next_sb
                sb_note = f"rotated eval_seed_base={next_sb}, "
            else:
                sb_note = ""
            reasons.append(
                f"eval_overfit (greedy {g_ref*100:.1f}%->{cur_greedy*100:.1f}% while pure {base_pure:.1f}->{pure_avg:.1f}): "
                f"{sb_note}kl_coef={ppo['kl_coef']}, lr={ppo['lr']:.2e}"
            )
        elif stagnation == 0 and float(ppo.get("kl_coef", 0.15)) > 0.20:
            old_kl = float(ppo["kl_coef"])
            ppo["kl_coef"] = round(max(0.20, old_kl - 0.03), 3)
            reasons.append(f"post_promotion_kl_relax: decayed kl_coef {old_kl:.2f}->{ppo['kl_coef']:.2f}")

        # Rule D: Dynamic opponent mix tuned to real held-out H2H win rates
        if h2h_wr:
            wn_wr = h2h_wr.get("wafflenn", 0.0)
            wopt_wr = h2h_wr.get("waffleopt", 50.0)
            waf_wr = h2h_wr.get("waffle", 50.0)
            pool: List[str] = []
            # Always keep waffleopt/waffle anchors proportional to remaining losses
            pool.extend(["waffleopt"] * (3 if wopt_wr < 50.0 else 2))
            pool.extend(["waffle"] * (2 if waf_wr < 65.0 else 1))
            pool.append("sparkyn")
            pool.append("counter")
            pool.append("hivemind")
            # Scale wafflenn weight cleanly as win rate climbs (1 slot if opening_hole or pure>=1645, 2 at >=12%, 3 at >=25%)
            wn_slots = 3 if wn_wr >= 25.0 else (2 if wn_wr >= 12.0 else (1 if (pure_avg >= 1645.0 or opening_hole) else 0))
            if wn_slots > 0:
                pool.extend(["wafflenn"] * wn_slots)
            new_opps = ",".join(pool)
            if new_opps != ppo.get("opponents"):
                ppo["opponents"] = new_opps
                reasons.append(f"dynamic_opponents (wn={wn_wr:.0f}%, wopt={wopt_wr:.0f}%, waf={waf_wr:.0f}%): {new_opps}")

        # Rule E: Bounded stagnation exploration nudge (cap 0.64, never override ei.every_n_waves) + post-promotion cooldown
        cur_temp = float(ppo.get("temperature", 0.58))
        if stagnation >= 2:
            new_temp = round(min(0.64, cur_temp + 0.03), 3)
            if new_temp > cur_temp:
                ppo["temperature"] = new_temp
                reasons.append(f"stagnation ({stagnation} flat waves): nudged temperature={ppo['temperature']}")
            else:
                reasons.append(f"stagnation ({stagnation} flat waves): temperature already at cap {cur_temp:.2f}")
        elif stagnation == 0 and cur_temp > 0.58:
            ppo["temperature"] = round(max(0.58, cur_temp - 0.03), 3)
            reasons.append(f"post_promotion_cooldown: decayed temperature {cur_temp:.2f}->{ppo['temperature']:.2f}")

        if not reasons:
            reasons.append("healthy progression — keeping remote base dials unchanged")
    else:
        reasons.append("auto_steer=false — strictly using remote configs/colab_gen6_dials.json")

    return {
        "flags": flags,
        "reasons": reasons,
        "next_dials": dials,
    }


def _fmt_dials_line(label: str, d: Dict[str, Any]) -> str:
    ppo = d.get("ppo", {})
    ei = d.get("ei", {})
    return (
        f"**{label}:** `lr={ppo.get('lr')}`, `open_lr_scale={ppo.get('open_lr_scale')}`, "
        f"`kl_coef={ppo.get('kl_coef')}`, `temp={ppo.get('temperature')}`, `s16_frac={ppo.get('s16_frac')}`, "
        f"`eval_seed={ppo.get('eval_seed_base')}`, `ei_open_ep={ei.get('open_epochs')}`, "
        f"`ei_search_t={ei.get('oracle_search_start_t')}`, `opps={ppo.get('opponents')}`"
    )


def format_diagnostics_markdown(
    tag: str,
    probe: Dict[str, Any],
    steer: Dict[str, Any],
    active_dials: Dict[str, Any],
    *,
    show_dials: bool = True,
) -> str:
    """Format a compact diagnostic scorecard for Colab stdout, telemetry, and Draft PR descriptions."""
    flags = steer["flags"]
    lines: List[str] = [
        f"### Wave `{tag}` Automated Diagnostics & Self-Steering",
        "",
        (
            f"- **Health flags:** `opening_hole={flags['opening_hole']}` "
            f"(`wn t40 prod_d={flags['wn_t40_prod_d']:+.0f}`, `wo t30={flags['wo_t30_prod_d']:+.0f}`), "
            f"`midgame_passive={flags['midgame_passive']}` (`wn mid rdr/t={flags['wn_mid_rdr_per_t']:.2f}`), "
            f"`eval_overfit={flags['eval_overfit']}`, `s16_dip={flags['s16_dip']}`, "
            f"`seed_gap(pure/search)={flags['pure_seed_gap']:.1f}/{flags['search_seed_gap']:.1f}`, "
            f"`stagnation={flags['stagnation_waves']}`"
        ),
    ]
    if show_dials:
        lines.append("- **Auto-steer decisions:** " + " ; ".join(steer["reasons"]))
    lines.extend(
        [
            "",
            "| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |",
            "|---|---:|---|---|---:|---:|---:|",
        ]
    )
    for opp, d in probe.items():
        op_o = d["ours"]["open"]
        op_m = d["ours"]["mid"]
        en_o = d["opp"]["open"]
        en_m = d["opp"]["mid"]
        t20 = d["ticks"].get("20", {})
        t40 = d["ticks"].get("40", {})
        t80 = d["ticks"].get("80", {})
        lines.append(
            f"| `{opp}` | {d['w']}-{d['d']}-{d['l']} ({d['mean_len']:.0f}t) | "
            f"{op_o['hold_pct']:.0f}%/{op_o['snd_per_t']:.2f}/{op_o['rdr_per_t']:.2f} "
            f"(opp {en_o['hold_pct']:.0f}%/{en_o['snd_per_t']:.2f}/{en_o['rdr_per_t']:.2f}) | "
            f"{op_m['hold_pct']:.0f}%/{op_m['snd_per_t']:.2f}/{op_m['rdr_per_t']:.2f} "
            f"(opp {en_m['hold_pct']:.0f}%/{en_m['snd_per_t']:.2f}/{en_m['rdr_per_t']:.2f}) | "
            f"{t20.get('prod_d', 0.0):+.0f} | {t40.get('prod_d', 0.0):+.0f} (`{t40.get('our_val', 0.0):+.2f}`) | "
            f"{t80.get('prod_d', 0.0):+.0f} |"
        )

    if show_dials:
        lines.append("")
        lines.append(_fmt_dials_line("Active dials used this wave", active_dials))
        next_d = steer.get("next_dials", active_dials)
        if next_d != active_dials:
            lines.append(_fmt_dials_line("Steered dials for next wave", next_d))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run tick-by-tick wave diagnostics & bounded auto-steer.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="wave")
    ap.add_argument("--dials", default="configs/colab_gen6_dials.json")
    ap.add_argument("--reports-json", default="", help="Optional JSON file containing {summary, reports}.")
    ap.add_argument("--history-json", default="", help="Optional overnight_history.json path.")
    ap.add_argument("--current-promoted", choices=("yes", "no", "unknown"), default="unknown")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--probe-seeds", type=int, default=0, help="Override probe_seeds from dials.")
    ap.add_argument("--arena-root", default=str(DEFAULT_ARENA_ROOT))
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args(argv)

    base_dials = json.loads(Path(args.dials).read_text()) if Path(args.dials).is_file() else {}
    diag_cfg = base_dials.get("diagnostics", {})
    probe_seeds = int(args.probe_seeds) if int(args.probe_seeds) > 0 else int(diag_cfg.get("probe_seeds", 8))
    probe_opps = list(diag_cfg.get("probe_opponents", ["arena:wafflenn", "arena:waffleopt"]))

    use_gen8 = is_gen8_checkpoint(args.ckpt)
    use_gen7 = (not use_gen8) and is_gen7_checkpoint(args.ckpt)
    if use_gen8:
        _, ckpt_meta = load_gen8_bundle(args.ckpt, device="cpu")
    elif use_gen7:
        _, _, _, _, ckpt_meta = load_gen7_bundle(args.ckpt, device="cpu")
    else:
        _, _, _, _, ckpt_meta = load_gen6_bundle(args.ckpt, device="cpu")
    rep_blob = json.loads(Path(args.reports_json).read_text()) if args.reports_json and Path(args.reports_json).is_file() else {}
    summary = rep_blob.get("summary", {})
    reports = rep_blob.get("reports", {})
    history = json.loads(Path(args.history_json).read_text()) if args.history_json and Path(args.history_json).is_file() else []
    cur_prom: Optional[bool] = True if args.current_promoted == "yes" else (False if args.current_promoted == "no" else None)

    probe = run_tick_probe(
        args.ckpt,
        opponents=probe_opps,
        probe_seeds=probe_seeds,
        workers=args.workers,
        arena_root=Path(args.arena_root),
    )
    steer = analyze_and_steer(
        base_dials,
        probe=probe,
        summary=summary,
        reports=reports,
        history=history,
        ckpt_meta=ckpt_meta,
        current_promoted=cur_prom,
    )
    md = format_diagnostics_markdown(args.tag, probe, steer, base_dials, show_dials=not (use_gen7 or use_gen8))
    print(md, flush=True)

    payload = {
        "tag": args.tag,
        "ckpt": str(args.ckpt),
        "probe": probe,
        "flags": steer["flags"],
        "reasons": steer["reasons"],
        "next_dials": steer["next_dials"],
    }
    if args.out_json:
        p_j = Path(args.out_json)
        p_j.parent.mkdir(parents=True, exist_ok=True)
        p_j.write_text(json.dumps(payload, indent=2))
    if args.out_md:
        p_m = Path(args.out_md)
        p_m.parent.mkdir(parents=True, exist_ok=True)
        p_m.write_text(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
