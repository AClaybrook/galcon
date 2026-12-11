"""Evaluate any AClaybrook/galcon bot or checkpoint on esparano/galcon-bot-arena calibrated Elo ladders.

Examples:
    python3 scripts/eval_arena_elo.py --bot w30_pure_std --arena standard26 --seeds 8 --workers 2
    python3 scripts/eval_arena_elo.py --bot w30_pure --arena standard26 --no-redirect --seeds 6 --workers 2
    python3 scripts/eval_arena_elo.py --bot w31_search --arena standard16 --seeds 6 --workers 2
    python3 scripts/eval_arena_elo.py --bot transformer --checkpoint checkpoints/my_model.pt --arena standard26
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARENA_ROOT = REPO_ROOT / "external" / "galcon-bot-arena"

ARENA_CONFIGS: Dict[str, Dict[str, Any]] = {
    "standard26": {
        "num_planets": 26,
        "width": 618.0,
        "height": 412.0,
        "symmetric": True,
        "max_ticks": 240,
        "neutral_ships_max": 45,
        "ladder_redir": "ladders/g2_618x412_26p_sym_ns0-45_np15-100_t240_redir.json",
        "ladder_noredir": "ladders/g2_618x412_26p_sym_ns0-45_np15-100_t240_noredir.json",
        "default_opps_redir": ["wafflenn_av1_s5", "wafflenn_im7", "wafflenn_im5", "wafflenn_expand1", "wafflenn", "wafflenn_main", "waffleopt", "waffle"],
        "default_opps_noredir": ["wafflenn", "sparkyn", "wafflenn_main", "waffleopt", "waffle", "sparky", "counter"],
    },
    "standard20": {
        "num_planets": 20,
        "width": 542.0,
        "height": 361.0,
        "symmetric": True,
        "max_ticks": 240,
        "neutral_ships_max": 35,
        "ladder_redir": "ladders/g2_542x361_20p_sym_ns0-35_np15-100_t240_redir.json",
        "ladder_noredir": "ladders/g2_542x361_20p_sym_ns0-35_np15-100_t240_noredir.json",
        "default_opps_redir": ["wafflenn_av1_s5", "wafflenn_im7", "wafflenn_im5", "wafflenn_expand1", "wafflenn", "hivemind", "waffleopt", "waffle"],
        "default_opps_noredir": ["wafflenn", "hivemind", "waffleopt", "waffle", "sparkyn", "sparky", "counter"],
    },
    "standard16": {
        "num_planets": 16,
        "width": 480.0,
        "height": 320.0,
        "symmetric": True,
        "max_ticks": 240,
        "neutral_ships_max": 45,
        "ladder_redir": "ladders/g2_480x320_16p_sym_ns0-45_np15-100_t240_redir.json",
        "ladder_noredir": "ladders/g2_480x320_16p_sym_ns0-45_np15-100_t240_noredir.json",
        "default_opps_redir": ["wafflenn_av1_s5", "wafflenn_im7", "wafflenn_im5", "wafflenn", "wafflenn_main", "hivemind", "waffleopt", "waffle"],
        "default_opps_noredir": ["hivemind", "wafflenn", "sparkyn", "waffle", "waffleopt", "wafflenn_main", "sparky", "counter"],
    },
}


def _ensure_paths(arena_root: Path) -> None:
    for p in (str(REPO_ROOT), str(arena_root)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _arena_sim_to_ours(asim: Any) -> Any:
    import galcon.sim as our_sim

    planets = [
        our_sim.Planet(p.id, p.owner, float(p.ships), float(p.x), float(p.y), float(p.production), float(p.radius))
        for p in asim.planets.values()
    ]
    fleets = [
        our_sim.Fleet(
            id=f.id,
            owner=f.owner,
            ships=float(f.ships),
            x=float(f.x),
            y=float(f.y),
            source=f.source,
            target=f.target,
            radius=float(f.radius),
            num_units=int(f.num_units),
            units=[list(u) for u in f.units] if f.units is not None else None,
            unit_headings=[list(h) for h in f.unit_headings] if f.unit_headings is not None else None,
        )
        for f in asim.fleets.values()
    ]
    s = our_sim.GalconSim(
        planets,
        fleets,
        width=float(asim.width),
        height=float(asim.height),
        fleet_speed=float(asim.fleet_speed),
        tick_dt=float(asim.tick_dt),
        max_ticks=int(asim.max_ticks),
        tick=int(asim.tick),
        next_fleet_id=int(asim.next_fleet_id),
        allow_redirect=bool(asim.allow_redirect),
        physics_substeps=int(asim.physics_substeps),
        use_cpp=True,
    )
    s.done = bool(asim.done)
    s._winner = int(asim.winner())
    return s


def _our_orders_to_arena(orders: Sequence[Any], arena_sim_mod: Any) -> List[Any]:
    import galcon.sim as our_sim

    out: List[Any] = []
    for o in orders:
        if isinstance(o, our_sim.SendOrder):
            out.append(arena_sim_mod.SendOrder(src_id=int(o.src_id), dst_id=int(o.dst_id), percent=int(o.percent)))
        elif isinstance(o, our_sim.RedirOrder):
            out.append(arena_sim_mod.RedirOrder(fleet_id=int(o.fleet_id), dst_id=int(o.dst_id)))
    return out


_WORKER_CACHE: Dict[Tuple[str, Optional[str], str], Any] = {}


def _run_opponent_pair(task: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    arena_root = Path(task["arena_root"])
    _ensure_paths(arena_root)

    import galcon_bot_arena.sim as arena_sim
    from galcon_bot_arena.bots import make_bot as make_arena_bot
    from galcon.gbots_client import load_bot as load_our_bot

    bot_kind = str(task["bot"])
    checkpoint = task.get("checkpoint")
    opp_name = str(task["opponent"])

    cand_key = ("cand", checkpoint, bot_kind)
    if cand_key not in _WORKER_CACHE:
        _WORKER_CACHE[cand_key] = load_our_bot(bot_kind, checkpoint=checkpoint)
    cand_fn = _WORKER_CACHE[cand_key]

    opp_key = ("opp", None, opp_name)
    if opp_key not in _WORKER_CACHE:
        _WORKER_CACHE[opp_key] = make_arena_bot(opp_name)
    opp_bot = _WORKER_CACHE[opp_key]

    num_planets = int(task["num_planets"])
    width = float(task["width"])
    height = float(task["height"])
    symmetric = bool(task["symmetric"])
    max_ticks = int(task["max_ticks"])
    neutral_ships_max = int(task.get("neutral_ships_max", 45))
    allow_redirect = bool(task["allow_redirect"])
    seeds = [int(s) for s in task["seeds"]]

    w = d = l = 0
    ticks_sum = 0
    sends_a = redirs_a = sends_b = redirs_b = 0
    t_a_ms = t_b_ms = 0.0
    n_ticks = 0

    for seed in seeds:
        p_raw = arena_sim.generate_galcon_map(
            seed=seed,
            num_planets=num_planets,
            width=width,
            height=height,
            symmetric=symmetric,
            home_ships=100.0,
            home_prod=100.0,
            neutral_ships_min=0,
            neutral_ships_max=neutral_ships_max,
            neutral_prod_min=15,
            neutral_prod_max=100,
        )
        for swap in (False, True):
            if hasattr(opp_bot, "reset"):
                opp_bot.reset()
            sim = arena_sim.GalconSim(
                [arena_sim.Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in p_raw],
                [],
                width=width,
                height=height,
                fleet_speed=40.0,
                tick_dt=0.25,
                max_ticks=max_ticks,
                allow_redirect=allow_redirect,
                use_cpp=True,
            )
            while not sim.done and sim.tick < sim.max_ticks:
                if swap:
                    t0 = time.perf_counter()
                    o1 = opp_bot.act(sim, 1)
                    t_b_ms += (time.perf_counter() - t0) * 1000.0
                    t1 = time.perf_counter()
                    o2 = _our_orders_to_arena(cand_fn(_arena_sim_to_ours(sim), 2), arena_sim)
                    t_a_ms += (time.perf_counter() - t1) * 1000.0
                    sends_b += sum(1 for o in o1 if isinstance(o, arena_sim.SendOrder))
                    redirs_b += sum(1 for o in o1 if isinstance(o, arena_sim.RedirOrder))
                    sends_a += sum(1 for o in o2 if isinstance(o, arena_sim.SendOrder))
                    redirs_a += sum(1 for o in o2 if isinstance(o, arena_sim.RedirOrder))
                else:
                    t0 = time.perf_counter()
                    o1 = _our_orders_to_arena(cand_fn(_arena_sim_to_ours(sim), 1), arena_sim)
                    t_a_ms += (time.perf_counter() - t0) * 1000.0
                    t1 = time.perf_counter()
                    o2 = opp_bot.act(sim, 2)
                    t_b_ms += (time.perf_counter() - t1) * 1000.0
                    sends_a += sum(1 for o in o1 if isinstance(o, arena_sim.SendOrder))
                    redirs_a += sum(1 for o in o1 if isinstance(o, arena_sim.RedirOrder))
                    sends_b += sum(1 for o in o2 if isinstance(o, arena_sim.SendOrder))
                    redirs_b += sum(1 for o in o2 if isinstance(o, arena_sim.RedirOrder))
                n_ticks += 1
                sim.step({1: o1, 2: o2})
            win = sim.winner()
            ticks_sum += sim.tick
            cand_seat = 2 if swap else 1
            if win == cand_seat:
                w += 1
            elif win == 0:
                d += 1
            else:
                l += 1

    games = w + d + l
    return {
        "opponent": opp_name,
        "w": w,
        "d": d,
        "l": l,
        "games": games,
        "_ticks_sum": ticks_sum,
        "_t_a_ms": t_a_ms,
        "_t_b_ms": t_b_ms,
        "_n_ticks": n_ticks,
        "_sends_a": sends_a,
        "_redirs_a": redirs_a,
        "_sends_b": sends_b,
        "_redirs_b": redirs_b,
        "score_pct": round((w + 0.5 * d) / max(1, games) * 100.0, 1),
        "avg_ticks": round(ticks_sum / max(1, games), 1),
        "ms_cand": round(t_a_ms / max(1, n_ticks), 2),
        "ms_opp": round(t_b_ms / max(1, n_ticks), 2),
        "sends_cand_pg": round(sends_a / max(1, games), 1),
        "redirs_cand_pg": round(redirs_a / max(1, games), 1),
        "sends_opp_pg": round(sends_b / max(1, games), 1),
        "redirs_opp_pg": round(redirs_b / max(1, games), 1),
    }


def _merge_opponent_shards(opp_name: str, shards: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    w = sum(int(s["w"]) for s in shards)
    d = sum(int(s["d"]) for s in shards)
    l = sum(int(s["l"]) for s in shards)
    games = w + d + l
    ticks_sum = sum(int(s["_ticks_sum"]) for s in shards)
    t_a_ms = sum(float(s["_t_a_ms"]) for s in shards)
    t_b_ms = sum(float(s["_t_b_ms"]) for s in shards)
    n_ticks = sum(int(s["_n_ticks"]) for s in shards)
    sends_a = sum(int(s["_sends_a"]) for s in shards)
    redirs_a = sum(int(s["_redirs_a"]) for s in shards)
    sends_b = sum(int(s["_sends_b"]) for s in shards)
    redirs_b = sum(int(s["_redirs_b"]) for s in shards)
    return {
        "opponent": opp_name,
        "w": w,
        "d": d,
        "l": l,
        "games": games,
        "score_pct": round((w + 0.5 * d) / max(1, games) * 100.0, 1),
        "avg_ticks": round(ticks_sum / max(1, games), 1),
        "ms_cand": round(t_a_ms / max(1, n_ticks), 2),
        "ms_opp": round(t_b_ms / max(1, n_ticks), 2),
        "sends_cand_pg": round(sends_a / max(1, games), 1),
        "redirs_cand_pg": round(redirs_a / max(1, games), 1),
        "sends_opp_pg": round(sends_b / max(1, games), 1),
        "redirs_opp_pg": round(redirs_b / max(1, games), 1),
    }


def _map_ladder_player_id(ladder: Any, opp_name: str, allow_redirect: bool) -> Optional[str]:
    if opp_name == "hivemind":
        cand = "hivemind_v1.0.13" if allow_redirect else "hivemind_v1.0.8-nr"
        return cand if cand in ladder.players else None
    pid = f"bot:{opp_name}"
    return pid if pid in ladder.players else None


def evaluate_bot_on_arena(
    *,
    bot: str,
    arena: str = "standard26",
    checkpoint: Optional[str] = None,
    label: Optional[str] = None,
    opponents: Optional[Sequence[str]] = None,
    seeds: int = 8,
    seed_base: int = 30000,
    allow_redirect: bool = True,
    workers: int = 2,
    arena_root: Path = DEFAULT_ARENA_ROOT,
) -> Dict[str, Any]:
    if arena not in ARENA_CONFIGS:
        raise ValueError(f"Unknown arena {arena!r}; expected one of {sorted(ARENA_CONFIGS)}")
    if not arena_root.is_dir():
        raise FileNotFoundError(
            f"galcon-bot-arena not found at {arena_root}. Clone https://github.com/esparano/galcon-bot-arena there or pass --arena-root."
        )
    _ensure_paths(arena_root)
    from galcon_bot_arena.elo import EloLadder, MatchRecord

    cfg = ARENA_CONFIGS[arena]
    ladder_rel = cfg["ladder_redir"] if allow_redirect else cfg["ladder_noredir"]
    ladder_path = arena_root / ladder_rel
    if not ladder_path.is_file():
        mode = "redirect" if allow_redirect else "no-redirect"
        raise FileNotFoundError(f"No {mode} ladder for arena preset {arena!r}: {ladder_path} does not exist.")
    raw = json.loads(ladder_path.read_text(encoding="utf-8"))
    ladder = EloLadder.from_dict(raw["ladder"])

    if opponents:
        opp_list = list(opponents)
    else:
        raw_opps = list(cfg["default_opps_redir" if allow_redirect else "default_opps_noredir"])
        # Filter default roster against the active arena ladder so newer held-out anchors
        # (e.g. wafflenn_im5) auto-enable on up-to-date arena checkouts without breaking older ones.
        opp_list = [op for op in raw_opps if _map_ladder_player_id(ladder, op, allow_redirect) is not None]
    cand_id = label or (f"ours:{bot}" if not checkpoint else f"ours:{bot}({Path(checkpoint).stem})")
    seed_list = list(range(int(seed_base), int(seed_base) + int(seeds)))

    # Shard seeds per opponent when workers > len(opp_list) (e.g. L4 12w / G4 32w) to keep all CPUs saturated
    n_w = max(1, int(workers))
    n_shards = max(1, min(len(seed_list), (n_w * 2 + max(1, len(opp_list)) - 1) // max(1, len(opp_list)))) if n_w > len(opp_list) else 1
    tasks: List[Dict[str, Any]] = []
    expected_shards: Dict[str, int] = {}
    for op in opp_list:
        chunks = [seed_list[c::n_shards] for c in range(n_shards) if seed_list[c::n_shards]]
        expected_shards[op] = len(chunks)
        for ch in chunks:
            tasks.append(
                {
                    "arena_root": str(arena_root),
                    "bot": bot,
                    "checkpoint": checkpoint,
                    "opponent": op,
                    "num_planets": cfg["num_planets"],
                    "width": cfg["width"],
                    "height": cfg["height"],
                    "symmetric": cfg["symmetric"],
                    "max_ticks": cfg["max_ticks"],
                    "neutral_ships_max": int(cfg.get("neutral_ships_max", 45)),
                    "allow_redirect": allow_redirect,
                    "seeds": ch,
                }
            )

    t0 = time.perf_counter()
    shards_by_opp: Dict[str, List[Dict[str, Any]]] = {op: [] for op in opp_list}
    results: List[Dict[str, Any]] = []
    if n_w <= 1:
        for t in tasks:
            r = _run_opponent_pair(t)
            op = str(r["opponent"])
            shards_by_opp[op].append(r)
            if len(shards_by_opp[op]) == expected_shards[op]:
                merged = _merge_opponent_shards(op, shards_by_opp[op])
                results.append(merged)
                _print_row(cand_id, merged)
    else:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            futs = [ex.submit(_run_opponent_pair, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                op = str(r["opponent"])
                shards_by_opp[op].append(r)
                if len(shards_by_opp[op]) == expected_shards[op]:
                    merged = _merge_opponent_shards(op, shards_by_opp[op])
                    results.append(merged)
                    _print_row(cand_id, merged)

    # Preserve requested opponent order in summary
    order = {op: idx for idx, op in enumerate(opp_list)}
    results.sort(key=lambda r: order.get(r["opponent"], 999))

    cand_matches: List[MatchRecord] = []
    calibrated_games = 0
    for r in results:
        pid = _map_ladder_player_id(ladder, r["opponent"], allow_redirect)
        if pid is not None:
            cand_matches.append(MatchRecord(cand_id, pid, int(r["w"]), int(r["d"]), int(r["l"])))
            calibrated_games += int(r["games"])

    placement: Optional[Dict[str, Any]] = None
    if cand_matches:
        est = ladder.estimate_candidate(cand_id, cand_matches)
        base_ests = ladder.fit_ratings()
        ranked = sorted([*base_ests.values(), est], key=lambda e: e.elo, reverse=True)
        rank = next(i + 1 for i, e in enumerate(ranked) if e.player_id == cand_id)
        tw = sum(m.wins_a for m in cand_matches)
        td = sum(m.draws for m in cand_matches)
        tl = sum(m.losses_a for m in cand_matches)
        placement = {
            "candidate": cand_id,
            "ladder": ladder_rel,
            "elo": round(float(est.elo), 1),
            "std": round(float(est.elo_std), 1),
            "rank": rank,
            "total_players": len(ranked),
            "w": tw,
            "d": td,
            "l": tl,
            "games": calibrated_games,
            "score_pct": round((tw + 0.5 * td) / max(1, calibrated_games) * 100.0, 1),
        }

    return {
        "candidate": cand_id,
        "bot": bot,
        "checkpoint": checkpoint,
        "arena": arena,
        "allow_redirect": allow_redirect,
        "seeds": [seed_list[0], seed_list[-1]] if seed_list else [],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "placement": placement,
        "results": results,
    }


def _print_row(cand_id: str, r: Dict[str, Any]) -> None:
    print(
        f"  {cand_id} vs {r['opponent']:14s}: {r['w']:2d}-{r['d']:2d}-{r['l']:2d} ({r['score_pct']:5.1f}%) "
        f"t={r['avg_ticks']:5.1f} ms=({r['ms_cand']:5.1f}/{r['ms_opp']:4.1f}) "
        f"snd=({r['sends_cand_pg']:5.1f}/{r['sends_opp_pg']:5.1f}) "
        f"rdr=({r['redirs_cand_pg']:5.1f}/{r['redirs_opp_pg']:5.1f})",
        flush=True,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a Galcon bot on esparano/galcon-bot-arena calibrated Elo ladders.")
    ap.add_argument("--bot", required=True, help="Bot alias or engine kind from galcon.gbots_client.BOT_ALIASES (e.g. w30_pure_std, w31_search).")
    ap.add_argument("--checkpoint", default=None, help="Optional explicit checkpoint path.")
    ap.add_argument("--label", default=None, help="Candidate display label on the ladder.")
    ap.add_argument("--arena", choices=sorted(ARENA_CONFIGS), default="standard26", help="Calibrated arena preset (default: standard26).")
    ap.add_argument("--no-redirect", action="store_true", help="Evaluate on the Redir-OFF calibrated ladder.")
    ap.add_argument("--opponents", default=None, help="Comma-separated arena opponents (defaults to top calibrated anchors).")
    ap.add_argument("--seeds", type=int, default=8, help="Paired map seeds per opponent (2 games per seed).")
    ap.add_argument("--seed-base", type=int, default=30000, help="Starting map seed.")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker processes.")
    ap.add_argument("--arena-root", default=str(DEFAULT_ARENA_ROOT), help="Path to cloned esparano/galcon-bot-arena repo.")
    ap.add_argument("--json-out", default="", help="Optional output JSON report path.")
    args = ap.parse_args(argv)

    opps = [o.strip() for o in args.opponents.split(",") if o.strip()] if args.opponents else None
    report = evaluate_bot_on_arena(
        bot=args.bot,
        arena=args.arena,
        checkpoint=args.checkpoint,
        label=args.label,
        opponents=opps,
        seeds=args.seeds,
        seed_base=args.seed_base,
        allow_redirect=not args.no_redirect,
        workers=args.workers,
        arena_root=Path(args.arena_root),
    )
    p = report["placement"]
    if p:
        mode = "Redir-ON" if report["allow_redirect"] else "Redir-OFF"
        print(
            f"\n=== {args.arena} ({mode}) Placement ({report['elapsed_sec']}s) ===\n"
            f"  {p['candidate']}: Elo {p['elo']:.1f} +/- {p['std']:.1f} "
            f"(Rank #{p['rank']}/{p['total_players']})  {p['w']}-{p['d']}-{p['l']} ({p['score_pct']}%)",
            flush=True,
        )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
