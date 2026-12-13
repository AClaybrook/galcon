#!/usr/bin/env python3
"""Record Gen 8 games into a Galcon 2 style replay viewer (one self-contained HTML file).

By default it plays in esparano's arena simulator (clone into external/galcon-bot-arena), our champion
with search against wafflenn_av1_s5 on standard26, each map from both seats:

    python3 scripts/record_replays_gen8.py --seeds 95000,95001
    python3 scripts/record_replays_gen8.py --bot gen8 --opponent hivemind --arena standard20 --seeds 95010
    python3 scripts/record_replays_gen8.py --opponent gen8 --opp-checkpoint path/to/other.pt --sim local

``--opponent`` takes an arena bot name, or ``gen8`` / ``gen8_search`` for one of ours. ``--sim local``
plays in our C++ sim instead (both sides must then be ours). Output goes to outputs/replays/ unless
``--out`` is given; ``--json`` also writes the raw game records.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUR_BOTS = ("gen8", "gen8_search")


DEFAULT_CKPT = REPO_ROOT / "checkpoints" / "galcon_gen8_pure.pt"


def _label(kind: str, ckpt: str) -> str:
    return kind if Path(ckpt).resolve() == DEFAULT_CKPT.resolve() else f"{kind} ({Path(ckpt).stem})"


def record(args: argparse.Namespace) -> List[Dict[str, Any]]:
    import torch

    torch.set_num_threads(1)
    import eval_arena_elo as E
    from galcon.gbots_client import load_bot
    from galcon.replay_viewer import make_game_record, planet_table, snapshot_frame

    cfg = E.ARENA_CONFIGS[args.arena]
    allow_redirect = not args.no_redirect
    ours = load_bot(args.bot, checkpoint=args.checkpoint)
    ours_label = _label(args.bot, args.checkpoint)
    opp_is_ours = args.opponent in OUR_BOTS
    if args.sim == "local" and not opp_is_ours:
        raise SystemExit("--sim local needs --opponent gen8 or gen8_search (arena bots only run in the arena sim)")
    if opp_is_ours:
        opp_ckpt = args.opp_checkpoint or args.checkpoint
        opp_ours = load_bot(args.opponent, checkpoint=opp_ckpt)
        opp_label = _label(args.opponent, opp_ckpt)
        if opp_label == ours_label:
            opp_label += " #2"
    else:
        opp_label = args.opponent

    if args.sim == "arena":
        E._ensure_paths(Path(args.arena_root))
        import galcon_bot_arena.sim as asim
        from galcon_bot_arena.bots import make_bot

        opp_arena = None if opp_is_ours else make_bot(args.opponent)

        def new_sim(seed: int) -> Any:
            raw = asim.generate_galcon_map(
                seed=seed, num_planets=cfg["num_planets"], width=cfg["width"], height=cfg["height"],
                symmetric=cfg["symmetric"], home_ships=100.0, home_prod=100.0, neutral_ships_min=0,
                neutral_ships_max=cfg["neutral_ships_max"], neutral_prod_min=15, neutral_prod_max=100,
            )
            return asim.GalconSim(
                [asim.Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in raw], [],
                width=cfg["width"], height=cfg["height"], fleet_speed=40.0, tick_dt=0.25,
                max_ticks=cfg["max_ticks"], allow_redirect=allow_redirect, use_cpp=True,
            )

        def ours_act(bot: Callable, sim: Any, seat: int) -> list:
            return E._our_orders_to_arena(bot(E._arena_sim_to_ours(sim), seat), asim)

        def opp_act(sim: Any, seat: int) -> list:
            return ours_act(opp_ours, sim, seat) if opp_is_ours else opp_arena.act(sim, seat)

        def reset_opp() -> None:
            if opp_arena is not None and hasattr(opp_arena, "reset"):
                opp_arena.reset()
    else:
        from galcon.gen7_vec_env import make_env_spec
        from galcon.sim import GalconSim, generate_galcon_map

        board = {"standard26": {}, "standard20": {"is_s20": True}, "standard16": {"is_s16": True}}[args.arena]

        def new_sim(seed: int) -> Any:
            spec = make_env_spec(int(seed), **board)
            planets = generate_galcon_map(
                seed=spec.seed, num_planets=spec.num_planets, width=spec.width, height=spec.height,
                symmetric=spec.symmetric, neutral_ships_max=spec.neutral_ships_max,
            )
            return GalconSim(planets, [], width=spec.width, height=spec.height, max_ticks=spec.max_ticks,
                             allow_redirect=allow_redirect and spec.allow_redirect, use_cpp=True)

        def ours_act(bot: Callable, sim: Any, seat: int) -> list:
            return list(bot(sim, seat))

        def opp_act(sim: Any, seat: int) -> list:
            return ours_act(opp_ours, sim, seat)

        def reset_opp() -> None:
            pass

    seats = (1, 2) if args.seats == "both" else (int(args.seats),)
    games = []
    for seed in args.seeds:
        for seat in seats:
            reset_opp()
            sim = new_sim(seed)
            planets, frames = planet_table(sim), [snapshot_frame(sim)]
            t0 = time.time()
            while not sim.done and sim.tick < sim.max_ticks:
                orders = {seat: ours_act(ours, sim, seat), 3 - seat: opp_act(sim, 3 - seat)}
                sim.step(orders)
                frames.append(snapshot_frame(sim))
            players = [ours_label, opp_label] if seat == 1 else [opp_label, ours_label]
            games.append(make_game_record(sim, planets, frames, players=players, focus=seat, seed=seed, board=args.arena))
            res = "draw" if sim.winner() == 0 else ("win" if sim.winner() == seat else "loss")
            print(f"seed {seed} seat {seat}: {res} at tick {sim.tick} ({time.time() - t0:.0f}s)", flush=True)
    return games


def main(argv: List[str] | None = None) -> int:
    import eval_arena_elo as E
    from galcon.replay_viewer import render_replay_html

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot", choices=OUR_BOTS, default="gen8_search")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    ap.add_argument("--opponent", default="wafflenn_av1_s5", help="Arena bot name, or gen8 / gen8_search.")
    ap.add_argument("--opp-checkpoint", default=None, help="Checkpoint for --opponent gen8 / gen8_search.")
    ap.add_argument("--sim", choices=("arena", "local"), default="arena")
    ap.add_argument("--arena", choices=sorted(E.ARENA_CONFIGS), default="standard26")
    ap.add_argument("--arena-root", default=str(E.DEFAULT_ARENA_ROOT))
    ap.add_argument("--seeds", default="95000", help="Comma-separated map seeds.")
    ap.add_argument("--seats", choices=("both", "1", "2"), default="both", help="Seat(s) our --bot plays.")
    ap.add_argument("--no-redirect", action="store_true")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", default=None, help="HTML path (default outputs/replays/<bot>_vs_<opponent>_<arena>.html).")
    ap.add_argument("--json", default=None, help="Also write the raw game records here.")
    args = ap.parse_args(argv)
    args.seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]

    games = record(args)
    out = Path(args.out or REPO_ROOT / "outputs" / "replays" / f"{args.bot}_vs_{args.opponent}_{args.arena}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    title = args.title or f"{args.bot} vs {args.opponent}"
    sub = (f"{args.arena}, redirects {'off' if args.no_redirect else 'on'}, {args.sim} sim. "
           f"Blue is {games[0]['players'][games[0]['focus'] - 1]}." if games else "")
    out.write_text(render_replay_html(games, title=title, subtitle=sub), encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(games, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(games)} games)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
