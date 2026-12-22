"""Drop-in Phil Hassey ``gbots pipe`` wire-protocol client for our Galcon bots.

Usage with Phil Hassey's official ``gbots`` CLI:
    ./gbots pipe -exec "python3 -m galcon.gbots_client --bot search"
    ./gbots pipe -exec "python3 -m galcon.gbots_client --bot transformer"
    ./gbots pipe -exec "python3 -m galcon.gbots_client --bot transformer --checkpoint checkpoints/galcon_gen5_w24_pure.pt"
    ./gbots pipe -exec "python3 -m galcon.gbots_client --bot tactical"

Speaks the exact tab-delimited stdin/stdout protocol documented in ``gbots/protocol.md``:
- Incoming: ``/SET``, ``/RESET``, ``/USER``, ``/PLANET``, ``/FLEET``, ``/DESTROY``,
  field-sync rows (``XYSR...``), ``/TICK``
- Outgoing: ``/SEND PERCENT SOURCE TARGET``, ``/REDIR FLEET_ID TARGET``, ``/TOCK``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, TextIO

from galcon.heuristic_bot import GalconClassicBot, GalconTacticalBot
from galcon.sim import DEFAULT_FLEET_SPEED, DEFAULT_TICK_DT, Fleet, GalconSim, Order, Planet, RedirOrder, SendOrder


class GbotsProtocolState:
    """Maintains live galaxy state synchronized from Phil Hassey's ``gbots`` wire stream."""

    def __init__(self, *, fleet_speed: float = DEFAULT_FLEET_SPEED, tick_dt: float = DEFAULT_TICK_DT) -> None:
        self.fleet_speed = float(fleet_speed)
        self.tick_dt = float(tick_dt)
        self.reset()

    def reset(self) -> None:
        self.state: str = ""
        self.you: int = 0
        self.speed: float = 1.0
        self.tick: int = 0
        self.users: Dict[int, Dict[str, object]] = {}
        self.planets: Dict[int, Planet] = {}
        self.fleets: Dict[int, Fleet] = {}

    def feed_line(self, raw_line: str) -> bool:
        """Process one wire-protocol line. Returns ``True`` if ``/TICK`` requests bot actions."""
        line = raw_line.rstrip("\r\n")
        if not line:
            return False
        parts = line.split("\t")
        cmd = parts[0]
        if not cmd.startswith("/"):
            self._apply_sync(parts)
            return False

        if cmd == "/TICK":
            if len(parts) >= 2:
                try:
                    dur = float(parts[1])
                    if dur > 0:
                        self.tick_dt = dur
                except ValueError:
                    pass
            self.tick += 1
            return True
        if cmd == "/RESET":
            self.reset()
        elif cmd == "/SET" and len(parts) >= 3:
            key, val = parts[1].upper(), parts[2]
            if key == "YOU":
                self.you = int(val)
            elif key == "STATE":
                self.state = val
            elif key == "SPEED":
                try:
                    self.speed = float(val)
                except ValueError:
                    pass
        elif cmd == "/USER" and len(parts) >= 6:
            uid = int(parts[1])
            self.users[uid] = {
                "id": uid,
                "name": parts[2],
                "color": parts[3],
                "team": int(parts[4]),
                "xid": int(parts[5]),
            }
        elif cmd == "/PLANET" and len(parts) >= 8:
            pid = int(parts[1])
            self.planets[pid] = Planet(
                id=pid,
                owner=int(parts[2]),
                ships=float(parts[3]),
                x=float(parts[4]),
                y=float(parts[5]),
                production=float(parts[6]),
                radius=float(parts[7]),
            )
        elif cmd == "/FLEET" and len(parts) >= 9:
            fid = int(parts[1])
            self.fleets[fid] = Fleet(
                id=fid,
                owner=int(parts[2]),
                ships=float(parts[3]),
                x=float(parts[4]),
                y=float(parts[5]),
                source=int(parts[6]),
                target=int(parts[7]),
                radius=float(parts[8]),
            )
        elif cmd == "/DESTROY" and len(parts) >= 2:
            oid = int(parts[1])
            self.planets.pop(oid, None)
            self.fleets.pop(oid, None)
        return False

    def _apply_sync(self, parts: List[str]) -> None:
        fields = parts[0].upper()
        n_fields = len(fields)
        i = 1
        while i + n_fields < len(parts) + 1:
            oid = int(parts[i])
            i += 1
            obj = self.planets.get(oid) or self.fleets.get(oid)
            if obj is None:
                i += n_fields
                continue
            for k in fields:
                v = parts[i]
                i += 1
                if k == "X":
                    obj.x = float(v)
                elif k == "Y":
                    obj.y = float(v)
                elif k == "S":
                    obj.ships = float(v)
                elif k == "R":
                    obj.radius = float(v)
                elif k == "O":
                    obj.owner = int(float(v))
                elif k == "T" and isinstance(obj, Fleet):
                    obj.target = int(float(v))

    def to_sim(self) -> GalconSim:
        """Convert live ``gbots`` state into a ``GalconSim`` snapshot (mapping ``you -> 1``, enemies -> 2)."""
        # Map gbots user IDs cleanly: 0 stays neutral, self.you -> 1, any other owner -> 2
        def map_owner(raw_owner: int) -> int:
            if raw_owner == 0:
                return 0
            return 1 if raw_owner == self.you else 2

        planets = [
            Planet(p.id, map_owner(p.owner), p.ships, p.x, p.y, p.production, p.radius)
            for p in self.planets.values()
        ]
        fleets = [
            Fleet(f.id, map_owner(f.owner), f.ships, f.x, f.y, f.source, f.target, f.radius)
            for f in self.fleets.values()
        ]
        if planets:
            max_x = max(p.x + p.radius for p in planets)
            max_y = max(p.y + p.radius for p in planets)
            width = max(200.0, float(max_x) + 10.0)
            height = max(125.0, float(max_y) + 10.0)
        else:
            width, height = 400.0, 240.0
        return GalconSim(
            planets,
            fleets,
            width=width,
            height=height,
            fleet_speed=self.fleet_speed,
            tick_dt=self.tick_dt,
            tick=self.tick,
        )


def format_gbots_orders(orders: List[Order]) -> List[str]:
    """Encode ``SendOrder`` / ``RedirOrder`` objects into official ``gbots`` protocol commands."""
    lines: List[str] = []
    for o in orders:
        if isinstance(o, SendOrder):
            pct = max(1, min(100, int(o.percent)))
            lines.append(f"/SEND {pct} {int(o.src_id)} {int(o.dst_id)}")
        elif isinstance(o, RedirOrder):
            lines.append(f"/REDIR {int(o.fleet_id)} {int(o.dst_id)}")
    return lines


def run_gbots_loop(
    act_fn: Callable[[GalconSim, int], List[Order]],
    *,
    in_stream: Optional[TextIO] = None,
    out_stream: Optional[TextIO] = None,
) -> int:
    """Run the blocking stdin/stdout ``gbots pipe`` event loop."""
    fin = in_stream if in_stream is not None else sys.stdin
    fout = out_stream if out_stream is not None else sys.stdout
    proto = GbotsProtocolState()
    ticks_handled = 0

    for line in fin:
        if proto.feed_line(line):
            ticks_handled += 1
            if proto.you > 0 and proto.planets:
                sim = proto.to_sim()
                orders = act_fn(sim, 1)
                for cmd in format_gbots_orders(orders):
                    fout.write(cmd + "\n")
            fout.write("/TOCK\n")
            fout.flush()
    return ticks_handled


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_ckpt(rel_path: str) -> Optional[str]:
    """Return an existing checkpoint path checked against CWD first, then the repo root."""
    p = Path(rel_path)
    if p.is_file():
        return str(p)
    repo_p = _REPO_ROOT / rel_path
    if repo_p.is_file():
        return str(repo_p)
    return None


# Single source of truth for difficulty presets + explicit named model aliases.
# Each entry maps alias -> (engine_kind, checkpoint_rel_or_none, human_description).
# When checkpoint_rel_or_none is None, engine_kind uses its auto-routed default champion stack.
BOT_ALIASES: Dict[str, tuple[str, Optional[str], str]] = {
    # Difficulty presets
    "random": ("random", None, "Sandbox random bot (~590 Elo)"),
    "easy": ("macro", None, "Macro expansion heuristic (~1193 Elo, steady beginner bot)"),
    "medium": ("transformer", "checkpoints/galcon_gen3_champion.pt", "Gen 3 Pure neural (~1513 Elo)"),
    "hard": ("transformer", None, "Gen 5 3-tier Pure w30_pure (~1843 Elo, 6-9 ms/t)"),
    "expert": ("search", None, "Gen 5 routed Search w31_search (~1921 Elo)"),
    # Explicit named model aliases
    "w31_search": ("search", None, "Routed Search default: w24.pt + Compact w29_pure_c6 policy (1990 C6 / 1984 S18 / 1790 L24)"),
    "w25_search": ("search", "checkpoints/galcon_gen5_w24.pt", "Single-model Search generalist w24.pt (1916 Overall BT)"),
    "w19_search": ("search", "checkpoints/galcon_gen5_w19.pt", "Single-model Search w19.pt (1900 Overall / 1865 Large24 BT)"),
    "w30_pure": ("transformer", None, "3-tier routed Zero-Search Pure default (1843 Overall BT)"),
    "w24_pure": ("transformer", "checkpoints/galcon_gen5_w24_pure.pt", "Single-model Zero-Search Pure generalist (1812 Overall / 1739 Large24 BT)"),
    "w29_pure_c6": ("transformer", "checkpoints/galcon_gen5_w29_pure_c6.pt", "Compact <=10pl Pure specialist (v3)"),
    "w30_pure_std": ("transformer", "checkpoints/galcon_gen5_w30_pure.pt", "Standard 11-21pl Pure specialist (v4 + ms_coord)"),
    "w28_pure_lg": ("transformer", "checkpoints/galcon_gen5_w28_pure_lg.pt", "Large >=22pl Pure specialist"),
    "gen6_pure": ("gen6", "checkpoints/galcon_gen6_pure.pt", "Gen 6 Joint Planet+Fleet Relational Transformer (dual opening+main+noredir, ~6ms/t)"),
    "gen6": ("gen6", None, "Alias for Gen 6 Joint Planet+Fleet Relational Transformer (gen6_pure)"),
    "gen6_search": ("gen6_search", "checkpoints/galcon_gen6_pure.pt", "Gen 6 value-guided 1-ply C++ lookahead search (<=40ms/t)"),
    "gen7_pure": ("gen7", "checkpoints/galcon_gen7_pure.pt", "Gen 7 [CLS]+MarginTarget PFSP Self-Play Relational Transformer (~3-4ms/t)"),
    "gen7": ("gen7", None, "Alias for Gen 7 PFSP Self-Play Relational Transformer (gen7_pure)"),
    "gen7_search": ("gen7_search", "checkpoints/galcon_gen7_pure.pt", "Gen 7 value-guided 1-ply C++ lookahead search"),
    "gen8_pure": ("gen8", "checkpoints/galcon_gen8_pure.pt", "Gen 8 Autoregressive Multi-Target Edge-Bias Relational Transformer (~4-6ms/t)"),
    "gen8": ("gen8", None, "Alias for Gen 8 Autoregressive Edge-Bias Relational Transformer (gen8_pure)"),
    "gen8_search": ("gen8_search", "checkpoints/galcon_gen8_pure.pt", "Gen 8 opening-aware C++ batch lookahead + adaptive 2-ply tiebreak search"),
    "gen8_mcts": ("gen8_mcts", "checkpoints/galcon_gen8_pure.pt", "Gen 8 Search v4/v5: board-size-aware batched PUCT over macro actions (24 sims; Search v3 above 20 planets)"),
    "gen8_beam": ("gen8_beam", "checkpoints/galcon_gen8_pure.pt", "Gen 8 Matched-Horizon Progressive 4-Ply Reactive Beam Search (top-4->2, 2-tick reactive plies, symmetric top-2 opponent replies)"),
    "hydra": ("gen8", "checkpoints/galcon_gen8_pure.pt", "Hydra (Gen 8.7d 6L/D=128 soup8): 100% pure self-play multi-target relational transformer"),
    "hydra_pure": ("gen8", "checkpoints/galcon_gen8_pure.pt", "Hydra Pure: zero-search multi-target relational transformer"),
    "hydra_search": ("gen8_search", "checkpoints/galcon_gen8_pure.pt", "Hydra Search v3: opening-aware C++ batch lookahead + adaptive 2-ply tiebreak search"),
    "hydra_mcts": ("gen8_mcts", "checkpoints/galcon_gen8_pure.pt", "Hydra Search v4/v5: board-size-aware batched PUCT MCTS (24 sims <=20p; Search v3 >20p)"),
    "hydra_beam": ("gen8_beam", "checkpoints/galcon_gen8_pure.pt", "Hydra Reactive Beam Search (strongest): progressive 4-ply matched-horizon reactive search across 16p/20p/26p"),
    "gen3_pure": ("transformer", "checkpoints/galcon_gen3_champion.pt", "Gen 3 Pure baseline (1513 Overall BT)"),
    "gen4_pure": ("transformer", "checkpoints/galcon_gen4_ppo_s2.pt", "Gen 4 Pure baseline (1493 Overall BT)"),
    # Classic heuristic / generic engine names
    "classic": ("classic", None, "Classic heuristic (1200 Elo)"),
    "tactical": ("tactical", None, "Tactical heuristic (~1168 Elo)"),
    "macro": ("macro", None, "Macro economy heuristic (~1193 Elo)"),
    "rusher": ("rusher", None, "Aggressive rusher heuristic (~1181 Elo)"),
    "pure": ("transformer", None, "Alias for default 3-tier Zero-Search Pure (w30_pure)"),
    "transformer": ("transformer", None, "Default 3-tier Zero-Search Pure (w30_pure)"),
    "search": ("search", None, "Default routed Search (w31_search)"),
    "ensemble": ("ensemble", None, "Multi-checkpoint Search ensemble"),
}


def list_bots() -> Dict[str, str]:
    """Return ``{alias: description}`` for all supported ``load_bot`` / ``--bot`` names."""
    return {k: desc for k, (_, _, desc) in BOT_ALIASES.items()}


def _build_bot(
    bot_kind: str,
    checkpoint: Optional[str],
    checkpoint2: Optional[str] = None,
    checkpoint3: Optional[str] = None,
) -> Callable[[GalconSim, int], List[Order]]:
    if bot_kind in BOT_ALIASES:
        engine_kind, alias_ckpt, _ = BOT_ALIASES[bot_kind]
        bot_kind = engine_kind
        if not checkpoint and alias_ckpt is not None:
            checkpoint = _find_ckpt(alias_ckpt) or alias_ckpt

    if bot_kind == "random":
        from galcon.heuristic_bot import GalconRandomBot

        return GalconRandomBot().act
    if bot_kind == "classic":
        return GalconClassicBot().act
    if bot_kind == "tactical":
        return GalconTacticalBot().act
    if bot_kind == "rusher":
        from galcon.heuristic_bot import GalconRusherBot

        return GalconRusherBot().act
    if bot_kind == "macro":
        from galcon.heuristic_bot import GalconMacroBot

        return GalconMacroBot().act
    if bot_kind == "gen6":
        from galcon.gen6_model import GalconGen6Agent

        ckpt_g6 = _find_ckpt(str(checkpoint)) if checkpoint else _find_ckpt("checkpoints/galcon_gen6_pure.pt")
        if not ckpt_g6 or not Path(ckpt_g6).is_file():
            raise FileNotFoundError(f"Galcon Gen 6 checkpoint not found: {checkpoint or 'checkpoints/galcon_gen6_pure.pt'}")
        return GalconGen6Agent(ckpt_g6).act
    if bot_kind == "gen6_search":
        from galcon.gen6_model import GalconGen6SearchAgent

        ckpt_g6 = _find_ckpt(str(checkpoint)) if checkpoint else _find_ckpt("checkpoints/galcon_gen6_pure.pt")
        if not ckpt_g6 or not Path(ckpt_g6).is_file():
            raise FileNotFoundError(f"Galcon Gen 6 checkpoint not found: {checkpoint or 'checkpoints/galcon_gen6_pure.pt'}")
        return GalconGen6SearchAgent(ckpt_g6).act
    if bot_kind == "gen7":
        from galcon.gen7_model import GalconGen7Agent

        ckpt_g7 = _find_ckpt(str(checkpoint)) if checkpoint else _find_ckpt("checkpoints/galcon_gen7_pure.pt")
        if not ckpt_g7 or not Path(ckpt_g7).is_file():
            raise FileNotFoundError(f"Galcon Gen 7 checkpoint not found: {checkpoint or 'checkpoints/galcon_gen7_pure.pt'}")
        return GalconGen7Agent(ckpt_g7).act
    if bot_kind == "gen7_search":
        from galcon.gen7_model import GalconGen7SearchAgent

        ckpt_g7 = _find_ckpt(str(checkpoint)) if checkpoint else _find_ckpt("checkpoints/galcon_gen7_pure.pt")
        if not ckpt_g7 or not Path(ckpt_g7).is_file():
            raise FileNotFoundError(f"Galcon Gen 7 checkpoint not found: {checkpoint or 'checkpoints/galcon_gen7_pure.pt'}")
        return GalconGen7SearchAgent(ckpt_g7).act
    if bot_kind == "gen8":
        from galcon.gen8_model import GalconGen8Agent

        ckpt_g8 = _find_ckpt(str(checkpoint)) if checkpoint else _find_ckpt("checkpoints/galcon_gen8_pure.pt")
        if not ckpt_g8 or not Path(ckpt_g8).is_file():
            raise FileNotFoundError(f"Galcon Gen 8 checkpoint not found: {checkpoint or 'checkpoints/galcon_gen8_pure.pt'}")
        return GalconGen8Agent(ckpt_g8).act
    if bot_kind == "gen8_search":
        from galcon.gen8_model import GalconGen8SearchAgent

        ckpt_g8 = _find_ckpt(str(checkpoint)) if checkpoint else _find_ckpt("checkpoints/galcon_gen8_pure.pt")
        if not ckpt_g8 or not Path(ckpt_g8).is_file():
            raise FileNotFoundError(f"Galcon Gen 8 checkpoint not found: {checkpoint or 'checkpoints/galcon_gen8_pure.pt'}")
        return GalconGen8SearchAgent(ckpt_g8).act
    if bot_kind == "gen8_mcts":
        from galcon.gen8_mcts import GalconGen8MCTSAgent

        ckpt_g8 = _find_ckpt(str(checkpoint)) if checkpoint else _find_ckpt("checkpoints/galcon_gen8_pure.pt")
        if not ckpt_g8 or not Path(ckpt_g8).is_file():
            raise FileNotFoundError(f"Galcon Gen 8 checkpoint not found: {checkpoint or 'checkpoints/galcon_gen8_pure.pt'}")
        return GalconGen8MCTSAgent(ckpt_g8).act
    if bot_kind == "gen8_beam":
        from galcon.gen8_mcts import GalconGen8BeamSearchAgent

        ckpt_g8 = _find_ckpt(str(checkpoint)) if checkpoint else _find_ckpt("checkpoints/galcon_gen8_pure.pt")
        if not ckpt_g8 or not Path(ckpt_g8).is_file():
            raise FileNotFoundError(f"Galcon Gen 8 checkpoint not found: {checkpoint or 'checkpoints/galcon_gen8_pure.pt'}")
        return GalconGen8BeamSearchAgent(ckpt_g8).act
    if bot_kind in ("transformer", "search", "ensemble"):
        from galcon.transformer_bot import (
            EnsembleGalconSearchAgent,
            GalconSearchTransformerAgent,
            GalconTransformerAgent,
        )

        ckpt: Optional[str] = None
        if checkpoint:
            ckpt = _find_ckpt(str(checkpoint)) or str(checkpoint)
        elif bot_kind == "transformer":
            for cand in (
                "checkpoints/galcon_gen5_w30_pure.pt",
                "checkpoints/galcon_gen5_w24_pure.pt",
                "checkpoints/galcon_gen5_w24.pt",
                "checkpoints/galcon_gen5_w21_pure.pt",
                "checkpoints/galcon_gen5_w21.pt",
                "checkpoints/galcon_gen5_w20_pure.pt",
                "checkpoints/galcon_gen5_w20.pt",
                "checkpoints/galcon_gen5_w19.pt",
                "checkpoints/galcon_gen5_w18_pure.pt",
                "checkpoints/galcon_gen5_w18.pt",
                "checkpoints/galcon_gen5_w16.pt",
                "checkpoints/galcon_wave8_pure.pt",
                "checkpoints/galcon_transformer_best.pt",
            ):
                ckpt = _find_ckpt(cand)
                if ckpt:
                    break
        else:
            for cand in (
                "checkpoints/galcon_gen5_w24.pt",
                "checkpoints/galcon_gen5_w21.pt",
                "checkpoints/galcon_gen5_w20.pt",
                "checkpoints/galcon_gen5_w19.pt",
                "checkpoints/galcon_gen5_w18.pt",
                "checkpoints/galcon_gen5_w16.pt",
                "checkpoints/galcon_wave14_kd.pt",
                "checkpoints/galcon_wave9_search.pt",
                "checkpoints/galcon_transformer_best.pt",
            ):
                ckpt = _find_ckpt(cand)
                if ckpt:
                    break
        if not ckpt or not Path(ckpt).is_file():
            raise FileNotFoundError(f"Galcon checkpoint not found: {ckpt or 'checkpoints/galcon_transformer_best.pt'}")
        if bot_kind == "ensemble":
            if checkpoint2:
                ckpt2: Optional[str] = _find_ckpt(str(checkpoint2)) or str(checkpoint2)
            else:
                pair_map = {
                    "galcon_gen5_w24.pt": "checkpoints/galcon_gen5_w21.pt",
                    "galcon_gen5_w21.pt": "checkpoints/galcon_gen5_w20.pt",
                    "galcon_gen5_w20.pt": "checkpoints/galcon_gen5_w19.pt",
                    "galcon_gen5_w19.pt": "checkpoints/galcon_gen5_w18.pt",
                    "galcon_gen5_w18.pt": "checkpoints/galcon_gen5_w18_pure.pt",
                    "galcon_wave9_search.pt": "checkpoints/galcon_transformer_best.pt",
                }
                default_c2 = pair_map.get(Path(ckpt).name, "checkpoints/galcon_wave7_p1.pt")
                ckpt2 = _find_ckpt(default_c2) or default_c2
            if not ckpt2 or not Path(ckpt2).is_file():
                raise FileNotFoundError(f"Galcon ensemble secondary checkpoint not found: {ckpt2}")
            ckpts = [ckpt, ckpt2]
            if checkpoint3:
                ckpt3 = _find_ckpt(str(checkpoint3)) or str(checkpoint3)
                if not Path(ckpt3).is_file():
                    raise FileNotFoundError(f"Galcon ensemble tertiary checkpoint not found: {ckpt3}")
                ckpts.append(ckpt3)
            return EnsembleGalconSearchAgent(ckpts, use_d4_canonical=True, use_d4_tta=False).act
        if bot_kind == "search":
            compact_pol_ckpt = _find_ckpt("checkpoints/galcon_gen5_w29_pure_c6.pt") if not checkpoint else None
            return GalconSearchTransformerAgent(
                ckpt,
                use_d4_canonical=True,
                use_d4_tta=False,
                policy_compact_checkpoint_path=compact_pol_ckpt,
                policy_mode="replace",
            ).act
        large_pure_ckpt = _find_ckpt("checkpoints/galcon_gen5_w28_pure_lg.pt") if not checkpoint else None
        compact_pure_ckpt = _find_ckpt("checkpoints/galcon_gen5_w29_pure_c6.pt") if not checkpoint else None
        return GalconTransformerAgent(
            ckpt,
            use_d4_canonical=True,
            use_d4_tta=False,
            large_checkpoint_path=large_pure_ckpt,
            compact_checkpoint_path=compact_pure_ckpt,
        ).act
    raise ValueError(f"Unknown --bot kind: {bot_kind}")


def load_bot(
    kind: str = "search",
    checkpoint: Optional[str] = None,
    checkpoint2: Optional[str] = None,
    checkpoint3: Optional[str] = None,
) -> Callable[[GalconSim, int], List[Order]]:
    """Load any Galcon bot callable ``act(sim, player) -> List[Order]`` from any working directory.

    Accepts difficulty presets (``"random"``, ``"easy"``, ``"medium"``, ``"hard"``, ``"expert"``),
    explicit named model aliases (``"w31_search"``, ``"w25_search"``, ``"w19_search"``, ``"w30_pure"``,
    ``"w24_pure"``, ``"w29_pure_c6"``, ``"w30_pure_std"``, ``"w28_pure_lg"``, ``"gen3_pure"``,
    ``"gen4_pure"``), and engine/heuristic names (``"search"``, ``"pure"``, ``"transformer"``,
    ``"ensemble"``, ``"classic"``, ``"tactical"``, ``"macro"``, ``"rusher"``). See ``list_bots()``.
    """
    return _build_bot(kind, checkpoint, checkpoint2, checkpoint3)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run our Galcon bot over Phil Hassey's gbots pipe protocol.")
    parser.add_argument(
        "--bot",
        choices=list(BOT_ALIASES.keys()),
        default="transformer",
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--checkpoint2", default=None)
    parser.add_argument("--checkpoint3", default=None)
    parser.add_argument("--list-bots", action="store_true", help="Print all available bot presets/aliases and exit.")
    args = parser.parse_args(argv)
    if args.list_bots:
        for name, desc in list_bots().items():
            print(f"  {name:14s}  {desc}")
        return 0
    act_fn = _build_bot(args.bot, args.checkpoint, args.checkpoint2, args.checkpoint3)
    run_gbots_loop(act_fn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
