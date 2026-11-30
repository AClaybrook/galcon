# Galcon AI

A Galcon bot stack: Evan Sparano's real Galcon 2 C++ multi-ship physics (`galcon/sim_core.cpp`), a Gen 5 edge-gated WDL transformer (`galcon/gen5_model.py`), opponent-adaptive search (`galcon/transformer_bot.py`), league EI/PPO training (`galcon/train.py`), and per-map-size Bradley-Terry Elo ladders (`galcon/tournament.py`) benchmarked against the unmodified Lua tournament bots Sparky v1.6, Waffle3z-GA and EsparanBot v0.2.

> **Provenance:** this repo was split out of [`AClaybrook/orbit-wars-lightzero`](https://github.com/AClaybrook/orbit-wars-lightzero) (Galcon state as of `main` @ `5c2d047`, after Wave 25). It starts with fresh git history; the full Galcon commit history, PR discussion (#1–#52) and retired checkpoints (Waves 7–17, `galcon_transformer_best.pt`) remain in that repo. The only code change in the move is vendoring `PlanetTimelineTransformer` into `galcon/planet_timeline_transformer.py`, so nothing here depends on the Orbit Wars package.

## Current champions

| Role | Checkpoint | Overall BT Elo (`bot:classic=1200`) |
|---|---|---:|
| Search (`--bot search`) | `checkpoints/galcon_gen5_w24.pt` + Compact `<=10pl` `galcon_gen5_w29_pure_c6.pt` policy (`w31_search`) | **1990.2** Compact 6pl (`#1`, `+44.2 ± 38.5` Elo 480g paired gate) / **1915.8** `w25_search` 3-size base (`1984.4` Std18, `1789.7` L24) |
| Zero-search Pure (`--bot transformer`) | `galcon_gen5_w29_pure_c6.pt` (`<=10pl`) + `galcon_gen5_w30_pure.pt` (`11–21pl`) + `galcon_gen5_w28_pure_lg.pt` (`>=22pl`) (`w30_pure`) | **1843.3 ± 45.2** (`#1` Pure overall: `1967.3` Compact6, `1901.5` Std18, `1661.0` Large24; `+31.2` Elo vs `w24_pure`, `+83.6` vs Sparky) |

The full wave-by-wave log, leaderboards and ablations are in [`galcon/README.md`](galcon/README.md).

## Setup

```bash
pip install -e ".[dev]"
sudo apt-get install -y lua5.3 g++   # Lua bosses run in a lua5.3 subprocess; the C++ sim auto-compiles
./scripts/fetch_lua_bots.sh          # clones esparano/GalconModVault into external/ (gitignored)
pytest -v tests/test_galcon.py
```

## Common commands

```bash
# Paired low-noise promotion gate (candidate vs baseline on identical seeds/seats with 95% CI & disk cache)
python -m galcon.gate --arena standard18 \
  --baseline pure:checkpoints/galcon_gen5_w24_pure.pt \
  --candidate "pure:checkpoints/galcon_gen5_w30_pure.pt?compact_checkpoint_path=checkpoints/galcon_gen5_w29_pure_c6.pt&large_checkpoint_path=checkpoints/galcon_gen5_w28_pure_lg.pt" \
  --seeds 48 --workers 2

# 160-game Boss Suite screen (Sparky/Waffle 18pl 40g each, Esparan 24g, Large 24pl 24g, heuristics 32g)
python scripts/galcon_boss_suite.py w24_S=search:checkpoints/galcon_gen5_w24.pt w24_P=pure:checkpoints/galcon_gen5_w24_pure.pt --workers 4

# Add a candidate to a persisted ladder (repeat with --arena compact6 / large24 and their state files)
python -m galcon.tournament --resume --arena standard18 --state docs/galcon_unified_ladder.json \
  --bots cand_search=search:checkpoints/CANDIDATE.pt --games-per-pair 24 --workers 4

# Overall cross-map leaderboard
python -m galcon.tournament --combine "Compact 6pl=docs/galcon_ladder_compact6.json" \
  "Standard 18pl=docs/galcon_unified_ladder.json" "Large 24pl=docs/galcon_ladder_large24.json"

# Play through Phil Hassey's gbots CLI
./gbots pipe -exec "python3 -m galcon.gbots_client --bot search"
```

## Checkpoint policy

Only promoted / ladder-roster checkpoints are committed (`tournament.py --resume` needs every roster checkpoint on disk). PPO snapshots, EI replay buffers (`*.npz`) and logs go in `outputs/` (gitignored); they regenerate in minutes. Publish anything large that's worth keeping as a GitHub Release asset, and whitelist a new checkpoint in `.gitignore` only when it's promoted.
