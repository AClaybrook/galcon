# Galcon AI (Gen 5 Capstone)

A competitive, CPU-runnable Galcon 2 AI stack featuring:

- **`esparano`'s real Galcon 2 C++ multi-ship physics** (`galcon/sim_core.cpp`, auto-compiled via ctypes) with native `/SEND` and mid-flight `/REDIR` support.
- **Gen 5 Edge-Gated Residual-Edge WDL Transformer** (`galcon/gen5_model.py`, `2.93M` params + fused TorchScript `FastGen5Infer`), operating on exact `1×` canonical-D4 planet/timeline/edge representations (`feature_version=2..4`).
- **Opponent-adaptive multi-ply Search (`Guard75-Minimax80`) & Zero-Search Pure agents** (`galcon/transformer_bot.py`) with drop-in Phil Hassey `gbots pipe` wire-protocol support (`galcon/gbots_client.py`).
- **3,976-game cross-map Bradley-Terry Elo ladders** (`galcon/tournament.py`, `galcon/elo_rating.py`) and paired low-noise promotion gates (`galcon/gate.py`) benchmarked head-to-head against unmodified Lua tournament bots from `esparano/GalconModVault` (`Sparky v1.6`, `Waffle3z-GA`, and `EsparanBot v0.2`).

![Galcon AI Overall Elo Progression](docs/galcon_gen5_elo_progression.svg)

## Champions & Bot Lineup

Both **auto-routed specialist stacks** (loaded by default when `--checkpoint` is omitted) and **single-checkpoint generalists** are included in `checkpoints/`:

| Role / CLI Mode | Checkpoint(s) | Overall BT Elo (`bot:classic=1200`) | Compact `<=10pl` | Standard `11–21pl` | Large `>=22pl` |
|---|---|---:|---:|---:|---:|
| **Default Search (`--bot search`, `w31_search`)** | `galcon_gen5_w24.pt` + `galcon_gen5_w29_pure_c6.pt` policy on `<=10pl` | **1921.4** *(eff. mean)* | **1990.2** (`#1`) | **1984.4** (`#1`) | **1789.7** |
| **Single-Model Search (`w25_search`)** | `galcon_gen5_w24.pt` | **1915.8** (`#1` 3/3) | 1973.2 | **1984.4** (`#1`) | 1789.7 |
| **Default Pure (`--bot transformer`, `w30_pure`, zero search)** | `<=10pl`: `w29_pure_c6.pt` · `11–21pl`: `w30_pure.pt` · `>=22pl`: `w28_pure_lg.pt` | **1843.3 ± 45.2** (`#1` Pure) | **1967.3** (`#3`) | **1901.5** (`#5`) | 1661.0 |
| **Single-Model Pure (`w24_pure`, zero search)** | `galcon_gen5_w24_pure.pt` | **1812.1 ± 44.6** | 1824.5 | 1872.4 | **1739.3** |
| *Lua Boss Reference:* `Sparky v1.6` | Unmodified Lua (`GalconModVault`) | `1759.7 ± 42.5` | 1678.0 | 1781.5 | 1819.6 |
| *Lua Boss Reference:* `Waffle3z-GA` | Unmodified Lua (`GalconModVault`) | `1696.1 ± 41.2` | 1637.0 | 1772.4 | 1679.0 |
| *Lua Boss Reference:* `EsparanBot v0.2` | Unmodified Lua (`GalconModVault`) | `1396.7 ± 33.9` | 1189.7 | 1446.0 | 1554.3 |

![Gen 5 Champions vs Lua Bosses Across All 3 Map Sizes](docs/galcon_gen5_3size_ladders.svg)

## Turn Latency (Single-Threaded CPU vs. Real-Time Play)

Live Galcon 2 / `gbots` runs at **4 ticks/sec (`250 ms/tick`)**. Timings below are measured directly from the official 3,976-game ladder runs on a single CPU thread (`OMP_NUM_THREADS=1`):

| Bot | Compact 6pl (mean / p50 / p95) | Standard 18pl (mean / p50 / p95) | Large 24pl (mean / p50 / p95) | Real-Time Feel |
|---|---:|---:|---:|---|
| **Pure (`w30_pure`)** | `5.5 / 5.2 / 10.9 ms` | `8.6 / 8.3 / 15.2 ms` | `9.2 / 9.1 / 18.3 ms` | Instantaneous (`27–45×` faster than real time) |
| **Search (`w31_search`)** | `18.0 / 12.0 / 40.6 ms` | `43.4 / 40.0 / 129.5 ms` | `113.6 / 100.0 / 329.7 ms` | Well under `250 ms/tick` (`2.2–14×` faster; opening ticks 0–3 on Large 24pl can briefly touch `~330 ms` on 1 thread) |
| *Lua (`Sparky v1.6`)* | `0.37 / 0.24 / 0.57 ms` | `0.69 / 0.55 / 1.43 ms` | `1.03 / 0.73 / 2.13 ms` | Sub-millisecond |

## Key Findings & Why Gen 5 Stops Here on CPU

Across 33 training and search waves (full wave-by-wave log, 3,976-game tables, and ablations in [`galcon/README.md`](galcon/README.md)):

1. **Zero-Search Pure crossed `1843.3` Elo (`+83.6` above Sparky, `+147.2` above Waffle3z):** Unbiased multi-send supervision (`--pos-weight 1.0`), exact on-policy Bernoulli temperature (`--ppo-temp 0.55`), `v3`/`v4` overflow + full-horizon edge features, cross-edge coordination (`ms_coord`), and high-batch size-specialist League PPO lifted Pure from `1513.0` (Gen 3) to `1843.3` at `5.5–9.2 ms/tick`.
2. **Decoupled Specialist Search took `#1` on Compact 6pl (`1990.2`):** Pairing `w24.pt`'s Search-calibrated WDL value head with `w29_pure_c6.pt`'s `+143 Elo` Compact policy delivered a verified `+44.2 ± 38.5 Elo` gain over 480 paired games.
3. **Confirmed Gen 5 CPU Plateau (Waves 32–33):**
   - **Value recalibration (`galcon/val_recal.py`, 77,777 `v4` states):** Training value heads toward Monte-Carlo game outcomes cut offline `MSE` by `-11.6%` to `-55.1%` yet regressed live Search (`-0.7` to `-6.2 pts`) by compressing opening value contrast (`std(v)` `-8%`) and shifting `p_draw`; pure teacher distillation recovered `+4.2 pts` while remaining flat vs. `w24.pt`.
   - **Large 24pl Search (`96`-game paired gates):** `54–57%` of Large 24pl states contain `ETA > 20` fleets invisible to `v2` (`H=20`) `w24.pt`. Every CPU-only intervention (`large_guard_v3 + large_adv_search`, `w19.pt`, and `ens:w24+w19`) gained `+8.3` to `+12.5 pts` vs. Large Sparky while losing `-12.5` to `-16.7 pts` vs. `w28_pure_lg`, netting `+0.0` to `-2.1 pts` overall.

## Gen 6 (Joint Planet+Fleet Transformer) & Google Colab GPU Training

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AClaybrook/galcon/blob/main/notebooks/train_gen6_colab.ipynb)

Gen 6 (`galcon/gen6_model.py`, `galcon/gen6_train.py`) introduces joint Planet+Fleet relational self-attention (`L=3, D=128, H=4, ff=256`, ~821k params/net) with C99 reverse-Dijkstra multi-hop reachability, coordinated target-first `/SEND` + `/REDIR` decoding, a dedicated Redir-OFF specialist slot, and a lightweight `FastGalconCppSim` 1-ply value-guided lookahead wrapper (`gen6_search`).

Held-out calibrated Elo benchmarks (`scripts/eval_arena_elo.py` vs. `esparano/galcon-bot-arena`, `seed_base=40000` / `50000`):

| Mode | `standard26` Redir-ON | `standard26` Redir-OFF | `standard16` Redir-ON | CPU Latency |
|---|---:|---:|---:|---:|
| **`gen6_pure`** (`checkpoints/galcon_gen6_pure.pt`) | **`1592.6 ± 51.5`** *(320g: `1593.6` 40k / `1591.6` 50k)* | **`1640.0 ± 72.7`** *(Rank #3/14)* | **`1163.9 ± 47.6`** *(Rank #6/26)* | `5.1–6.8 ms/t` |
| **`gen6_search`** (`GalconGen6SearchAgent`) | **`1660.7 ± 73.6`** *(Rank #4/14, `89–71`)* | — | — | `13.7–24.9 ms/t` |

### Moving to Google Colab for GPU Training

1. Click **Open in Colab** above (or open `notebooks/train_gen6_colab.ipynb` in Colab) and select `Runtime -> Change runtime type -> L4 GPU` (or `A100` / `T4`).
2. Run all cells — the notebook mounts Google Drive (`/content/drive/MyDrive/galcon_gen6`) for automatic checkpoint/dataset persistence and resume, clones `AClaybrook/galcon` + `esparano/galcon-bot-arena`, runs optional `gen6_search` Expert Iteration + multi-round CUDA Factored-PPO (`--device auto` + TF32 + `spawn` CPU rollout workers), and evaluates on held-out `40000`/`50000` seeds.
3. CLI equivalent on any CUDA machine:

```bash
# Optional AlphaZero Expert Iteration (our own gen6_search -> gen6_pure; zero wafflenn cloning)
python3 -m galcon.gen6_train collect --games 240 --workers 8 --oracle gen6_search:checkpoints/galcon_gen6_pure.pt --noredir-frac 0.0 --s16-frac 0.15 --out outputs/ei_search.npz
python3 -m galcon.gen6_train train_bc --data outputs/ei_search.npz --init checkpoints/galcon_gen6_pure.pt --out checkpoints/gen6_ei.pt --epochs 6 --open-epochs 3 --batch-size 256 --lr 3e-4 --device auto

# Teacher-free Factored-PPO (GPU gradient updates + multi-core CPU C++ rollouts + deterministic 40g greedy gating)
python3 -m galcon.gen6_train train_ppo --init checkpoints/gen6_ei.pt --ref-ckpt checkpoints/galcon_gen6_pure.pt --out checkpoints/gen6_ppo.pt --iters 16 --episodes 64 --workers 8 --lr 3.5e-5 --open-lr-scale 0.0 --ppo-epochs 1 --batch-size 256 --kl-coef 0.10 --temperature 0.45 --noredir-frac 0.0 --s16-frac 0.15 --opponents waffleopt,waffleopt,waffle,sparkyn,hivemind,wafflenn_main --device auto

# Held-out calibrated Elo evaluation
python3 scripts/eval_arena_elo.py --bot gen6 --checkpoint checkpoints/gen6_ppo.pt --arena standard26 --seeds 10 --seed-base 40000 --workers 8
python3 scripts/eval_arena_elo.py --bot gen6_search --checkpoint checkpoints/gen6_ppo.pt --arena standard26 --seeds 10 --seed-base 40000 --workers 8
```

## Setup

```bash
pip install -e ".[dev]"
sudo apt-get install -y lua5.3 g++   # Lua bosses run in a lua5.3 subprocess; the C++ sim auto-compiles
./scripts/fetch_lua_bots.sh          # clones esparano/GalconModVault into external/ (gitignored)
pytest -q tests/test_galcon.py       # full test suite
```

## Common Commands

```bash
# Play locally in your browser (zero extra deps — real 20Hz C++ multi-ship swarm physics + 60fps UI):
python3 -m galcon.play --bot random       # Sandbox (~590 Elo, great for first games)
python3 -m galcon.play --bot easy         # Macro heuristic (~1193 Elo, steady beginner bot)
python3 -m galcon.play --bot medium       # Gen 3 Pure neural (~1513 Elo)
python3 -m galcon.play --bot hard         # Gen 5 3-tier Pure w30_pure (~1843 Elo, 6–9 ms/t)
python3 -m galcon.play --bot expert       # Gen 5 routed Search w31_search (~1921 Elo)
python3 -m galcon.play --bot w24_pure     # Or pick any exact named model alias (--list-bots for all)

# Play through Phil Hassey's gbots CLI (accepts the exact same --bot presets & named model aliases):
./gbots pipe -exec "python3 -m galcon.gbots_client --bot easy"
./gbots pipe -exec "python3 -m galcon.gbots_client --bot w31_search"
./gbots pipe -exec "python3 -m galcon.gbots_client --bot w30_pure"
```

```python
# Direct Python import (works from any working directory after `pip install -e .`):
from galcon import GalconSim, list_bots, load_bot

print(list_bots())               # Difficulty presets + named models (w31_search, w25_search, w30_pure, w24_pure, ...)
bot = load_bot("w24_pure")       # or "random", "easy", "medium", "hard", "expert", "w31_search", "w29_pure_c6", ...
sim = GalconSim.create(seed=42, num_planets=18)
orders = bot(sim, player=1)
```

```bash
# Paired low-noise promotion gate (candidate vs. baseline on identical seeds/seats with 95% CI & disk cache)
python3 -m galcon.gate --arena compact6 \
  --baseline "search:checkpoints/galcon_gen5_w24.pt" \
  --candidate "search:checkpoints/galcon_gen5_w24.pt?policy_compact_checkpoint_path=checkpoints/galcon_gen5_w29_pure_c6.pt&policy_mode=replace" \
  --seeds 48 --workers 2

# Overall cross-map Bradley-Terry leaderboard from persisted JSON ladders
python3 -m galcon.tournament --combine \
  "Compact 6pl=docs/galcon_ladder_compact6.json" \
  "Standard 18pl=docs/galcon_unified_ladder.json" \
  "Large 24pl=docs/galcon_ladder_large24.json"

# Regenerate the README SVG charts from the official JSON ladders
python3 scripts/generate_gen5_charts.py
```

## Provenance & Checkpoint Policy

> **Provenance:** This repo was split out of [`AClaybrook/orbit-wars-lightzero`](https://github.com/AClaybrook/orbit-wars-lightzero) (Galcon state as of `main` @ `5c2d047`, after Wave 25). It starts with fresh git history; the full Galcon commit history, PR discussion (#1–#52), and retired checkpoints (Waves 7–17) remain in that repo.

Only promoted / ladder-roster checkpoints are committed (`tournament.py --resume` needs every roster checkpoint on disk). PPO snapshots, replay buffers (`*.npz`), caches, and logs go in `outputs/` (gitignored).
