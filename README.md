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

## Gen 6.5 (Joint Planet+Fleet Transformer) & Google Colab GPU Training

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AClaybrook/galcon/blob/main/notebooks/train_gen6_colab.ipynb)

Gen 6.5 (`galcon/gen6_model.py`, `galcon/gen6_train.py`, `galcon/gen6_diagnostics.py`) scales the Joint Planet+Fleet relational self-attention transformer to **`L=5, D=192, H=6, ff=384` (`2.58M` params/net, stored compactly as `12.04 MB` fp16 at `checkpoints/galcon_gen6_pure.pt`)** with C99 reverse-Dijkstra multi-hop reachability, coordinated target-first `/SEND` + `/REDIR` decoding, dedicated opening + Redir-OFF specialist slots, and a redirect-aware `FastGalconCppSim` 1-ply value-guided lookahead wrapper (`gen6_search`).

Held-out calibrated Elo benchmarks (`scripts/eval_arena_elo.py` vs. `esparano/galcon-bot-arena`, `seed_base=40000` / `50000`, Wave `v44`):

| Mode | `standard26` Redir-ON (320g avg) | `standard26` Redir-OFF (`40k`) | `standard16` Redir-ON (`40k`) | Latency (1-CPU) |
|---|---:|---:|---:|---:|
| **`gen6_pure`** (`checkpoints/galcon_gen6_pure.pt`, Wave `v44`) | **`1679.1`** *(Rank `#3/14`: `1683.2` 40k / `1674.9` 50k; `16-24` vs `waffleopt`, `29-11` vs `waffle`, `38-2` vs `counter`)* | **`1636.3 ± 72.7`** *(Rank `#3/14`, beats `wafflenn_main` & `waffleopt`)* | **`1214.0 ± 43.2`** *(Rank `#6/26`, `8-8` vs `waffleopt`, `13-3` vs `waffle`)* | `~11 ms/t` (`7.0 ms/t` Redir-OFF) |
| **`gen6_search`** (`GalconGen6SearchAgent`, Wave `v44`) | **`1822.0`** *(Rank `#3/14` on both: **`1830.1`** 40k / **`1814.0`** 50k; `27-13` vs `waffleopt`, `34-6` vs `waffle`, `31-9` vs `sparkyn`, `38-2` vs `counter`, `40-0` vs `sparky`)* | — | — | `~39 ms/t` (`~17 ms/t` Xeon) |

## Gen 7 (GPU-Batched PFSP Pure Self-Play League — Track A)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AClaybrook/galcon/blob/main/notebooks/train_gen7_colab.ipynb)

Gen 7 (`galcon/gen7_model.py`, `galcon/gen7_vec_env.py`, `galcon/gen7_train.py`, `configs/colab_gen7_dials.json`) breaks through the Gen 6.5 local optimum via pure self-play RL (zero neural opponent distillation):

- **Dedicated `[CLS]` Global Token + Exact Physics Calibration:** Prepends a zero-distance `[CLS]` global token in self-attention (eliminating fleet-count dilution in `hold_head` / `pct_head` / WDL critic), calibrates swarm arrival spread (`_SWARM_SHAPE_K = 1.75`) and 1-tick relay hop overhead (`_HOP_OVERHEAD = 0.25`) to exact Galcon 2 physics, removes Gen 6's passive hold/redirect thresholds, and decodes actions with `MarginTarget` (hold iff `P(HOLD) >= 0.50`).
- **20–50× Higher Throughput via Lockstep C++17 Batch Envs + GPU Inference:** Native multi-threaded C++17 `SimBatchPool` (`sim_extract_gen7_batch` + `sim_batch_step_gen7` in `galcon/sim_core.cpp`) steps `96–192` simultaneous games in lockstep while running a lean **`3L / D=128 / H=4 / ff=256` (`789K` params, `~1.6 MB` fp16)** backbone in large `bf16` CUDA batches for both learner and grouped PFSP snapshots.
- **Un-leashed PFSP League + Cross-Session Persistence:** Mixes live self-play (both seats training), Prioritized Fictitious Self-Play (`p_k ~ (1 - wr_k)^2 + 0.05`) against a persistent 24-snapshot league pool, and algorithmic sparring anchors (`waffleopt`, `waffle`, `sparkyn`, `counter`, `hivemind`) with policy-invariant PBRS + Stage 2 full-LR opening specialist (`t < 10.0s`).

```bash
# Stage 1: GPU-Batched PFSP Pure Self-Play League (cold-start or auto-resumed from --league-dir)
python3 -m galcon.gen7_train train_selfplay --out checkpoints/galcon_gen7_pure.pt --league-dir outputs/gen7_league --envs 192 --cpp-threads 24 --iters 40 --batch-size 1024 --anchor-episodes 32 --device auto

# Stage 2: Dedicated Opening Specialist (t < 10.0s) at full LR with frozen main_model
python3 -m galcon.gen7_train train_opening --init checkpoints/galcon_gen7_pure.pt --out checkpoints/galcon_gen7_pure.pt --league-dir outputs/gen7_league --envs 192 --cpp-threads 24 --iters 40 --device auto

# Held-out calibrated Elo evaluation
python3 scripts/eval_arena_elo.py --bot gen7 --checkpoint checkpoints/galcon_gen7_pure.pt --arena standard26 --seeds 10 --seed-base 40000 --workers 32
python3 scripts/eval_arena_elo.py --bot gen7_search --checkpoint checkpoints/galcon_gen7_pure.pt --arena standard26 --seeds 10 --seed-base 40000 --workers 32
```

### Moving to Google Colab for GPU Training

1. Click **Open in Colab** above (or open `notebooks/train_gen6_colab.ipynb` in Colab) and select `Runtime -> Change runtime type -> G4 GPU` (auto-scales to `A100` / `L4` / `T4`).
2. Add a scoped fine-grained GitHub PAT (`Contents: R&W`, `Pull requests: R&W`) in Colab **Secrets (`🔑`)** as `GITHUB_TOKEN` with **Notebook access: ON**, then click **Runtime -> Run all** — the notebook hot-reloads live dials from `configs/colab_gen6_dials.json` (`colab/dials` branch or `main`) before every wave, chains gated `gen6_search@<t>` EI + patience-gated `bf16` Factored-PPO waves, runs automated tick-by-tick diagnostics (`galcon/gen6_diagnostics.py`), pushes lightweight per-wave reports to `colab/telemetry`, and opens Draft PRs (`colab/gen6-vN -> main`) whenever a wave beats `main`.
3. CLI equivalent on any CUDA machine:

```bash
# Optional AlphaZero Expert Iteration (our own gen6_search -> gen6_pure; zero wafflenn cloning)
python3 -m galcon.gen6_train collect --games 960 --workers 32 --oracle gen6_search@2.0:checkpoints/galcon_gen6_pure.pt --noredir-frac 0.0 --s16-frac 0.15 --out outputs/ei_search.npz
python3 -m galcon.gen6_train train_bc --data outputs/ei_search.npz --init checkpoints/galcon_gen6_pure.pt --out checkpoints/gen6_ei.pt --epochs 3 --open-epochs 2 --batch-size 512 --lr 8e-5 --device auto

# Teacher-free Factored-PPO (bf16 GPU updates + persistent CPU C++ rollout pool + 96g greedy gating + patience early-stop)
python3 -m galcon.gen6_train train_ppo --init checkpoints/gen6_ei.pt --ref-ckpt checkpoints/gen6_ei.pt --out checkpoints/gen6_ppo.pt --iters 14 --episodes 128 --workers 32 --lr 2.0e-5 --open-lr-scale 0.30 --ppo-epochs 2 --batch-size 512 --kl-coef 0.15 --target-kl 0.15 --max-kl 0.45 --patience 5 --temperature 0.45 --noredir-frac 0.0 --s16-frac 0.18 --opponents waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn --device auto

# Held-out calibrated Elo evaluation & tick-by-tick wave diagnostics
python3 scripts/eval_arena_elo.py --bot gen6 --checkpoint checkpoints/gen6_ppo.pt --arena standard26 --seeds 10 --seed-base 40000 --workers 32
python3 scripts/eval_arena_elo.py --bot gen6_search --checkpoint checkpoints/gen6_ppo.pt --arena standard26 --seeds 10 --seed-base 40000 --workers 32
python3 -m galcon.gen6_diagnostics --ckpt checkpoints/gen6_ppo.pt --tag local --workers 8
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
python3 -m galcon.play --bot gen6_pure    # Gen 6.5 Pure neural (v44, 1679.1 arena Elo, ~11 ms/t)
python3 -m galcon.play --bot gen6_search  # Gen 6.5 1-ply Search (v44, 1822.0 arena Elo, ~39 ms/t)
python3 -m galcon.play --bot gen7_pure    # Gen 7 PFSP Self-Play Pure neural (~3-4 ms/t)
python3 -m galcon.play --bot random       # Sandbox (~590 Elo, great for first games)
python3 -m galcon.play --bot easy         # Macro heuristic (~1193 Elo, steady beginner bot)
python3 -m galcon.play --bot medium       # Gen 3 Pure neural (~1513 Elo)
python3 -m galcon.play --bot hard         # Gen 5 3-tier Pure w30_pure (~1843 Elo, 6–9 ms/t)
python3 -m galcon.play --bot expert       # Gen 5 routed Search w31_search (~1921 Elo)
python3 -m galcon.play --bot w24_pure     # Or pick any exact named model alias (--list-bots for all)

# Play through Phil Hassey's gbots CLI (accepts the exact same --bot presets & named model aliases):
./gbots pipe -exec "python3 -m galcon.gbots_client --bot gen6_pure"
./gbots pipe -exec "python3 -m galcon.gbots_client --bot gen6_search"
./gbots pipe -exec "python3 -m galcon.gbots_client --bot w31_search"
./gbots pipe -exec "python3 -m galcon.gbots_client --bot w30_pure"
```

```python
# Direct Python import (works from any working directory after `pip install -e .`):
from galcon import GalconSim, list_bots, load_bot

print(list_bots())               # Difficulty presets + named models (gen6_pure, gen6_search, w31_search, w30_pure, ...)
bot = load_bot("gen6_pure")      # or "gen6_search", "w31_search", "w30_pure", "easy", ...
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
