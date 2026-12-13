# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b2` (H2H_BLOCKED)

- **Updated:** `2026-12-13 12:28:18 UTC` | **Elapsed:** `3.10h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2311.5 +/- 75.8** | #10/31 | 115-2-43 (72.5%) | 26.4 ms/t | wafflenn_im5:16-4 wafflenn:15-5 waffleopt:20-0 waffle:20-0 |
| `pure_26r_50k` | **2401.1 +/- 77.4** | #9/31 | 128-0-32 (80.0%) | 30.1 ms/t | wafflenn_im5:15-5 wafflenn:19-1 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1787.0 +/- 47.3** | #12/43 | 83-16-29 (71.1%) | 13.8 ms/t | wafflenn_im5:8-6 wafflenn:13-3 waffleopt:14-0 waffle:14-0 hivemind:9-3 |
| `search_26r_40k` | **2356.6 +/- 76.5** | #9/31 | 123-0-37 (76.9%) | 117.3 ms/t | wafflenn_im5:14-6 wafflenn:16-4 waffleopt:19-1 waffle:20-0 |
| `search_26r_50k` | **2422.8 +/- 77.9** | #5/31 | 131-0-29 (81.9%) | 122.3 ms/t | wafflenn_im5:15-5 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |

### Wave `g87d_b2` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+34`, `wo t30=+45`), `midgame_passive=False` (`wn mid rdr/t=0.90`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 12-0-4 (221t) | 19%/1.11/0.81 (opp 14%/0.90/1.82) | 3%/1.44/0.90 (opp 28%/0.69/2.75) | -8 | +34 (`+0.06`) | -4 |
| `arena:waffleopt` | 16-0-0 (200t) | 17%/1.27/0.99 (opp 6%/0.88/1.69) | 4%/1.48/1.13 (opp 19%/0.82/1.20) | +6 | +100 (`+0.67`) | +68 |

### Gen 8.5 Flight Recorder (`CRITICAL`)
- **Opening:** deadlocks=`1/20` | t0_send=`95%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`2.9%` / mid=`14.5%` | `fl_redir_p`=`5.8%`
- **Value:** `val_mse`=`0.4801` | `sign_acc`=`81.8%` | `bias`=`-0.053`
- **Alarms:** CRITICAL: tick0_deadlocks=1 seeds=[40007]

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g87d_b1` | selfplay | 23,240 | 2409.3 (2403.0/2415.7) | 2468.7 | 1829.4 | H2H_BLOCKED |
| `g87d_b2` | selfplay | 46,480 | 2356.3 (2311.5/2401.1) | 2389.7 | 1787.0 | H2H_BLOCKED |
