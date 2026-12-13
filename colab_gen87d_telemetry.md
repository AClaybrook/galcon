# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b3` (CHECKPOINT)

- **Updated:** `2026-12-13 14:14:51 UTC` | **Elapsed:** `1.74h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2355.7 +/- 76.5** | #9/31 | 123-0-37 (76.9%) | 27.6 ms/t | wafflenn_im5:12-8 wafflenn:19-1 waffleopt:18-2 waffle:19-1 |
| `pure_26r_50k` | **2453.3 +/- 78.9** | #5/31 | 135-0-25 (84.4%) | 29.3 ms/t | wafflenn_im5:12-8 wafflenn:18-2 waffleopt:19-1 waffle:20-0 |
| `pure_16r_40k` | **1879.3 +/- 50.0** | #9/43 | 94-14-20 (78.9%) | 16.6 ms/t | wafflenn_im5:10-4 wafflenn:13-3 waffleopt:14-0 waffle:14-0 hivemind:12-2 |
| `search_26r_40k` | **2437.3 +/- 78.4** | #5/31 | 133-0-27 (83.1%) | 116.5 ms/t | wafflenn_im5:14-6 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2488.9 +/- 80.0** | #3/31 | 138-0-22 (86.2%) | 119.7 ms/t | wafflenn_im5:15-5 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |

### Wave `g87d_b3` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+41`, `wo t30=+88`), `midgame_passive=False` (`wn mid rdr/t=1.31`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 15-0-1 (232t) | 16%/0.87/0.76 (opp 12%/1.21/1.55) | 3%/0.85/1.31 (opp 20%/0.73/4.16) | +6 | +41 (`+0.37`) | +37 |
| `arena:waffleopt` | 14-0-2 (226t) | 12%/0.87/0.83 (opp 5%/0.98/1.41) | 4%/0.74/1.47 (opp 17%/0.96/0.88) | +32 | +68 (`+0.65`) | +64 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`1.9%` / mid=`12.6%` | `fl_redir_p`=`3.3%`
- **Value:** `val_mse`=`0.4392` | `sign_acc`=`86.4%` | `bias`=`-0.002`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g87d_b1` | selfplay | 23,240 | 2409.3 (2403.0/2415.7) | 2468.7 | 1829.4 | H2H_BLOCKED |
| `g87d_b2` | selfplay | 46,480 | 2356.3 (2311.5/2401.1) | 2389.7 | 1787.0 | H2H_BLOCKED |
| `g87d_b3` | selfplay | 69,720 | 2404.5 (2355.7/2453.3) | 2463.1 | 1879.3 | CHECKPOINT |
