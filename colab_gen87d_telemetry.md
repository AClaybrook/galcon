# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b4` (NEW_BEST)

- **Updated:** `2026-12-13 15:55:59 UTC` | **Elapsed:** `3.42h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2383.9 +/- 77.0** | #9/31 | 126-0-34 (78.8%) | 27.4 ms/t | wafflenn_im5:15-5 wafflenn:16-4 waffleopt:20-0 waffle:20-0 |
| `pure_26r_50k` | **2497.7 +/- 80.4** | #2/31 | 139-0-21 (86.9%) | 30.8 ms/t | wafflenn_im5:18-2 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1845.3 +/- 48.8** | #10/43 | 90-15-23 (76.2%) | 14.1 ms/t | wafflenn_im5:11-3 wafflenn:15-1 waffleopt:15-0 waffle:14-0 hivemind:10-2 |
| `search_26r_40k` | **2478.3 +/- 79.6** | #3/31 | 137-0-23 (85.6%) | 124.0 ms/t | wafflenn_im5:17-3 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2486.9 +/- 79.9** | #3/31 | 138-0-22 (86.2%) | 129.5 ms/t | wafflenn_im5:15-5 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |

### Wave `g87d_b4` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+61`, `wo t30=+82`), `midgame_passive=False` (`wn mid rdr/t=1.96`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 12-0-4 (240t) | 15%/1.20/1.04 (opp 10%/1.07/1.67) | 3%/1.77/1.96 (opp 25%/0.59/3.53) | -6 | +61 (`+0.20`) | +65 |
| `arena:waffleopt` | 16-0-0 (198t) | 13%/1.56/1.17 (opp 8%/0.87/1.58) | 1%/1.77/2.03 (opp 22%/0.76/1.19) | +22 | +132 (`+0.79`) | +160 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`3.8%` / mid=`11.7%` | `fl_redir_p`=`9.3%`
- **Value:** `val_mse`=`0.5041` | `sign_acc`=`89.4%` | `bias`=`+0.002`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g87d_b1` | selfplay | 23,240 | 2409.3 (2403.0/2415.7) | 2468.7 | 1829.4 | H2H_BLOCKED |
| `g87d_b2` | selfplay | 46,480 | 2356.3 (2311.5/2401.1) | 2389.7 | 1787.0 | H2H_BLOCKED |
| `g87d_b3` | selfplay | 69,720 | 2404.5 (2355.7/2453.3) | 2463.1 | 1879.3 | CHECKPOINT |
| `g87d_b4` | selfplay | 92,960 | 2440.8 (2383.9/2497.7) | 2482.6 | 1845.3 | NEW_BEST |
