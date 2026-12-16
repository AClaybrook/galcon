# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b12` (CHECKPOINT)

- **Updated:** `2026-12-16 08:06:00 UTC` | **Elapsed:** `3.97h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2430.3 +/- 79.3** | #11/43 | 129-0-31 (80.6%) | 19.2 ms/t | wafflenn_im5:15-5 wafflenn:15-5 waffleopt:18-2 waffle:19-1 |
| `pure_26r_50k` | **2435.0 +/- 79.3** | #11/43 | 128-0-32 (80.0%) | 18.8 ms/t | wafflenn_im5:15-5 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1876.6 +/- 51.8** | #13/55 | 94-12-22 (78.1%) | 15.9 ms/t | wafflenn_im5:7-7 wafflenn:14-2 waffleopt:15-0 waffle:14-0 hivemind:14-0 |
| `search_26r_40k` | **2483.1 +/- 80.6** | #7/43 | 134-0-26 (83.8%) | 68.1 ms/t | wafflenn_im5:16-4 wafflenn:16-4 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2422.5 +/- 79.1** | #11/43 | 128-0-32 (80.0%) | 67.1 ms/t | wafflenn_im5:13-7 wafflenn:16-4 waffleopt:20-0 waffle:17-3 |

### Wave `g87d_b12` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+62`, `wo t30=+112`), `midgame_passive=False` (`wn mid rdr/t=3.59`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 16-0-0 (229t) | 11%/1.41/0.99 (opp 9%/1.30/2.38) | 3%/2.05/3.59 (opp 18%/0.68/4.79) | +53 | +62 (`+0.71`) | +24 |
| `arena:waffleopt` | 15-0-1 (204t) | 11%/1.48/1.16 (opp 6%/0.95/1.66) | 3%/1.76/3.15 (opp 11%/1.04/1.22) | +50 | +102 (`+0.86`) | +123 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`4.7%` / mid=`5.9%` | `fl_redir_p`=`19.6%`
- **Value:** `val_mse`=`0.4862` | `sign_acc`=`77.3%` | `bias`=`-0.015`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g87d_b1` | selfplay | 23,240 | 2409.3 (2403.0/2415.7) | 2468.7 | 1829.4 | H2H_BLOCKED |
| `g87d_b2` | selfplay | 46,480 | 2356.3 (2311.5/2401.1) | 2389.7 | 1787.0 | H2H_BLOCKED |
| `g87d_b3` | selfplay | 69,720 | 2404.5 (2355.7/2453.3) | 2463.1 | 1879.3 | CHECKPOINT |
| `g87d_b4` | selfplay | 92,960 | 2440.8 (2383.9/2497.7) | 2482.6 | 1845.3 | NEW_BEST |
| `g87d_b5` | selfplay | 116,200 | 2508.2 (2554.5/2461.9) | 2556.1 | 1967.8 | PR_OPEN |
| `g87d_b6` | selfplay | 139,440 | 2549.4 (2529.4/2569.4) | 2562.6 | 1860.7 | PR_OPEN |
| `g87d_b7` | selfplay | 162,680 | 2554.2 (2611.0/2497.4) | 2605.9 | 1908.8 | NEW_BEST |
| `g87d_b8` | selfplay | 185,920 | 2523.3 (2536.6/2510.0) | 0.0 | 1908.4 | CHECKPOINT |
| `g87d_b9` | selfplay | 209,160 | 2464.2 (2494.5/2434.0) | 2510.6 | 1864.7 | CHECKPOINT |
| `g87d_b10` | selfplay | 232,400 | 2527.9 (2542.9/2512.8) | 2535.9 | 1902.2 | CHECKPOINT |
| `g87d_b11` | selfplay | 240,000 | 2460.5 (2478.8/2442.2) | 2552.1 | 1979.5 | CHECKPOINT |
| `g87d_b12` | selfplay | 247,600 | 2432.7 (2430.3/2435.0) | 2452.8 | 1876.6 | CHECKPOINT |
