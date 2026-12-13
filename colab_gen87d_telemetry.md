# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b7` (NEW_BEST)

- **Updated:** `2026-12-13 20:56:38 UTC` | **Elapsed:** `1.53h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2611.0 +/- 86.5** | #1/31 | 148-0-12 (92.5%) | 28.1 ms/t | wafflenn_im5:17-3 wafflenn:19-1 waffleopt:20-0 waffle:19-1 |
| `pure_26r_50k` | **2497.4 +/- 80.4** | #2/31 | 139-0-21 (86.9%) | 29.6 ms/t | wafflenn_im5:17-3 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1908.8 +/- 51.2** | #8/43 | 97-14-17 (81.2%) | 15.1 ms/t | wafflenn_im5:11-3 wafflenn:12-4 waffleopt:13-1 waffle:14-0 hivemind:14-0 |
| `search_26r_40k` | **2613.2 +/- 86.5** | #1/31 | 148-0-12 (92.5%) | 112.3 ms/t | wafflenn_im5:18-2 wafflenn:19-1 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2598.7 +/- 85.5** | #1/31 | 147-0-13 (91.9%) | 120.6 ms/t | wafflenn_im5:20-0 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |

### Wave `g87d_b7` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+84`, `wo t30=+114`), `midgame_passive=False` (`wn mid rdr/t=1.73`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 15-0-1 (230t) | 28%/1.04/0.58 (opp 9%/1.23/1.93) | 7%/1.71/1.73 (opp 26%/0.64/3.26) | +13 | +84 (`+0.44`) | +37 |
| `arena:waffleopt` | 16-0-0 (222t) | 31%/1.23/0.72 (opp 8%/0.94/1.29) | 6%/1.49/1.87 (opp 18%/0.81/0.85) | +46 | +89 (`+0.64`) | +97 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`5.9%` / mid=`12.9%` | `fl_redir_p`=`6.3%`
- **Value:** `val_mse`=`0.4880` | `sign_acc`=`84.1%` | `bias`=`-0.009`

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
