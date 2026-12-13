# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b6` (PR_OPEN)

- **Updated:** `2026-12-13 19:23:03 UTC` | **Elapsed:** `3.44h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2529.4 +/- 81.8** | #2/31 | 142-0-18 (88.8%) | 26.7 ms/t | wafflenn_im5:18-2 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |
| `pure_26r_50k` | **2569.4 +/- 83.7** | #1/31 | 145-0-15 (90.6%) | 29.6 ms/t | wafflenn_im5:18-2 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1860.7 +/- 49.3** | #9/43 | 91-16-21 (77.3%) | 13.9 ms/t | wafflenn_im5:12-2 wafflenn:15-1 waffleopt:14-0 waffle:14-0 hivemind:11-1 |
| `search_26r_40k` | **2556.7 +/- 83.0** | #1/31 | 144-0-16 (90.0%) | 109.4 ms/t | wafflenn_im5:17-3 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2568.5 +/- 83.7** | #1/31 | 145-0-15 (90.6%) | 115.9 ms/t | wafflenn_im5:18-2 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |

### Wave `g87d_b6` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+80`, `wo t30=+81`), `midgame_passive=False` (`wn mid rdr/t=0.99`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 13-0-3 (230t) | 25%/1.00/0.46 (opp 8%/1.33/1.98) | 9%/1.28/0.99 (opp 35%/0.70/3.00) | +48 | +80 (`+0.54`) | -1 |
| `arena:waffleopt` | 16-0-0 (238t) | 29%/0.94/0.54 (opp 6%/0.94/1.39) | 10%/1.35/0.70 (opp 15%/0.93/0.93) | +46 | +75 (`+0.68`) | +112 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`3.5%` / mid=`13.8%` | `fl_redir_p`=`3.1%`
- **Value:** `val_mse`=`0.4925` | `sign_acc`=`84.9%` | `bias`=`-0.022`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g87d_b1` | selfplay | 23,240 | 2409.3 (2403.0/2415.7) | 2468.7 | 1829.4 | H2H_BLOCKED |
| `g87d_b2` | selfplay | 46,480 | 2356.3 (2311.5/2401.1) | 2389.7 | 1787.0 | H2H_BLOCKED |
| `g87d_b3` | selfplay | 69,720 | 2404.5 (2355.7/2453.3) | 2463.1 | 1879.3 | CHECKPOINT |
| `g87d_b4` | selfplay | 92,960 | 2440.8 (2383.9/2497.7) | 2482.6 | 1845.3 | NEW_BEST |
| `g87d_b5` | selfplay | 116,200 | 2508.2 (2554.5/2461.9) | 2556.1 | 1967.8 | PR_OPEN |
| `g87d_b6` | selfplay | 139,440 | 2549.4 (2529.4/2569.4) | 2562.6 | 1860.7 | PR_OPEN |
