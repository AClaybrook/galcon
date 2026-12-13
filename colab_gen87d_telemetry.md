# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b9` (CHECKPOINT)

- **Updated:** `2026-12-13 23:40:56 UTC` | **Elapsed:** `4.27h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2494.5 +/- 80.3** | #2/31 | 139-0-21 (86.9%) | 27.4 ms/t | wafflenn_im5:17-3 wafflenn:17-3 waffleopt:20-0 waffle:19-1 |
| `pure_26r_50k` | **2434.0 +/- 78.2** | #5/31 | 132-0-28 (82.5%) | 28.9 ms/t | wafflenn_im5:13-7 wafflenn:19-1 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1864.7 +/- 49.4** | #9/43 | 93-12-23 (77.3%) | 13.4 ms/t | wafflenn_im5:8-6 wafflenn:16-0 waffleopt:14-0 waffle:14-0 hivemind:14-0 |
| `search_26r_40k` | **2476.6 +/- 79.6** | #3/31 | 137-0-23 (85.6%) | 118.3 ms/t | wafflenn_im5:16-4 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2544.7 +/- 82.4** | #2/31 | 143-0-17 (89.4%) | 122.3 ms/t | wafflenn_im5:16-4 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |

### Wave `g87d_b9` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+20`, `wo t30=+117`), `midgame_passive=False` (`wn mid rdr/t=4.12`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 13-0-3 (232t) | 22%/1.16/0.65 (opp 16%/1.37/1.52) | 4%/1.62/4.12 (opp 26%/0.71/3.49) | +35 | +20 (`+0.36`) | +17 |
| `arena:waffleopt` | 16-0-0 (218t) | 23%/1.38/0.88 (opp 6%/0.87/1.63) | 4%/1.48/7.17 (opp 21%/0.79/1.22) | +37 | +121 (`+0.73`) | +108 |

### Gen 8.5 Flight Recorder (`WARNING`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`7.2%` / mid=`13.7%` | `fl_redir_p`=`36.9%`
- **Value:** `val_mse`=`0.5009` | `sign_acc`=`84.9%` | `bias`=`-0.046`
- **Alarms:** WARNING: redirect_spam (sec_fleet_fire_mid=0.369 > 0.35)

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
