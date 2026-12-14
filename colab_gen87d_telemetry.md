# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b10` (CHECKPOINT)

- **Updated:** `2026-12-14 01:47:07 UTC` | **Elapsed:** `2.09h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2542.9 +/- 82.3** | #2/31 | 143-0-17 (89.4%) | 30.1 ms/t | wafflenn_im5:17-3 wafflenn:19-1 waffleopt:20-0 waffle:20-0 |
| `pure_26r_50k` | **2512.8 +/- 80.9** | #2/31 | 140-0-20 (87.5%) | 30.5 ms/t | wafflenn_im5:18-2 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1902.2 +/- 50.8** | #8/43 | 96-14-18 (80.5%) | 15.6 ms/t | wafflenn_im5:9-5 wafflenn:14-2 waffleopt:14-0 waffle:14-0 hivemind:14-0 |
| `search_26r_40k` | **2570.2 +/- 83.7** | #1/31 | 145-0-15 (90.6%) | 116.4 ms/t | wafflenn_im5:18-2 wafflenn:19-1 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2501.6 +/- 80.4** | #2/31 | 139-0-21 (86.9%) | 120.7 ms/t | wafflenn_im5:18-2 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |

### Wave `g87d_b10` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+62`, `wo t30=+104`), `midgame_passive=False` (`wn mid rdr/t=1.72`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 15-0-1 (227t) | 19%/1.01/0.62 (opp 9%/1.31/1.96) | 6%/1.90/1.72 (opp 22%/0.62/4.33) | +57 | +62 (`+0.45`) | +72 |
| `arena:waffleopt` | 16-0-0 (196t) | 22%/1.16/0.60 (opp 9%/0.92/1.58) | 6%/1.60/1.85 (opp 32%/0.66/0.84) | +39 | +154 (`+0.77`) | +173 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`3.2%` / mid=`10.8%` | `fl_redir_p`=`10.1%`
- **Value:** `val_mse`=`0.5110` | `sign_acc`=`82.6%` | `bias`=`-0.019`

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
