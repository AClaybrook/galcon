# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b5` (PR_OPEN)

- **Updated:** `2026-12-13 17:43:51 UTC` | **Elapsed:** `1.79h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2554.5 +/- 83.0** | #2/31 | 144-0-16 (90.0%) | 30.2 ms/t | wafflenn_im5:19-1 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |
| `pure_26r_50k` | **2461.9 +/- 79.0** | #5/31 | 135-0-25 (84.4%) | 31.8 ms/t | wafflenn_im5:16-4 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1967.8 +/- 54.1** | #3/43 | 102-14-12 (85.2%) | 17.3 ms/t | wafflenn_im5:12-2 wafflenn:15-1 waffleopt:14-0 waffle:14-0 hivemind:13-1 |
| `search_26r_40k` | **2611.6 +/- 86.5** | #1/31 | 148-0-12 (92.5%) | 123.7 ms/t | wafflenn_im5:17-3 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2500.6 +/- 80.4** | #2/31 | 139-0-21 (86.9%) | 129.9 ms/t | wafflenn_im5:16-4 wafflenn:19-1 waffleopt:20-0 waffle:20-0 |

### Wave `g87d_b5` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+65`, `wo t30=+79`), `midgame_passive=False` (`wn mid rdr/t=2.34`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 16-0-0 (240t) | 23%/1.26/0.55 (opp 8%/1.42/2.14) | 4%/2.30/2.34 (opp 16%/0.74/5.42) | +51 | +65 (`+0.61`) | +55 |
| `arena:waffleopt` | 16-0-0 (227t) | 30%/1.08/0.68 (opp 6%/0.99/1.70) | 3%/2.08/1.74 (opp 11%/1.07/0.87) | +57 | +113 (`+0.88`) | +104 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`3.9%` / mid=`12.5%` | `fl_redir_p`=`20.6%`
- **Value:** `val_mse`=`0.4461` | `sign_acc`=`87.9%` | `bias`=`+0.000`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g87d_b1` | selfplay | 23,240 | 2409.3 (2403.0/2415.7) | 2468.7 | 1829.4 | H2H_BLOCKED |
| `g87d_b2` | selfplay | 46,480 | 2356.3 (2311.5/2401.1) | 2389.7 | 1787.0 | H2H_BLOCKED |
| `g87d_b3` | selfplay | 69,720 | 2404.5 (2355.7/2453.3) | 2463.1 | 1879.3 | CHECKPOINT |
| `g87d_b4` | selfplay | 92,960 | 2440.8 (2383.9/2497.7) | 2482.6 | 1845.3 | NEW_BEST |
| `g87d_b5` | selfplay | 116,200 | 2508.2 (2554.5/2461.9) | 2556.1 | 1967.8 | PR_OPEN |
