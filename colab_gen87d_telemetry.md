# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b8` (CHECKPOINT)

- **Updated:** `2026-12-13 22:11:11 UTC` | **Elapsed:** `2.78h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2536.6 +/- 82.3** | #2/31 | 143-0-17 (89.4%) | 25.9 ms/t | wafflenn_im5:19-1 wafflenn:19-1 waffleopt:17-3 waffle:20-0 |
| `pure_26r_50k` | **2510.0 +/- 80.8** | #2/31 | 140-0-20 (87.5%) | 28.7 ms/t | wafflenn_im5:17-3 wafflenn:19-1 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1908.4 +/- 51.1** | #8/43 | 98-12-18 (81.2%) | 13.8 ms/t | wafflenn_im5:11-3 wafflenn:14-2 waffleopt:14-0 waffle:14-0 hivemind:12-2 |

### Wave `g87d_b8` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+50`, `wo t30=+84`), `midgame_passive=False` (`wn mid rdr/t=1.12`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 15-0-1 (217t) | 40%/0.76/0.42 (opp 17%/1.30/1.53) | 13%/1.12/1.12 (opp 33%/0.57/3.28) | +7 | +50 (`+0.49`) | +71 |
| `arena:waffleopt` | 13-0-3 (210t) | 39%/0.88/0.36 (opp 7%/1.00/1.14) | 16%/0.98/0.82 (opp 18%/0.95/0.92) | +44 | +91 (`+0.62`) | +96 |

### Gen 8.5 Flight Recorder (`CRITICAL`)
- **Opening:** deadlocks=`1/20` | t0_send=`95%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`7.6%` / mid=`15.2%` | `fl_redir_p`=`2.9%`
- **Value:** `val_mse`=`0.5297` | `sign_acc`=`84.9%` | `bias`=`-0.009`
- **Alarms:** CRITICAL: tick0_deadlocks=1 seeds=[40007]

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
