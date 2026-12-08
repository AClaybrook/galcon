# Gen 8 AR Edge-Bias + Online ExIt Telemetry - `gen8_b4` (CHECKPOINT)

- **Updated:** `2026-12-08 07:21:01 UTC` | **Elapsed:** `2.41h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1288.3 +/- 76.2** | #9/15 | 23-0-137 (14.4%) | 15.3 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:4-16 waffle:1-19 counter:3-17 |
| `pure_26r_50k` | **1337.9 +/- 75.0** | #9/15 | 28-0-132 (17.5%) | 15.2 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:2-18 waffle:3-17 counter:3-17 |
| `pure_16r_40k` | **961.0 +/- 50.4** | #19/27 | 21-0-107 (16.4%) | 12.8 ms/t | wafflenn_im5:0-16 wafflenn:0-16 waffleopt:2-14 waffle:2-14 hivemind:2-14 |

### Gen 8 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`19.4%` / mid=`6.1%` | `fl_redir_p`=`17.0%`
- **Value:** `val_mse`=`0.3177` | `sign_acc`=`90.8%` | `bias`=`+0.293`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen8_b1` | 3,120 | 1248.4 (1289.1/1207.8) | 0.0 | 868.6 | NEW_BEST |
| `gen8_b2` | 6,240 | 1404.3 (1452.8/1355.9) | 0.0 | 883.6 | NEW_BEST |
| `gen8_b3` | 9,360 | 1412.8 (1436.9/1388.6) | 0.0 | 884.3 | NEW_BEST |
| `gen8_b4` | 12,480 | 1313.1 (1288.3/1337.9) | 0.0 | 961.0 | CHECKPOINT |
