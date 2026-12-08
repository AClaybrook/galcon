# Gen 8 AR Edge-Bias + Online ExIt Telemetry - `gen8_b2` (NEW_BEST)

- **Updated:** `2026-12-08 06:01:27 UTC` | **Elapsed:** `1.08h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1452.8 +/- 73.2** | #7/15 | 42-0-118 (26.2%) | 15.5 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:5-15 waffle:3-17 counter:14-6 |
| `pure_26r_50k` | **1355.9 +/- 74.6** | #9/15 | 30-0-130 (18.8%) | 15.7 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:3-17 waffle:2-18 counter:13-7 |
| `pure_16r_40k` | **883.6 +/- 55.3** | #19/27 | 15-0-113 (11.7%) | 13.8 ms/t | wafflenn_im5:0-16 wafflenn:0-16 waffleopt:3-13 waffle:0-16 hivemind:2-14 |

### Gen 8 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`80%`
- **Gate & Redir:** `P(HOLD)` open=`13.6%` / mid=`6.6%` | `fl_redir_p`=`11.8%`
- **Value:** `val_mse`=`0.2374` | `sign_acc`=`92.9%` | `bias`=`+0.216`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen8_b1` | 3,120 | 1248.4 (1289.1/1207.8) | 0.0 | 868.6 | NEW_BEST |
| `gen8_b2` | 6,240 | 1404.3 (1452.8/1355.9) | 0.0 | 883.6 | NEW_BEST |
