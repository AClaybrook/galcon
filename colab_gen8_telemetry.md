# Gen 8 AR Edge-Bias + Online ExIt Telemetry - `gen8_b3` (NEW_BEST)

- **Updated:** `2026-12-08 06:39:57 UTC` | **Elapsed:** `1.72h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1436.9 +/- 73.4** | #7/15 | 40-0-120 (25.0%) | 15.1 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:1-19 waffle:4-16 counter:10-10 |
| `pure_26r_50k` | **1388.6 +/- 73.9** | #8/15 | 34-0-126 (21.2%) | 15.3 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:5-15 waffle:4-16 counter:14-6 |
| `pure_16r_40k` | **884.3 +/- 55.3** | #19/27 | 15-0-113 (11.7%) | 13.3 ms/t | wafflenn_im5:0-16 wafflenn:0-16 waffleopt:4-12 waffle:3-13 hivemind:0-16 |

### Gen 8 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`85%`
- **Gate & Redir:** `P(HOLD)` open=`18.9%` / mid=`8.9%` | `fl_redir_p`=`20.1%`
- **Value:** `val_mse`=`0.3074` | `sign_acc`=`85.7%` | `bias`=`+0.271`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen8_b1` | 3,120 | 1248.4 (1289.1/1207.8) | 0.0 | 868.6 | NEW_BEST |
| `gen8_b2` | 6,240 | 1404.3 (1452.8/1355.9) | 0.0 | 883.6 | NEW_BEST |
| `gen8_b3` | 9,360 | 1412.8 (1436.9/1388.6) | 0.0 | 884.3 | NEW_BEST |
