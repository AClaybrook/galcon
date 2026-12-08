# Gen 8 AR Edge-Bias + Online ExIt Telemetry - `gen8_b5` (NEW_BEST)

- **Updated:** `2026-12-08 08:26:25 UTC` | **Elapsed:** `3.50h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1490.2 +/- 73.0** | #7/15 | 47-0-113 (29.4%) | 14.3 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:5-15 waffle:6-14 counter:8-12 |
| `pure_26r_50k` | **1519.2 +/- 72.9** | #7/15 | 51-0-109 (31.9%) | 14.1 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:8-12 waffle:5-15 counter:11-9 |
| `pure_16r_40k` | **1115.6 +/- 45.4** | #8/27 | 36-2-90 (28.9%) | 12.0 ms/t | wafflenn_im5:0-16 wafflenn:0-16 waffleopt:6-10 waffle:3-11 hivemind:9-7 |
| `search_26r_40k` | **1390.9 +/- 74.0** | #8/15 | 34-0-126 (21.2%) | 138.3 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:3-17 waffle:3-17 counter:7-13 |
| `search_26r_50k` | **1589.7 +/- 73.0** | #6/15 | 61-0-99 (38.1%) | 136.5 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:12-8 waffle:12-8 counter:14-6 |

### Gen 8 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`90%`
- **Gate & Redir:** `P(HOLD)` open=`11.4%` / mid=`9.5%` | `fl_redir_p`=`18.8%`
- **Value:** `val_mse`=`0.3377` | `sign_acc`=`92.9%` | `bias`=`+0.295`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen8_b1` | 3,120 | 1248.4 (1289.1/1207.8) | 0.0 | 868.6 | NEW_BEST |
| `gen8_b2` | 6,240 | 1404.3 (1452.8/1355.9) | 0.0 | 883.6 | NEW_BEST |
| `gen8_b3` | 9,360 | 1412.8 (1436.9/1388.6) | 0.0 | 884.3 | NEW_BEST |
| `gen8_b4` | 12,480 | 1313.1 (1288.3/1337.9) | 0.0 | 961.0 | CHECKPOINT |
| `gen8_b5` | 16,848 | 1504.7 (1490.2/1519.2) | 1490.3 | 1115.6 | NEW_BEST |
