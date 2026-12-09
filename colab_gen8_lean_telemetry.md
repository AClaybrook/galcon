# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b14` (CHECKPOINT)

- **Updated:** `2026-12-09 10:07:41 UTC` | **Elapsed:** `2.73h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2092.9 +/- 80.4** | #4/15 | 116-0-44 (72.5%) | 9.5 ms/t | wafflenn_im5:3-17 wafflenn:7-13 waffleopt:19-1 waffle:17-3 counter:19-1 |
| `pure_26r_50k` | **2143.4 +/- 81.0** | #3/15 | 121-0-39 (75.6%) | 9.3 ms/t | wafflenn_im5:8-12 wafflenn:7-13 waffleopt:20-0 waffle:19-1 counter:19-1 |
| `pure_16r_40k` | **1526.0 +/- 48.4** | #4/27 | 81-5-42 (65.2%) | 5.0 ms/t | wafflenn_im5:5-9 wafflenn:3-13 waffleopt:16-0 waffle:12-2 hivemind:12-4 |
| `search_26r_40k` | **2090.6 +/- 80.3** | #4/15 | 116-0-44 (72.5%) | 47.3 ms/t | wafflenn_im5:6-14 wafflenn:4-16 waffleopt:19-1 waffle:19-1 counter:19-1 |
| `search_26r_50k` | **2191.8 +/- 81.9** | #3/15 | 125-0-35 (78.1%) | 51.6 ms/t | wafflenn_im5:9-11 wafflenn:9-11 waffleopt:20-0 waffle:20-0 counter:20-0 |

### Wave `g8l_b14` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-27`, `wo t30=+126`), `midgame_passive=False` (`wn mid rdr/t=0.53`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 7-0-9 (207t) | 26%/1.02/0.49 (opp 17%/1.02/1.48) | 42%/0.72/0.53 (opp 32%/0.74/2.46) | +14 | -27 (`+0.08`) | -49 |
| `arena:waffleopt` | 15-0-1 (224t) | 32%/0.97/0.52 (opp 8%/0.85/1.07) | 76%/0.52/0.32 (opp 10%/1.10/0.77) | +17 | +102 (`+0.70`) | +62 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`12.0%` / mid=`24.1%` | `fl_redir_p`=`1.7%`
- **Value:** `val_mse`=`0.3023` | `sign_acc`=`86.2%` | `bias`=`-0.004`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g8l_b1` | selfplay | 9,248 | 1617.2 (1546.8/1687.6) | 1698.6 | 1120.1 | NEW_BEST |
| `g8l_b2` | selfplay | 18,480 | 1625.7 (1588.0/1663.3) | 1750.8 | 1280.3 | NEW_BEST |
| `g8l_b3` | selfplay | 27,728 | 1684.5 (1635.0/1734.1) | 1703.2 | 1259.7 | NEW_BEST |
| `g8l_b4` | selfplay | 36,960 | 1665.3 (1592.6/1738.1) | 1757.9 | 1250.7 | CHECKPOINT |
| `g8l_b5` | selfplay | 46,208 | 1633.2 (1553.2/1713.1) | 1666.8 | 1300.6 | CHECKPOINT |
| `g8l_b6` | selfplay | 55,440 | 1799.3 (1743.0/1855.7) | 1832.2 | 1346.9 | PR_OPEN |
| `g8l_b7` | selfplay | 80,352 | 1836.1 (1856.9/1815.2) | 1829.4 | 1429.8 | PR_OPEN |
| `g8l_b8` | selfplay | 105,240 | 1902.2 (1901.7/1902.7) | 1886.0 | 1413.0 | PR_OPEN |
| `g8l_b9` | selfplay | 130,152 | 1983.5 (1972.8/1994.2) | 1996.9 | 1350.1 | PR_OPEN |
| `g8l_b10` | selfplay | 155,040 | 1956.1 (1899.7/2012.4) | 1943.7 | 1414.5 | CHECKPOINT |
| `g8l_b11` | selfplay | 179,952 | 2054.9 (2042.5/2067.3) | 2066.1 | 1408.4 | PR_OPEN |
| `g8l_b12` | selfplay | 204,840 | 2126.6 (2068.2/2185.1) | 2094.9 | 1525.4 | PR_OPEN |
| `g8l_b13` | selfplay | 229,752 | 2203.4 (2118.9/2287.9) | 2095.7 | 1517.6 | PR_OPEN |
| `g8l_b14` | selfplay | 254,640 | 2118.2 (2092.9/2143.4) | 2141.2 | 1526.0 | CHECKPOINT |
