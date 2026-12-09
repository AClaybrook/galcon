# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b21` (NEW_BEST)

- **Updated:** `2026-12-09 17:50:13 UTC` | **Elapsed:** `3.40h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2206.2 +/- 81.7** | #3/15 | 128-0-32 (80.0%) | 10.7 ms/t | wafflenn_im5:5-15 wafflenn:12-8 waffleopt:19-1 waffle:20-0 counter:19-1 |
| `pure_26r_50k` | **2296.0 +/- 83.7** | #2/15 | 135-0-25 (84.4%) | 10.1 ms/t | wafflenn_im5:10-10 wafflenn:15-5 waffleopt:19-1 waffle:20-0 counter:20-0 |
| `pure_16r_40k` | **1669.8 +/- 51.1** | #3/27 | 96-3-29 (76.2%) | 5.4 ms/t | wafflenn_im5:6-8 wafflenn:8-8 waffleopt:15-1 waffle:16-0 hivemind:11-5 |
| `search_26r_40k` | **2129.4 +/- 80.6** | #4/15 | 120-0-40 (75.0%) | 52.3 ms/t | wafflenn_im5:6-14 wafflenn:8-12 waffleopt:17-3 waffle:19-1 counter:20-0 |
| `search_26r_50k` | **2242.3 +/- 82.6** | #2/15 | 130-0-30 (81.2%) | 51.8 ms/t | wafflenn_im5:9-11 wafflenn:13-7 waffleopt:20-0 waffle:20-0 counter:20-0 |

### Wave `g8l_b21` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+0`, `wo t30=+114`), `midgame_passive=False` (`wn mid rdr/t=0.56`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 9-0-7 (215t) | 18%/1.05/0.61 (opp 12%/1.14/1.77) | 23%/0.93/0.56 (opp 24%/0.84/3.86) | +0 | +0 (`+0.10`) | -9 |
| `arena:waffleopt` | 15-0-1 (225t) | 22%/0.93/0.66 (opp 9%/0.87/1.23) | 44%/0.57/0.35 (opp 14%/1.06/0.92) | +7 | +102 (`+0.74`) | +38 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`8.1%` / mid=`20.2%` | `fl_redir_p`=`1.1%`
- **Value:** `val_mse`=`0.2756` | `sign_acc`=`88.1%` | `bias`=`+0.018`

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
| `g8l_b15` | selfplay | 279,552 | 2156.8 (2124.3/2189.3) | 2154.7 | 1557.4 | CHECKPOINT |
| `g8l_b16` | selfplay | 304,440 | 2177.3 (2074.3/2280.3) | 2126.9 | 1695.6 | CHECKPOINT |
| `g8l_b17` | selfplay | 329,352 | 2251.0 (2250.4/2251.6) | 2178.3 | 1535.5 | PR_OPEN |
| `g8l_b18` | selfplay | 354,240 | 2169.4 (2083.1/2255.7) | 2147.8 | 1636.7 | CHECKPOINT |
| `g8l_b19` | selfplay | 379,152 | 2203.7 (2134.4/2272.9) | 2184.3 | 1582.9 | CHECKPOINT |
| `g8l_b20` | selfplay | 404,040 | 2189.3 (2143.6/2235.1) | 2184.7 | 1600.6 | CHECKPOINT |
| `g8l_b21` | selfplay | 428,952 | 2251.1 (2206.2/2296.0) | 2185.9 | 1669.8 | NEW_BEST |
