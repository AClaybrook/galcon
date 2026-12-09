# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b15` (CHECKPOINT)

- **Updated:** `2026-12-09 11:04:48 UTC` | **Elapsed:** `3.68h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2124.3 +/- 80.8** | #4/15 | 119-0-41 (74.4%) | 9.3 ms/t | wafflenn_im5:5-15 wafflenn:7-13 waffleopt:19-1 waffle:19-1 counter:20-0 |
| `pure_26r_50k` | **2189.3 +/- 81.5** | #3/15 | 126-0-34 (78.8%) | 8.6 ms/t | wafflenn_im5:6-14 wafflenn:14-6 waffleopt:20-0 waffle:18-2 counter:18-2 |
| `pure_16r_40k` | **1557.4 +/- 48.9** | #4/27 | 85-3-40 (67.6%) | 4.6 ms/t | wafflenn_im5:4-10 wafflenn:7-9 waffleopt:12-4 waffle:15-1 hivemind:11-5 |
| `search_26r_40k` | **2180.6 +/- 81.4** | #3/15 | 125-0-35 (78.1%) | 51.5 ms/t | wafflenn_im5:8-12 wafflenn:7-13 waffleopt:18-2 waffle:20-0 counter:20-0 |
| `search_26r_50k` | **2128.8 +/- 80.7** | #4/15 | 120-0-40 (75.0%) | 47.7 ms/t | wafflenn_im5:8-12 wafflenn:10-10 waffleopt:20-0 waffle:19-1 counter:18-2 |

### Wave `g8l_b15` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+11`, `wo t30=+139`), `midgame_passive=False` (`wn mid rdr/t=1.85`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 7-0-9 (202t) | 18%/1.28/0.79 (opp 16%/1.04/1.76) | 23%/1.54/1.85 (opp 22%/0.74/3.49) | +7 | +11 (`+0.17`) | -78 |
| `arena:waffleopt` | 15-0-1 (229t) | 20%/1.45/0.90 (opp 10%/0.84/1.47) | 64%/0.75/0.67 (opp 23%/0.89/0.65) | +18 | +131 (`+0.79`) | +95 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`9.3%` / mid=`24.4%` | `fl_redir_p`=`9.7%`
- **Value:** `val_mse`=`0.2836` | `sign_acc`=`87.2%` | `bias`=`+0.027`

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
