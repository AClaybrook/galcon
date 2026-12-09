# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b17` (PR_OPEN)

- **Updated:** `2026-12-09 13:07:43 UTC` | **Elapsed:** `2.03h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2250.4 +/- 82.7** | #2/15 | 131-0-29 (81.9%) | 9.7 ms/t | wafflenn_im5:8-12 wafflenn:11-9 waffleopt:20-0 waffle:19-1 counter:20-0 |
| `pure_26r_50k` | **2251.6 +/- 82.8** | #2/15 | 131-0-29 (81.9%) | 9.5 ms/t | wafflenn_im5:10-10 wafflenn:11-9 waffleopt:20-0 waffle:20-0 counter:20-0 |
| `pure_16r_40k` | **1535.5 +/- 48.4** | #4/27 | 83-3-42 (66.0%) | 5.4 ms/t | wafflenn_im5:4-10 wafflenn:5-11 waffleopt:14-2 waffle:15-1 hivemind:10-6 |
| `search_26r_40k` | **2138.1 +/- 80.7** | #3/15 | 121-0-39 (75.6%) | 52.5 ms/t | wafflenn_im5:6-14 wafflenn:8-12 waffleopt:18-2 waffle:20-0 counter:19-1 |
| `search_26r_50k` | **2218.5 +/- 82.2** | #2/15 | 128-0-32 (80.0%) | 51.1 ms/t | wafflenn_im5:11-9 wafflenn:12-8 waffleopt:20-0 waffle:20-0 counter:19-1 |

### Wave `g8l_b17` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-75`, `wo t30=+124`), `midgame_passive=False` (`wn mid rdr/t=0.77`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 9-0-7 (206t) | 14%/1.13/0.75 (opp 11%/1.06/1.71) | 32%/0.92/0.77 (opp 22%/0.82/3.35) | +24 | -75 (`+0.10`) | -59 |
| `arena:waffleopt` | 16-0-0 (192t) | 14%/1.19/0.71 (opp 10%/0.83/1.39) | 62%/0.77/0.41 (opp 13%/1.09/0.97) | +51 | +185 (`+0.88`) | +137 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`8.0%` / mid=`20.9%` | `fl_redir_p`=`2.5%`
- **Value:** `val_mse`=`0.2754` | `sign_acc`=`89.0%` | `bias`=`+0.037`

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
