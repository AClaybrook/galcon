# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b18` (CHECKPOINT)

- **Updated:** `2026-12-09 14:05:18 UTC` | **Elapsed:** `2.99h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2083.1 +/- 80.0** | #4/15 | 116-0-44 (72.5%) | 8.6 ms/t | wafflenn_im5:4-16 wafflenn:8-12 waffleopt:19-1 waffle:18-2 counter:19-1 |
| `pure_26r_50k` | **2255.7 +/- 82.9** | #2/15 | 131-0-29 (81.9%) | 8.6 ms/t | wafflenn_im5:8-12 wafflenn:10-10 waffleopt:20-0 waffle:20-0 counter:20-0 |
| `pure_16r_40k` | **1636.7 +/- 50.3** | #4/27 | 92-4-32 (73.4%) | 4.5 ms/t | wafflenn_im5:6-8 wafflenn:6-10 waffleopt:16-0 waffle:15-0 hivemind:9-7 |
| `search_26r_40k` | **2073.0 +/- 79.5** | #4/15 | 116-0-44 (72.5%) | 50.6 ms/t | wafflenn_im5:7-13 wafflenn:5-15 waffleopt:19-1 waffle:17-3 counter:17-3 |
| `search_26r_50k` | **2222.7 +/- 82.3** | #2/15 | 128-0-32 (80.0%) | 50.9 ms/t | wafflenn_im5:9-11 wafflenn:10-10 waffleopt:19-1 waffle:20-0 counter:20-0 |

### Wave `g8l_b18` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-19`, `wo t30=+111`), `midgame_passive=False` (`wn mid rdr/t=0.73`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 7-0-9 (217t) | 17%/1.24/0.67 (opp 15%/1.04/1.73) | 31%/0.94/0.73 (opp 24%/0.77/3.91) | +5 | -19 (`+0.23`) | -29 |
| `arena:waffleopt` | 15-0-1 (236t) | 30%/1.02/0.57 (opp 8%/0.92/1.66) | 78%/0.47/0.28 (opp 19%/1.02/0.51) | +24 | +86 (`+0.71`) | +69 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`8.7%` / mid=`24.7%` | `fl_redir_p`=`3.7%`
- **Value:** `val_mse`=`0.2578` | `sign_acc`=`90.8%` | `bias`=`+0.000`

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
