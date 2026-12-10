# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b28` (CHECKPOINT)

- **Updated:** `2026-12-10 06:45:48 UTC` | **Elapsed:** `1.52h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2270.3 +/- 83.1** | #2/15 | 133-0-27 (83.1%) | 10.6 ms/t | wafflenn_im5:6-14 wafflenn:13-7 waffleopt:20-0 waffle:19-1 counter:20-0 |
| `pure_26r_50k` | **2300.0 +/- 83.9** | #2/15 | 135-0-25 (84.4%) | 10.2 ms/t | wafflenn_im5:11-9 wafflenn:13-7 waffleopt:20-0 waffle:20-0 counter:20-0 |
| `pure_16r_40k` | **1627.8 +/- 50.2** | #4/27 | 91-5-32 (73.0%) | 8.8 ms/t | wafflenn_im5:7-7 wafflenn:5-11 waffleopt:15-1 waffle:15-1 hivemind:12-4 |
| `search_26r_40k` | **2337.9 +/- 85.0** | #1/15 | 138-0-22 (86.2%) | 50.5 ms/t | wafflenn_im5:6-14 wafflenn:17-3 waffleopt:20-0 waffle:20-0 counter:20-0 |
| `search_26r_50k` | **2395.0 +/- 86.9** | #1/15 | 143-0-17 (89.4%) | 49.2 ms/t | wafflenn_im5:12-8 wafflenn:17-3 waffleopt:19-1 waffle:20-0 counter:20-0 |

### Wave `g8l_b28` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+22`, `wo t30=+97`), `midgame_passive=False` (`wn mid rdr/t=1.73`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 10-0-6 (240t) | 25%/1.26/0.89 (opp 13%/1.16/1.94) | 26%/1.37/1.73 (opp 15%/0.92/4.71) | +4 | +22 (`+0.24`) | +10 |
| `arena:waffleopt` | 16-0-0 (215t) | 38%/1.20/1.12 (opp 8%/0.98/1.38) | 58%/0.88/1.11 (opp 8%/1.13/0.85) | +21 | +106 (`+0.79`) | +44 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`22.9%` / mid=`45.0%` | `fl_redir_p`=`22.8%`
- **Value:** `val_mse`=`0.1779` | `sign_acc`=`97.4%` | `bias`=`-0.217`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
| `g8l_b22` | selfplay | 438,184 | 2273.6 (2237.6/2309.7) | 2190.1 | 1629.0 | PR_OPEN |
| `g8l_b23` | selfplay | 447,432 | 2183.6 (2088.2/2279.1) | 2184.1 | 1686.2 | CHECKPOINT |
| `g8l_b24` | selfplay | 456,664 | 2297.0 (2268.0/2326.0) | 2380.1 | 1603.1 | PR_OPEN |
| `g8l_b25` | selfplay | 465,912 | 2313.8 (2286.1/2341.6) | 2357.9 | 1605.9 | PR_OPEN |
| `g8l_b26` | selfplay | 475,144 | 2271.8 (2204.5/2339.2) | 2349.1 | 1611.2 | CHECKPOINT |
| `g8l_b27` | selfplay | 484,392 | 2219.5 (2147.2/2291.8) | 2285.9 | 1634.9 | CHECKPOINT |
| `g8l_b28` | selfplay | 493,624 | 2285.2 (2270.3/2300.0) | 2366.4 | 1627.8 | CHECKPOINT |
