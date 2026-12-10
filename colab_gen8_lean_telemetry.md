# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b30` (CHECKPOINT)

- **Updated:** `2026-12-10 11:22:27 UTC` | **Elapsed:** `3.14h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2253.6 +/- 82.9** | #2/15 | 131-0-29 (81.9%) | 9.4 ms/t | wafflenn_im5:10-10 wafflenn:7-13 waffleopt:20-0 waffle:20-0 counter:19-1 |
| `pure_26r_50k` | **2280.6 +/- 83.3** | #2/15 | 134-0-26 (83.8%) | 9.3 ms/t | wafflenn_im5:12-8 wafflenn:14-6 waffleopt:20-0 waffle:20-0 counter:20-0 |
| `pure_16r_40k` | **1636.6 +/- 50.6** | #4/27 | 91-6-31 (73.4%) | 7.7 ms/t | wafflenn_im5:5-9 wafflenn:5-11 waffleopt:15-1 waffle:13-1 hivemind:14-2 |
| `search_26r_40k` | **2413.5 +/- 87.7** | #1/15 | 144-0-16 (90.0%) | 47.2 ms/t | wafflenn_im5:10-10 wafflenn:18-2 waffleopt:20-0 waffle:20-0 counter:20-0 |
| `search_26r_50k` | **2418.9 +/- 87.9** | #1/15 | 144-0-16 (90.0%) | 46.2 ms/t | wafflenn_im5:10-10 wafflenn:18-2 waffleopt:20-0 waffle:20-0 counter:20-0 |

### Wave `g8l_b30` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+23`, `wo t30=+95`), `midgame_passive=False` (`wn mid rdr/t=1.37`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 5-0-11 (229t) | 18%/1.26/1.02 (opp 14%/1.25/1.53) | 16%/1.32/1.37 (opp 21%/0.90/4.73) | +3 | +23 (`+0.01`) | -21 |
| `arena:waffleopt` | 16-0-0 (240t) | 38%/1.18/1.08 (opp 9%/0.96/1.32) | 79%/0.48/0.63 (opp 16%/1.06/0.61) | +21 | +73 (`+0.79`) | +102 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`10.3%` / mid=`42.6%` | `fl_redir_p`=`16.9%`
- **Value:** `val_mse`=`0.2005` | `sign_acc`=`94.3%` | `bias`=`-0.135`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
| `g8l_b29` | selfplay | 502,872 | 2321.8 (2263.9/2379.6) | 2387.3 | 1664.8 | NEW_BEST |
| `g8l_b30` | selfplay | 512,104 | 2267.1 (2253.6/2280.6) | 2416.2 | 1636.6 | CHECKPOINT |
