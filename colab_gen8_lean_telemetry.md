# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b31` (CHECKPOINT)

- **Updated:** `2026-12-10 15:08:07 UTC` | **Elapsed:** `2.88h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2147.2 +/- 80.9** | #3/15 | 122-0-38 (76.2%) | 29.2 ms/t | wafflenn_im5:5-15 wafflenn:10-10 waffleopt:19-1 waffle:19-1 counter:20-0 |
| `pure_26r_50k` | **2275.2 +/- 83.1** | #2/15 | 134-0-26 (83.8%) | 28.0 ms/t | wafflenn_im5:13-7 wafflenn:14-6 waffleopt:19-1 waffle:20-0 counter:20-0 |
| `pure_16r_40k` | **1597.8 +/- 49.8** | #4/27 | 87-6-35 (70.3%) | 19.7 ms/t | wafflenn_im5:3-11 wafflenn:4-12 waffleopt:16-0 waffle:13-1 hivemind:11-5 |
| `search_26r_40k` | **2223.6 +/- 82.4** | #2/15 | 128-0-32 (80.0%) | 112.8 ms/t | wafflenn_im5:8-12 wafflenn:10-10 waffleopt:20-0 waffle:20-0 counter:20-0 |
| `search_26r_50k` | **2394.0 +/- 86.9** | #1/15 | 143-0-17 (89.4%) | 109.2 ms/t | wafflenn_im5:13-7 wafflenn:14-6 waffleopt:20-0 waffle:20-0 counter:20-0 |

### Wave `g8l_b31` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-6`, `wo t30=+110`), `midgame_passive=False` (`wn mid rdr/t=1.49`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 6-0-10 (199t) | 15%/1.43/1.29 (opp 12%/1.14/1.90) | 12%/1.65/1.49 (opp 18%/0.90/4.10) | -1 | -6 (`+0.10`) | +40 |
| `arena:waffleopt` | 15-0-1 (200t) | 27%/1.49/1.61 (opp 11%/0.85/1.48) | 54%/1.14/2.63 (opp 11%/1.10/0.95) | +21 | +46 (`+0.65`) | +72 |

### Gen 8.5 Flight Recorder (`WARNING`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`18.2%` / mid=`37.4%` | `fl_redir_p`=`53.0%`
- **Value:** `val_mse`=`0.2259` | `sign_acc`=`93.8%` | `bias`=`-0.225`
- **Alarms:** WARNING: redirect_spam (sec_fleet_fire_mid=0.530 > 0.35)

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
| `g8l_b31` | selfplay | 527,324 | 2211.2 (2147.2/2275.2) | 2308.8 | 1597.8 | CHECKPOINT |
