# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b34` (CHECKPOINT)

- **Updated:** `2026-12-11 00:15:56 UTC` | **Elapsed:** `5.66h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2107.9 +/- 80.1** | #4/15 | 119-0-41 (74.4%) | 26.6 ms/t | wafflenn_im5:4-16 wafflenn:8-12 waffleopt:17-3 waffle:19-1 counter:20-0 |
| `pure_26r_50k` | **2431.8 +/- 88.5** | #1/15 | 145-0-15 (90.6%) | 26.2 ms/t | wafflenn_im5:12-8 wafflenn:15-5 waffleopt:20-0 waffle:20-0 counter:20-0 |
| `pure_16r_40k` | **1715.4 +/- 52.4** | #2/27 | 100-3-25 (79.3%) | 14.5 ms/t | wafflenn_im5:8-6 wafflenn:7-9 waffleopt:15-1 waffle:16-0 hivemind:13-3 |
| `search_26r_40k` | **2317.1 +/- 84.2** | #2/15 | 138-0-22 (86.2%) | 102.0 ms/t | wafflenn_im5:9-11 wafflenn:16-4 waffleopt:20-0 waffle:19-1 counter:20-0 |
| `search_26r_50k` | **2515.5 +/- 93.6** | #1/15 | 150-0-10 (93.8%) | 103.7 ms/t | wafflenn_im5:15-5 wafflenn:17-3 waffleopt:20-0 waffle:20-0 counter:20-0 |

### Wave `g8l_b34` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+7`, `wo t30=+66`), `midgame_passive=False` (`wn mid rdr/t=0.52`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 6-0-10 (218t) | 31%/0.82/0.51 (opp 16%/1.02/1.84) | 21%/0.84/0.52 (opp 23%/0.81/3.07) | +27 | +7 (`+0.09`) | +31 |
| `arena:waffleopt` | 13-0-3 (202t) | 34%/0.81/0.49 (opp 8%/0.92/1.73) | 39%/0.66/0.27 (opp 17%/0.99/0.71) | +32 | +63 (`+0.50`) | +29 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`3.2%` / mid=`13.0%` | `fl_redir_p`=`2.4%`
- **Value:** `val_mse`=`0.5548` | `sign_acc`=`75.0%` | `bias`=`+0.008`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
| `g8l_b32` | selfplay | 542,524 | 2183.3 (2120.0/2246.6) | 2332.8 | 1580.3 | CHECKPOINT |
| `g8l_b33` | selfplay | 557,744 | 2216.9 (2083.6/2350.2) | 2332.1 | 1618.0 | CHECKPOINT |
| `g8l_b34` | selfplay | 572,944 | 2269.9 (2107.9/2431.8) | 2416.3 | 1715.4 | CHECKPOINT |
