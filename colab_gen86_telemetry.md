# Gen 8.6 (`4L/D=128`) Telemetry - `g86_b43` (CHECKPOINT)

- **Updated:** `2026-12-11 21:32:34 UTC` | **Elapsed:** `2.34h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2233.1 +/- 75.1** | #5/22 | 102-0-58 (63.7%) | 5.3 ms/t | wafflenn_im5:8-12 wafflenn:14-6 waffleopt:20-0 waffle:20-0 |
| `pure_26r_50k` | **2252.5 +/- 75.1** | #5/22 | 107-0-53 (66.9%) | 5.2 ms/t | wafflenn_im5:14-6 wafflenn:14-6 waffleopt:18-2 waffle:19-1 |
| `pure_16r_40k` | **1734.1 +/- 46.5** | #5/34 | 78-13-37 (66.0%) | 4.4 ms/t | wafflenn_im5:7-7 wafflenn:10-6 waffleopt:14-0 waffle:15-0 hivemind:12-2 |
| `search_26r_40k` | **2343.8 +/- 76.3** | #2/22 | 119-0-41 (74.4%) | 27.0 ms/t | wafflenn_im5:12-8 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2346.6 +/- 76.4** | #2/22 | 120-0-40 (75.0%) | 26.7 ms/t | wafflenn_im5:12-8 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |

### Wave `g86_b43` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+19`, `wo t30=+156`), `midgame_passive=False` (`wn mid rdr/t=1.39`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 12-0-4 (227t) | 12%/1.02/0.91 (opp 20%/0.97/1.78) | 3%/1.23/1.39 (opp 28%/0.65/3.75) | -8 | +19 (`+0.43`) | +10 |
| `arena:waffleopt` | 16-0-0 (178t) | 15%/1.19/0.84 (opp 9%/0.80/1.29) | 6%/1.32/0.89 (opp 26%/0.80/0.87) | +21 | +135 (`+0.86`) | +95 |

### Gen 8.5 Flight Recorder (`CRITICAL`)
- **Opening:** deadlocks=`1/20` | t0_send=`95%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`16.2%` / mid=`19.3%` | `fl_redir_p`=`2.2%`
- **Value:** `val_mse`=`0.3892` | `sign_acc`=`82.6%` | `bias`=`+0.063`
- **Alarms:** CRITICAL: tick0_deadlocks=1 seeds=[40007]

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
| `g86_b35` | selfplay | 14,040 | 2115.6 (2109.5/2121.6) | 2245.2 | 1487.2 | CHECKPOINT |
| `g86_b36` | selfplay | 28,080 | 2110.5 (2057.6/2163.4) | 2245.3 | 1587.0 | CHECKPOINT |
| `g86_b37` | selfplay | 51,320 | 2126.4 (2114.3/2138.5) | 2177.3 | 1587.4 | CHECKPOINT |
| `g86_b38` | selfplay | 74,560 | 2119.1 (2099.7/2138.5) | 2211.8 | 1605.6 | CHECKPOINT |
| `g86_b39` | selfplay | 106,560 | 2251.7 (2235.0/2268.3) | 2306.3 | 1752.1 | CHECKPOINT |
| `g86_b40` | selfplay | 138,560 | 2236.9 (2230.8/2242.9) | 2302.1 | 1646.4 | CHECKPOINT |
| `g86_b41` | selfplay | 170,560 | 2280.7 (2291.1/2270.3) | 2307.4 | 1701.3 | CHECKPOINT |
| `g86_b42` | selfplay | 202,560 | 2272.9 (2221.6/2324.3) | 2347.9 | 1724.4 | CHECKPOINT |
| `g86_b43` | selfplay | 234,560 | 2242.8 (2233.1/2252.5) | 2345.2 | 1734.1 | CHECKPOINT |
