# Gen 8.6 (`4L/D=128`) Telemetry - `g86_b45` (CHECKPOINT)

- **Updated:** `2026-12-11 23:56:11 UTC` | **Elapsed:** `1.19h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2297.8 +/- 75.7** | #2/22 | 113-0-47 (70.6%) | 5.5 ms/t | wafflenn_im5:12-8 wafflenn:15-5 waffleopt:19-1 waffle:20-0 |
| `pure_26r_50k` | **2351.8 +/- 76.4** | #2/22 | 121-0-39 (75.6%) | 5.4 ms/t | wafflenn_im5:11-9 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1734.1 +/- 46.4** | #5/34 | 77-16-35 (66.4%) | 4.3 ms/t | wafflenn_im5:7-7 wafflenn:13-3 waffleopt:13-1 waffle:14-0 hivemind:10-2 |
| `search_26r_40k` | **2517.0 +/- 81.0** | #1/22 | 140-0-20 (87.5%) | 29.0 ms/t | wafflenn_im5:19-1 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2476.0 +/- 79.5** | #1/22 | 136-0-24 (85.0%) | 29.1 ms/t | wafflenn_im5:15-5 wafflenn:20-0 waffleopt:20-0 waffle:20-0 |

### Wave `g86_b45` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+65`, `wo t30=+134`), `midgame_passive=False` (`wn mid rdr/t=1.44`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 12-0-4 (221t) | 7%/1.32/0.78 (opp 11%/1.11/2.52) | 6%/1.39/1.44 (opp 23%/0.68/4.06) | +32 | +65 (`+0.35`) | +19 |
| `arena:waffleopt` | 15-0-1 (188t) | 8%/1.43/1.00 (opp 8%/0.82/1.40) | 9%/1.26/1.03 (opp 29%/0.65/0.89) | +35 | +93 (`+0.73`) | +54 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`8.0%` / mid=`13.1%` | `fl_redir_p`=`1.9%`
- **Value:** `val_mse`=`0.3507` | `sign_acc`=`87.9%` | `bias`=`-0.016`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
| `g86_b44` | selfplay | 266,560 | 2335.2 (2302.0/2368.5) | 2464.1 | 1817.8 | PR_OPEN |
| `g86_b45` | selfplay | 298,560 | 2324.8 (2297.8/2351.8) | 2496.5 | 1734.1 | CHECKPOINT |
