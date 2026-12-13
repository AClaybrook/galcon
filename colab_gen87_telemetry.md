# Gen 8.6 (`6L/D=160`) Telemetry - `g87_b61` (CHECKPOINT)

- **Updated:** `2026-12-13 07:29:24 UTC` | **Elapsed:** `4.36h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2184.2 +/- 74.7** | #5/22 | 96-0-64 (60.0%) | 23.5 ms/t | wafflenn_im5:11-9 wafflenn:11-9 waffleopt:18-2 waffle:18-2 |
| `pure_26r_50k` | **2282.2 +/- 75.5** | #2/22 | 110-0-50 (68.8%) | 23.7 ms/t | wafflenn_im5:15-5 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1642.5 +/- 45.8** | #7/34 | 67-13-48 (57.4%) | 20.1 ms/t | wafflenn_im5:2-12 wafflenn:8-8 waffleopt:14-0 waffle:13-1 hivemind:9-5 |
| `search_26r_40k` | **2225.5 +/- 75.0** | #5/22 | 101-0-59 (63.1%) | 111.7 ms/t | wafflenn_im5:8-12 wafflenn:17-3 waffleopt:19-1 waffle:20-0 |
| `search_26r_50k` | **2293.1 +/- 75.6** | #2/22 | 111-0-49 (69.4%) | 110.8 ms/t | wafflenn_im5:10-10 wafflenn:19-1 waffleopt:20-0 waffle:20-0 |

### Wave `g87_b61` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-7`, `wo t30=+83`), `midgame_passive=False` (`wn mid rdr/t=0.77`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 7-0-9 (238t) | 23%/0.79/0.58 (opp 17%/1.23/1.23) | 12%/0.67/0.77 (opp 28%/0.88/2.36) | +26 | -7 (`+0.06`) | -10 |
| `arena:waffleopt` | 14-0-2 (229t) | 21%/0.80/0.55 (opp 5%/0.93/1.74) | 11%/0.60/0.94 (opp 24%/0.90/0.79) | +46 | +112 (`+0.61`) | +18 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`7.4%` / mid=`11.1%` | `fl_redir_p`=`2.5%`
- **Value:** `val_mse`=`0.6935` | `sign_acc`=`68.2%` | `bias`=`-0.108`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g86_b37` | selfplay | 51,320 | 2126.4 (2114.3/2138.5) | 2177.3 | 1587.4 | CHECKPOINT |
| `g86_b38` | selfplay | 74,560 | 2119.1 (2099.7/2138.5) | 2211.8 | 1605.6 | CHECKPOINT |
| `g86_b39` | selfplay | 106,560 | 2251.7 (2235.0/2268.3) | 2306.3 | 1752.1 | CHECKPOINT |
| `g86_b40` | selfplay | 138,560 | 2236.9 (2230.8/2242.9) | 2302.1 | 1646.4 | CHECKPOINT |
| `g86_b41` | selfplay | 170,560 | 2280.7 (2291.1/2270.3) | 2307.4 | 1701.3 | CHECKPOINT |
| `g86_b42` | selfplay | 202,560 | 2272.9 (2221.6/2324.3) | 2347.9 | 1724.4 | CHECKPOINT |
| `g86_b43` | selfplay | 234,560 | 2242.8 (2233.1/2252.5) | 2345.2 | 1734.1 | CHECKPOINT |
| `g86_b44` | selfplay | 266,560 | 2335.2 (2302.0/2368.5) | 2464.1 | 1817.8 | PR_OPEN |
| `g86_b45` | selfplay | 298,560 | 2324.8 (2297.8/2351.8) | 2496.5 | 1734.1 | CHECKPOINT |
| `g86_b46` | selfplay | 330,560 | 2366.6 (2387.6/2345.7) | 2405.4 | 1773.6 | PR_OPEN |
| `g86_b47` | selfplay | 362,560 | 2383.2 (2383.5/2383.0) | 2470.5 | 1828.0 | PR_OPEN |
| `g86_b48` | selfplay | 385,800 | 2335.6 (2289.3/2381.8) | 2406.8 | 1884.6 | CHECKPOINT |
| `g86_b49` | selfplay | 409,040 | 2350.2 (2341.9/2358.6) | 2394.3 | 1736.2 | CHECKPOINT |
| `g86_b50` | selfplay | 432,280 | 2376.8 (2352.6/2400.9) | 2384.9 | 1799.4 | CHECKPOINT |
| `g86_b51` | selfplay | 439,880 | 2418.3 (2369.5/2467.1) | 2478.6 | 1912.3 | PR_OPEN |
| `g86_b52` | selfplay | 447,480 | 2440.6 (2484.0/2397.2) | 2504.9 | 1888.0 | PR_OPEN |
| `g86_b53` | selfplay | 461,520 | 2383.1 (2383.8/2382.4) | 2460.5 | 1887.0 | CHECKPOINT |
| `g86_b54` | selfplay | 475,560 | 2421.3 (2430.7/2412.0) | 2402.1 | 1873.8 | CHECKPOINT |
| `g86_b55` | selfplay | 489,600 | 2456.6 (2437.3/2475.8) | 2468.4 | 1872.7 | PR_OPEN |
| `g86_b56` | selfplay | 503,640 | 2357.6 (2327.6/2387.5) | 2438.0 | 1877.9 | CHECKPOINT |
| `g86_b57` | selfplay | 517,680 | 2382.5 (2394.5/2370.5) | 2440.3 | 1869.8 | CHECKPOINT |
| `g86_b58` | selfplay | 531,720 | 2148.3 (2197.8/2098.8) | 2247.0 | 1676.1 | CHECKPOINT |
| `g86_b59` | selfplay | 545,760 | 2258.1 (2216.3/2299.9) | 2353.3 | 1780.5 | CHECKPOINT |
| `g87_b60` | selfplay | 14,040 | 2167.6 (2137.6/2197.5) | 2273.1 | 1658.5 | CHECKPOINT |
| `g87_b61` | selfplay | 28,080 | 2233.2 (2184.2/2282.2) | 2259.3 | 1642.5 | CHECKPOINT |
