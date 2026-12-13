# Gen 8.6 (`4L/D=128`) Telemetry - `g86_b59` (CHECKPOINT)

- **Updated:** `2026-12-13 03:06:19 UTC` | **Elapsed:** `2.12h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2216.3 +/- 75.0** | #5/22 | 99-1-60 (62.2%) | 19.8 ms/t | wafflenn_im5:7-13 wafflenn:13-6 waffleopt:19-1 waffle:20-0 |
| `pure_26r_50k` | **2299.9 +/- 75.7** | #2/22 | 113-0-47 (70.6%) | 19.2 ms/t | wafflenn_im5:11-9 wafflenn:15-5 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1780.5 +/- 47.3** | #4/34 | 86-8-34 (70.3%) | 17.3 ms/t | wafflenn_im5:9-5 wafflenn:6-10 waffleopt:16-0 waffle:16-0 hivemind:15-1 |
| `search_26r_40k` | **2373.6 +/- 76.8** | #2/22 | 124-0-36 (77.5%) | 99.8 ms/t | wafflenn_im5:16-4 wafflenn:14-6 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2333.1 +/- 76.1** | #2/22 | 118-0-42 (73.8%) | 96.0 ms/t | wafflenn_im5:14-6 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |

### Wave `g86_b59` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+3`, `wo t30=+83`), `midgame_passive=False` (`wn mid rdr/t=1.37`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 10-1-5 (238t) | 36%/0.77/0.50 (opp 18%/1.10/1.29) | 7%/1.18/1.37 (opp 24%/0.67/3.81) | -34 | +3 (`-0.15`) | -11 |
| `arena:waffleopt` | 15-0-1 (189t) | 38%/0.82/0.63 (opp 6%/0.93/1.28) | 8%/1.60/1.26 (opp 17%/0.91/1.03) | +23 | +144 (`+0.59`) | +66 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`7.3%` / mid=`15.2%` | `fl_redir_p`=`15.2%`
- **Value:** `val_mse`=`0.6316` | `sign_acc`=`74.2%` | `bias`=`-0.101`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
