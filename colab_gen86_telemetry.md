# Gen 8.6 (`4L/D=128`) Telemetry - `g86_b50` (CHECKPOINT)

- **Updated:** `2026-12-12 06:39:12 UTC` | **Elapsed:** `4.35h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2352.6 +/- 76.5** | #2/22 | 122-0-38 (76.2%) | 22.4 ms/t | wafflenn_im5:13-7 wafflenn:15-5 waffleopt:20-0 waffle:18-2 |
| `pure_26r_50k` | **2400.9 +/- 77.4** | #2/22 | 127-0-33 (79.4%) | 22.5 ms/t | wafflenn_im5:16-4 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1799.4 +/- 47.6** | #3/34 | 86-14-28 (72.7%) | 12.1 ms/t | wafflenn_im5:10-4 wafflenn:12-4 waffleopt:14-0 waffle:14-0 hivemind:12-2 |
| `search_26r_40k` | **2361.6 +/- 76.6** | #2/22 | 122-0-38 (76.2%) | 99.1 ms/t | wafflenn_im5:14-6 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2408.2 +/- 77.5** | #2/22 | 128-0-32 (80.0%) | 100.0 ms/t | wafflenn_im5:11-9 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |

### Wave `g86_b50` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+29`, `wo t30=+50`), `midgame_passive=False` (`wn mid rdr/t=0.75`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 13-0-3 (221t) | 24%/0.93/0.52 (opp 14%/1.06/1.49) | 5%/1.34/0.75 (opp 19%/0.81/4.48) | -13 | +29 (`+0.34`) | +48 |
| `arena:waffleopt` | 16-0-0 (240t) | 24%/1.03/0.44 (opp 9%/0.88/1.32) | 7%/1.12/0.84 (opp 25%/0.73/1.01) | +20 | +86 (`+0.71`) | +95 |

### Gen 8.5 Flight Recorder (`CRITICAL`)
- **Opening:** deadlocks=`1/20` | t0_send=`95%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`14.4%` / mid=`19.3%` | `fl_redir_p`=`2.1%`
- **Value:** `val_mse`=`0.3674` | `sign_acc`=`86.4%` | `bias`=`+0.010`
- **Alarms:** CRITICAL: tick0_deadlocks=1 seeds=[40007]

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
| `g86_b46` | selfplay | 330,560 | 2366.6 (2387.6/2345.7) | 2405.4 | 1773.6 | PR_OPEN |
| `g86_b47` | selfplay | 362,560 | 2383.2 (2383.5/2383.0) | 2470.5 | 1828.0 | PR_OPEN |
| `g86_b48` | selfplay | 385,800 | 2335.6 (2289.3/2381.8) | 2406.8 | 1884.6 | CHECKPOINT |
| `g86_b49` | selfplay | 409,040 | 2350.2 (2341.9/2358.6) | 2394.3 | 1736.2 | CHECKPOINT |
| `g86_b50` | selfplay | 432,280 | 2376.8 (2352.6/2400.9) | 2384.9 | 1799.4 | CHECKPOINT |
