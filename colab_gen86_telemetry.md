# Gen 8.6 (`4L/D=128`) Telemetry - `g86_b47` (PR_OPEN)

- **Updated:** `2026-12-12 02:16:51 UTC` | **Elapsed:** `3.53h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2383.5 +/- 77.1** | #2/22 | 126-0-34 (78.8%) | 5.3 ms/t | wafflenn_im5:16-4 wafflenn:17-3 waffleopt:20-0 waffle:18-2 |
| `pure_26r_50k` | **2383.0 +/- 77.0** | #2/22 | 125-0-35 (78.1%) | 5.3 ms/t | wafflenn_im5:13-7 wafflenn:17-3 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1828.0 +/- 48.4** | #2/34 | 89-14-25 (75.0%) | 4.4 ms/t | wafflenn_im5:9-5 wafflenn:13-3 waffleopt:14-0 waffle:13-1 hivemind:14-0 |
| `search_26r_40k` | **2525.9 +/- 81.5** | #1/22 | 141-0-19 (88.1%) | 25.7 ms/t | wafflenn_im5:19-1 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2415.1 +/- 77.7** | #1/22 | 129-0-31 (80.6%) | 25.3 ms/t | wafflenn_im5:14-6 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |

### Wave `g86_b47` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+14`, `wo t30=+105`), `midgame_passive=False` (`wn mid rdr/t=0.96`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 14-0-2 (236t) | 9%/1.08/0.53 (opp 11%/1.10/1.84) | 4%/1.05/0.96 (opp 21%/0.77/3.91) | +35 | +14 (`+0.40`) | +12 |
| `arena:waffleopt` | 16-0-0 (217t) | 5%/1.11/0.63 (opp 6%/0.85/1.64) | 6%/1.07/0.85 (opp 22%/0.86/0.74) | +31 | +188 (`+0.92`) | +84 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`3.0%` / mid=`14.0%` | `fl_redir_p`=`1.4%`
- **Value:** `val_mse`=`0.3453` | `sign_acc`=`87.9%` | `bias`=`+0.002`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
| `g86_b46` | selfplay | 330,560 | 2366.6 (2387.6/2345.7) | 2405.4 | 1773.6 | PR_OPEN |
| `g86_b47` | selfplay | 362,560 | 2383.2 (2383.5/2383.0) | 2470.5 | 1828.0 | PR_OPEN |
