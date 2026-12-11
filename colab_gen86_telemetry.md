# Gen 8.6 (`4L/D=128`) Telemetry - `g86_b36` (CHECKPOINT)

- **Updated:** `2026-12-11 12:10:56 UTC` | **Elapsed:** `2.92h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2057.6 +/- 81.9** | #4/15 | 55-0-45 (55.0%) | 66.4 ms/t | wafflenn_im5:4-16 wafflenn:5-15 waffleopt:16-4 waffle:18-2 |
| `pure_26r_50k` | **2163.4 +/- 83.0** | #3/15 | 63-0-37 (63.0%) | 66.6 ms/t | wafflenn_im5:5-15 wafflenn:10-10 waffleopt:19-1 waffle:20-0 |
| `pure_16r_40k` | **1587.0 +/- 51.2** | #4/27 | 57-3-36 (60.9%) | 37.3 ms/t | wafflenn_im5:4-10 wafflenn:4-12 waffleopt:14-2 waffle:16-0 hivemind:10-6 |
| `search_26r_40k` | **2167.1 +/- 83.2** | #3/15 | 63-0-37 (63.0%) | 174.8 ms/t | wafflenn_im5:3-17 wafflenn:7-13 waffleopt:19-1 waffle:20-0 |
| `search_26r_50k` | **2323.6 +/- 85.4** | #1/15 | 77-0-23 (77.0%) | 188.8 ms/t | wafflenn_im5:8-12 wafflenn:15-5 waffleopt:20-0 waffle:20-0 |

### Wave `g86_b36` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-50`, `wo t30=+60`), `midgame_passive=False` (`wn mid rdr/t=0.63`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 4-0-12 (192t) | 18%/1.13/0.48 (opp 18%/1.14/1.45) | 10%/1.07/0.63 (opp 50%/0.78/1.25) | -42 | -50 (`+0.04`) | -78 |
| `arena:waffleopt` | 13-0-3 (182t) | 18%/1.20/0.56 (opp 11%/0.83/1.37) | 14%/1.64/0.44 (opp 26%/0.80/1.00) | +24 | +117 (`+0.66`) | +105 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`90%`
- **Gate & Redir:** `P(HOLD)` open=`12.3%` / mid=`7.9%` | `fl_redir_p`=`1.9%`
- **Value:** `val_mse`=`0.6023` | `sign_acc`=`76.5%` | `bias`=`+0.021`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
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
| `g86_b35` | selfplay | 14,040 | 2115.6 (2109.5/2121.6) | 2245.2 | 1487.2 | CHECKPOINT |
| `g86_b36` | selfplay | 28,080 | 2110.5 (2057.6/2163.4) | 2245.3 | 1587.0 | CHECKPOINT |
