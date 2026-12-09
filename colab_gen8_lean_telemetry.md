# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b16` (CHECKPOINT)

- **Updated:** `2026-12-09 12:09:36 UTC` | **Elapsed:** `1.06h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2074.3 +/- 79.6** | #4/15 | 116-0-44 (72.5%) | 9.4 ms/t | wafflenn_im5:5-15 wafflenn:9-11 waffleopt:19-1 waffle:17-3 counter:18-2 |
| `pure_26r_50k` | **2280.3 +/- 83.3** | #2/15 | 134-0-26 (83.8%) | 9.2 ms/t | wafflenn_im5:10-10 wafflenn:11-9 waffleopt:20-0 waffle:19-1 counter:19-1 |
| `pure_16r_40k` | **1695.6 +/- 51.9** | #2/27 | 98-3-27 (77.7%) | 4.5 ms/t | wafflenn_im5:6-8 wafflenn:6-10 waffleopt:14-2 waffle:16-0 hivemind:12-4 |
| `search_26r_40k` | **2080.9 +/- 79.5** | #4/15 | 117-0-43 (73.1%) | 50.5 ms/t | wafflenn_im5:9-11 wafflenn:8-12 waffleopt:19-1 waffle:17-3 counter:18-2 |
| `search_26r_50k` | **2172.9 +/- 81.3** | #3/15 | 124-0-36 (77.5%) | 50.9 ms/t | wafflenn_im5:9-11 wafflenn:8-12 waffleopt:20-0 waffle:18-2 counter:20-0 |

### Wave `g8l_b16` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+26`, `wo t30=+99`), `midgame_passive=False` (`wn mid rdr/t=0.85`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 8-0-8 (210t) | 13%/1.23/0.89 (opp 15%/1.06/1.64) | 35%/0.86/0.85 (opp 32%/0.75/2.38) | +22 | +26 (`+0.14`) | -43 |
| `arena:waffleopt` | 15-0-1 (222t) | 24%/1.19/0.71 (opp 10%/0.93/1.58) | 64%/0.69/0.50 (opp 20%/0.98/0.88) | +40 | +94 (`+0.73`) | +34 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`10.1%` / mid=`21.6%` | `fl_redir_p`=`7.0%`
- **Value:** `val_mse`=`0.3159` | `sign_acc`=`87.2%` | `bias`=`+0.009`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g8l_b1` | selfplay | 9,248 | 1617.2 (1546.8/1687.6) | 1698.6 | 1120.1 | NEW_BEST |
| `g8l_b2` | selfplay | 18,480 | 1625.7 (1588.0/1663.3) | 1750.8 | 1280.3 | NEW_BEST |
| `g8l_b3` | selfplay | 27,728 | 1684.5 (1635.0/1734.1) | 1703.2 | 1259.7 | NEW_BEST |
| `g8l_b4` | selfplay | 36,960 | 1665.3 (1592.6/1738.1) | 1757.9 | 1250.7 | CHECKPOINT |
| `g8l_b5` | selfplay | 46,208 | 1633.2 (1553.2/1713.1) | 1666.8 | 1300.6 | CHECKPOINT |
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
