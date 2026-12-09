# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b12` (PR_OPEN)

- **Updated:** `2026-12-09 07:22:21 UTC` | **Elapsed:** `3.18h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2068.2 +/- 79.7** | #4/15 | 115-0-45 (71.9%) | 11.8 ms/t | wafflenn_im5:5-15 wafflenn:6-14 waffleopt:19-1 waffle:19-1 counter:18-2 |
| `pure_26r_50k` | **2185.1 +/- 81.9** | #3/15 | 124-0-36 (77.5%) | 11.6 ms/t | wafflenn_im5:6-14 wafflenn:10-10 waffleopt:20-0 waffle:20-0 counter:20-0 |
| `pure_16r_40k` | **1525.4 +/- 48.6** | #4/27 | 82-2-44 (64.8%) | 6.7 ms/t | wafflenn_im5:3-11 wafflenn:3-13 waffleopt:15-1 waffle:15-1 hivemind:12-4 |
| `search_26r_40k` | **2008.0 +/- 78.8** | #4/15 | 109-0-51 (68.1%) | 42.2 ms/t | wafflenn_im5:6-14 wafflenn:8-12 waffleopt:16-4 waffle:17-3 counter:18-2 |
| `search_26r_50k` | **2181.8 +/- 81.7** | #3/15 | 124-0-36 (77.5%) | 35.3 ms/t | wafflenn_im5:9-11 wafflenn:9-11 waffleopt:20-0 waffle:20-0 counter:20-0 |

### Wave `g8l_b12` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-5`, `wo t30=+124`), `midgame_passive=False` (`wn mid rdr/t=1.28`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 6-0-10 (186t) | 13%/1.41/0.81 (opp 17%/1.08/1.84) | 30%/1.15/1.28 (opp 38%/0.70/2.55) | +14 | -5 (`+0.22`) | -84 |
| `arena:waffleopt` | 15-0-1 (221t) | 30%/1.16/0.73 (opp 10%/0.92/1.37) | 39%/1.21/0.89 (opp 21%/0.95/0.64) | +20 | +79 (`+0.74`) | +11 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`7.4%` / mid=`18.8%` | `fl_redir_p`=`8.2%`
- **Value:** `val_mse`=`0.2870` | `sign_acc`=`88.1%` | `bias`=`+0.031`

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
