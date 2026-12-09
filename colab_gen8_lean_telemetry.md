# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b13` (PR_OPEN)

- **Updated:** `2026-12-09 08:43:14 UTC` | **Elapsed:** `1.32h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2118.9 +/- 80.5** | #4/15 | 119-0-41 (74.4%) | 9.3 ms/t | wafflenn_im5:6-14 wafflenn:9-11 waffleopt:18-2 waffle:20-0 counter:20-0 |
| `pure_26r_50k` | **2287.9 +/- 83.4** | #2/15 | 135-0-25 (84.4%) | 8.4 ms/t | wafflenn_im5:9-11 wafflenn:13-7 waffleopt:19-1 waffle:20-0 counter:20-0 |
| `pure_16r_40k` | **1517.6 +/- 48.3** | #4/27 | 80-5-43 (64.5%) | 4.9 ms/t | wafflenn_im5:5-9 wafflenn:3-13 waffleopt:14-2 waffle:14-0 hivemind:11-5 |
| `search_26r_40k` | **2038.5 +/- 79.2** | #4/15 | 112-0-48 (70.0%) | 51.8 ms/t | wafflenn_im5:6-14 wafflenn:6-14 waffleopt:16-4 waffle:19-1 counter:19-1 |
| `search_26r_50k` | **2152.9 +/- 81.1** | #3/15 | 122-0-38 (76.2%) | 50.9 ms/t | wafflenn_im5:9-11 wafflenn:7-13 waffleopt:19-1 waffle:20-0 counter:20-0 |

### Wave `g8l_b13` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-10`, `wo t30=+88`), `midgame_passive=False` (`wn mid rdr/t=0.59`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 8-0-8 (214t) | 22%/1.00/0.72 (opp 13%/1.09/1.69) | 38%/0.86/0.59 (opp 23%/0.79/2.90) | +23 | -10 (`-0.02`) | -72 |
| `arena:waffleopt` | 14-0-2 (230t) | 36%/0.92/0.54 (opp 9%/0.95/1.45) | 71%/0.41/0.25 (opp 18%/1.02/0.83) | +30 | +32 (`+0.67`) | +16 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`9.5%` / mid=`23.5%` | `fl_redir_p`=`1.2%`
- **Value:** `val_mse`=`0.3002` | `sign_acc`=`88.1%` | `bias`=`+0.006`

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
