# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b11` (PR_OPEN)

- **Updated:** `2026-12-09 06:17:02 UTC` | **Elapsed:** `2.09h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2042.5 +/- 79.8** | #4/15 | 111-0-49 (69.4%) | 13.8 ms/t | wafflenn_im5:3-17 wafflenn:6-14 waffleopt:16-4 waffle:20-0 counter:19-1 |
| `pure_26r_50k` | **2067.3 +/- 79.6** | #4/15 | 115-0-45 (71.9%) | 13.9 ms/t | wafflenn_im5:6-14 wafflenn:8-12 waffleopt:20-0 waffle:18-2 counter:18-2 |
| `pure_16r_40k` | **1408.4 +/- 46.5** | #4/27 | 69-4-55 (55.5%) | 6.1 ms/t | wafflenn_im5:3-11 wafflenn:2-14 waffleopt:11-5 waffle:14-2 hivemind:8-6 |
| `search_26r_40k` | **2052.4 +/- 79.5** | #4/15 | 113-0-47 (70.6%) | 38.1 ms/t | wafflenn_im5:5-15 wafflenn:6-14 waffleopt:16-4 waffle:18-2 counter:18-2 |
| `search_26r_50k` | **2079.7 +/- 80.1** | #4/15 | 115-0-45 (71.9%) | 37.0 ms/t | wafflenn_im5:7-13 wafflenn:6-14 waffleopt:19-1 waffle:19-1 counter:19-1 |

### Wave `g8l_b11` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-48`, `wo t30=+91`), `midgame_passive=False` (`wn mid rdr/t=0.85`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 5-0-11 (210t) | 3%/1.28/0.92 (opp 14%/1.00/2.15) | 14%/0.93/0.85 (opp 41%/0.57/2.59) | +29 | -48 (`+0.16`) | -90 |
| `arena:waffleopt` | 12-0-4 (227t) | 11%/1.42/0.85 (opp 9%/0.91/1.59) | 20%/1.08/0.76 (opp 25%/0.90/0.87) | +34 | +74 (`+0.42`) | -40 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`4.3%` / mid=`17.4%` | `fl_redir_p`=`3.5%`
- **Value:** `val_mse`=`0.3059` | `sign_acc`=`88.1%` | `bias`=`+0.005`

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
