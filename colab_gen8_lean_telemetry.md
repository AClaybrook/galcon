# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b10` (CHECKPOINT)

- **Updated:** `2026-12-09 05:14:05 UTC` | **Elapsed:** `1.04h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1899.7 +/- 77.7** | #4/15 | 97-0-63 (60.6%) | 12.5 ms/t | wafflenn_im5:1-19 wafflenn:2-18 waffleopt:15-5 waffle:17-3 counter:18-2 |
| `pure_26r_50k` | **2012.4 +/- 79.0** | #4/15 | 109-0-51 (68.1%) | 13.2 ms/t | wafflenn_im5:4-16 wafflenn:7-13 waffleopt:18-2 waffle:16-4 counter:19-1 |
| `pure_16r_40k` | **1414.5 +/- 46.5** | #4/27 | 70-4-54 (56.2%) | 5.8 ms/t | wafflenn_im5:4-10 wafflenn:7-9 waffleopt:13-3 waffle:13-3 hivemind:8-6 |
| `search_26r_40k` | **1884.4 +/- 76.9** | #4/15 | 97-0-63 (60.6%) | 35.5 ms/t | wafflenn_im5:3-17 wafflenn:3-17 waffleopt:14-6 waffle:17-3 counter:13-7 |
| `search_26r_50k` | **2003.0 +/- 79.4** | #4/15 | 107-0-53 (66.9%) | 32.7 ms/t | wafflenn_im5:4-16 wafflenn:4-16 waffleopt:19-1 waffle:18-2 counter:18-2 |

### Wave `g8l_b10` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-157`, `wo t30=+74`), `midgame_passive=False` (`wn mid rdr/t=0.72`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (189t) | 3%/1.14/0.75 (opp 15%/1.02/1.61) | 10%/0.52/0.72 (opp 51%/0.60/1.74) | -23 | -157 (`-0.43`) | -228 |
| `arena:waffleopt` | 12-0-4 (209t) | 11%/1.28/0.83 (opp 7%/0.89/1.55) | 22%/0.56/0.65 (opp 31%/0.80/0.80) | +6 | +67 (`+0.45`) | -97 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`9.6%` / mid=`18.3%` | `fl_redir_p`=`0.7%`
- **Value:** `val_mse`=`0.2468` | `sign_acc`=`93.6%` | `bias`=`+0.003`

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
