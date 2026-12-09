# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b9` (PR_OPEN)

- **Updated:** `2026-12-09 04:09:51 UTC` | **Elapsed:** `3.11h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1972.8 +/- 78.6** | #4/15 | 105-0-55 (65.6%) | 9.6 ms/t | wafflenn_im5:4-16 wafflenn:3-17 waffleopt:17-3 waffle:16-4 counter:17-3 |
| `pure_26r_50k` | **1994.2 +/- 79.4** | #4/15 | 106-0-54 (66.2%) | 8.5 ms/t | wafflenn_im5:4-16 wafflenn:0-20 waffleopt:19-1 waffle:19-1 counter:20-0 |
| `pure_16r_40k` | **1350.1 +/- 45.7** | #4/27 | 63-3-62 (50.4%) | 5.1 ms/t | wafflenn_im5:3-12 wafflenn:4-12 waffleopt:12-4 waffle:11-5 hivemind:7-9 |
| `search_26r_40k` | **1940.9 +/- 78.0** | #4/15 | 102-0-58 (63.7%) | 33.4 ms/t | wafflenn_im5:3-17 wafflenn:5-15 waffleopt:15-5 waffle:17-3 counter:18-2 |
| `search_26r_50k` | **2052.9 +/- 80.4** | #4/15 | 111-0-49 (69.4%) | 29.5 ms/t | wafflenn_im5:4-16 wafflenn:4-16 waffleopt:19-1 waffle:19-1 counter:20-0 |

### Wave `g8l_b9` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-71`, `wo t30=+50`), `midgame_passive=False` (`wn mid rdr/t=1.38`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 3-0-13 (202t) | 4%/1.27/0.96 (opp 20%/0.93/1.34) | 13%/0.79/1.38 (opp 53%/0.52/1.00) | -9 | -71 (`-0.10`) | -86 |
| `arena:waffleopt` | 13-0-3 (219t) | 7%/1.45/0.95 (opp 8%/0.88/1.45) | 57%/0.66/0.73 (opp 25%/0.76/0.76) | +29 | +32 (`+0.56`) | +2 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`6.1%` / mid=`20.8%` | `fl_redir_p`=`5.2%`
- **Value:** `val_mse`=`0.2909` | `sign_acc`=`89.0%` | `bias`=`+0.022`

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
