# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b8` (PR_OPEN)

- **Updated:** `2026-12-09 03:15:25 UTC` | **Elapsed:** `2.20h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1901.7 +/- 77.0** | #4/15 | 97-4-59 (61.9%) | 10.5 ms/t | wafflenn_im5:5-15 wafflenn:4-16 waffleopt:14-6 waffle:16-4 counter:17-3 |
| `pure_26r_50k` | **1902.7 +/- 77.0** | #4/15 | 99-0-61 (61.9%) | 9.3 ms/t | wafflenn_im5:5-15 wafflenn:4-16 waffleopt:14-6 waffle:17-3 counter:18-2 |
| `pure_16r_40k` | **1413.0 +/- 46.6** | #4/27 | 69-6-53 (56.2%) | 5.5 ms/t | wafflenn_im5:3-11 wafflenn:4-12 waffleopt:9-7 waffle:10-6 hivemind:13-1 |
| `search_26r_40k` | **1890.4 +/- 77.2** | #4/15 | 97-0-63 (60.6%) | 36.3 ms/t | wafflenn_im5:5-15 wafflenn:2-18 waffleopt:15-5 waffle:19-1 counter:19-1 |
| `search_26r_50k` | **1881.5 +/- 76.7** | #4/15 | 97-0-63 (60.6%) | 34.1 ms/t | wafflenn_im5:8-12 wafflenn:2-18 waffleopt:15-5 waffle:18-2 counter:18-2 |

### Wave `g8l_b8` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-51`, `wo t30=+70`), `midgame_passive=False` (`wn mid rdr/t=0.66`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 3-0-13 (210t) | 6%/1.30/1.30 (opp 13%/1.07/1.48) | 17%/0.50/0.66 (opp 60%/0.60/0.78) | -25 | -51 (`-0.26`) | -113 |
| `arena:waffleopt` | 11-0-5 (167t) | 12%/1.21/0.99 (opp 11%/0.78/1.45) | 52%/0.54/0.31 (opp 33%/0.79/0.79) | +41 | -1 (`+0.39`) | +16 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`10.5%` / mid=`22.8%` | `fl_redir_p`=`1.3%`
- **Value:** `val_mse`=`0.3010` | `sign_acc`=`89.0%` | `bias`=`+0.029`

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
