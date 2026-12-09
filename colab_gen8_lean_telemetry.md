# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b7` (PR_OPEN)

- **Updated:** `2026-12-09 02:13:24 UTC` | **Elapsed:** `1.16h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1856.9 +/- 76.8** | #4/15 | 93-0-67 (58.1%) | 11.2 ms/t | wafflenn_im5:0-20 wafflenn:4-16 waffleopt:14-6 waffle:15-5 counter:17-3 |
| `pure_26r_50k` | **1815.2 +/- 75.9** | #4/15 | 89-0-71 (55.6%) | 10.7 ms/t | wafflenn_im5:2-18 wafflenn:0-20 waffleopt:17-3 waffle:15-5 counter:16-4 |
| `pure_16r_40k` | **1429.8 +/- 47.3** | #4/27 | 72-2-54 (57.0%) | 5.6 ms/t | wafflenn_im5:0-14 wafflenn:2-14 waffleopt:13-3 waffle:15-1 hivemind:13-3 |
| `search_26r_40k` | **1786.6 +/- 75.2** | #4/15 | 85-2-73 (53.8%) | 38.3 ms/t | wafflenn_im5:1-19 wafflenn:4-16 waffleopt:14-6 waffle:10-10 counter:18-2 |
| `search_26r_50k` | **1872.2 +/- 77.4** | #4/15 | 94-0-66 (58.8%) | 35.7 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:16-4 waffle:19-1 counter:19-1 |

### Wave `g8l_b7` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-61`, `wo t30=+65`), `midgame_passive=False` (`wn mid rdr/t=0.51`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 4-0-12 (186t) | 9%/1.29/0.82 (opp 20%/0.95/1.19) | 22%/0.87/0.51 (opp 45%/0.68/1.64) | +4 | -61 (`-0.05`) | -147 |
| `arena:waffleopt` | 10-0-6 (185t) | 9%/1.42/0.99 (opp 9%/0.85/1.24) | 44%/0.60/0.42 (opp 36%/0.66/0.85) | +27 | -67 (`+0.16`) | -217 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`7.5%` / mid=`18.9%` | `fl_redir_p`=`2.7%`
- **Value:** `val_mse`=`0.3529` | `sign_acc`=`86.2%` | `bias`=`+0.085`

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
