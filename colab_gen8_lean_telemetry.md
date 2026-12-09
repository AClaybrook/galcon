# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b6` (PR_OPEN)

- **Updated:** `2026-12-09 00:48:55 UTC` | **Elapsed:** `4.12h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1743.0 +/- 74.6** | #4/15 | 81-0-79 (50.6%) | 9.7 ms/t | wafflenn_im5:1-19 wafflenn:2-18 waffleopt:13-7 waffle:14-6 counter:16-4 |
| `pure_26r_50k` | **1855.7 +/- 77.1** | #4/15 | 92-0-68 (57.5%) | 9.6 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:16-4 waffle:19-1 counter:20-0 |
| `pure_16r_40k` | **1346.9 +/- 45.8** | #4/27 | 62-4-62 (50.0%) | 9.5 ms/t | wafflenn_im5:0-14 wafflenn:4-12 waffleopt:7-9 waffle:11-5 hivemind:9-7 |
| `search_26r_40k` | **1786.0 +/- 75.2** | #4/15 | 84-4-72 (53.8%) | 34.4 ms/t | wafflenn_im5:0-20 wafflenn:4-16 waffleopt:12-8 waffle:15-5 counter:17-3 |
| `search_26r_50k` | **1878.5 +/- 76.9** | #4/15 | 96-0-64 (60.0%) | 34.3 ms/t | wafflenn_im5:1-19 wafflenn:4-16 waffleopt:15-5 waffle:19-1 counter:18-2 |

### Wave `g8l_b6` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-49`, `wo t30=+8`), `midgame_passive=False` (`wn mid rdr/t=0.88`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (176t) | 14%/1.20/1.23 (opp 19%/0.89/1.35) | 18%/0.58/0.88 (opp 52%/0.55/0.95) | -34 | -49 (`-0.26`) | -182 |
| `arena:waffleopt` | 10-0-6 (190t) | 12%/1.55/1.47 (opp 9%/0.81/1.46) | 58%/0.68/0.58 (opp 24%/0.79/0.95) | +6 | -43 (`+0.05`) | -72 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`90%`
- **Gate & Redir:** `P(HOLD)` open=`15.1%` / mid=`42.3%` | `fl_redir_p`=`15.1%`
- **Value:** `val_mse`=`0.2746` | `sign_acc`=`89.9%` | `bias`=`-0.120`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g8l_b1` | selfplay | 9,248 | 1617.2 (1546.8/1687.6) | 1698.6 | 1120.1 | NEW_BEST |
| `g8l_b2` | selfplay | 18,480 | 1625.7 (1588.0/1663.3) | 1750.8 | 1280.3 | NEW_BEST |
| `g8l_b3` | selfplay | 27,728 | 1684.5 (1635.0/1734.1) | 1703.2 | 1259.7 | NEW_BEST |
| `g8l_b4` | selfplay | 36,960 | 1665.3 (1592.6/1738.1) | 1757.9 | 1250.7 | CHECKPOINT |
| `g8l_b5` | selfplay | 46,208 | 1633.2 (1553.2/1713.1) | 1666.8 | 1300.6 | CHECKPOINT |
| `g8l_b6` | selfplay | 55,440 | 1799.3 (1743.0/1855.7) | 1832.2 | 1346.9 | PR_OPEN |
