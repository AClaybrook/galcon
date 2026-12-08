# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b4` (CHECKPOINT)

- **Updated:** `2026-12-08 22:03:59 UTC` | **Elapsed:** `1.37h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1592.6 +/- 73.1** | #6/15 | 61-0-99 (38.1%) | 11.0 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:12-8 waffle:11-9 counter:10-10 |
| `pure_26r_50k` | **1738.1 +/- 74.6** | #4/15 | 80-0-80 (50.0%) | 11.2 ms/t | wafflenn_im5:0-20 wafflenn:3-17 waffleopt:14-6 waffle:15-5 counter:16-4 |
| `pure_16r_40k` | **1250.7 +/- 44.9** | #5/27 | 50-6-72 (41.4%) | 9.9 ms/t | wafflenn_im5:0-14 wafflenn:2-14 waffleopt:9-6 waffle:10-5 hivemind:10-5 |
| `search_26r_40k` | **1691.5 +/- 74.0** | #4/15 | 74-0-86 (46.2%) | 35.3 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:11-9 waffle:13-7 counter:14-6 |
| `search_26r_50k` | **1824.3 +/- 76.4** | #4/15 | 89-0-71 (55.6%) | 36.3 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:15-5 waffle:18-2 counter:18-2 |

### Wave `g8l_b4` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-178`, `wo t30=+16`), `midgame_passive=False` (`wn mid rdr/t=0.93`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (189t) | 7%/1.39/1.05 (opp 14%/1.01/1.62) | 7%/0.52/0.93 (opp 58%/0.75/0.71) | -11 | -178 (`-0.67`) | -244 |
| `arena:waffleopt` | 9-0-7 (206t) | 11%/1.54/0.70 (opp 8%/0.92/1.31) | 23%/0.87/0.59 (opp 37%/0.66/0.77) | +14 | -68 (`+0.06`) | -84 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`13.7%` / mid=`36.4%` | `fl_redir_p`=`1.4%`
- **Value:** `val_mse`=`0.2516` | `sign_acc`=`92.7%` | `bias`=`-0.108`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g8l_b1` | selfplay | 9,248 | 1617.2 (1546.8/1687.6) | 1698.6 | 1120.1 | NEW_BEST |
| `g8l_b2` | selfplay | 18,480 | 1625.7 (1588.0/1663.3) | 1750.8 | 1280.3 | NEW_BEST |
| `g8l_b3` | selfplay | 27,728 | 1684.5 (1635.0/1734.1) | 1703.2 | 1259.7 | NEW_BEST |
| `g8l_b4` | selfplay | 36,960 | 1665.3 (1592.6/1738.1) | 1757.9 | 1250.7 | CHECKPOINT |
