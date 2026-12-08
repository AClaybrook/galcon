# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b2` (NEW_BEST)

- **Updated:** `2026-12-08 19:16:16 UTC` | **Elapsed:** `2.30h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1588.0 +/- 72.9** | #6/15 | 61-0-99 (38.1%) | 10.0 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:9-11 waffle:10-10 counter:12-8 |
| `pure_26r_50k` | **1663.3 +/- 73.5** | #5/15 | 71-0-89 (44.4%) | 10.0 ms/t | wafflenn_im5:0-20 wafflenn:3-17 waffleopt:13-7 waffle:13-7 counter:16-4 |
| `pure_16r_40k` | **1280.3 +/- 45.2** | #5/27 | 53-6-69 (43.8%) | 8.9 ms/t | wafflenn_im5:0-14 wafflenn:0-16 waffleopt:11-5 waffle:11-3 hivemind:6-10 |
| `search_26r_40k` | **1697.2 +/- 74.0** | #4/15 | 75-0-85 (46.9%) | 33.2 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:10-10 waffle:10-10 counter:14-6 |
| `search_26r_50k` | **1804.5 +/- 75.6** | #4/15 | 88-0-72 (55.0%) | 34.0 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:14-6 waffle:17-3 counter:18-2 |

### Wave `g8l_b2` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-55`, `wo t30=-33`), `midgame_passive=False` (`wn mid rdr/t=1.27`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (183t) | 16%/0.97/3.17 (opp 28%/1.00/0.83) | 21%/0.46/1.27 (opp 59%/0.58/0.69) | -17 | -55 (`-0.21`) | -157 |
| `arena:waffleopt` | 7-0-9 (212t) | 10%/0.92/2.06 (opp 11%/0.83/1.35) | 46%/0.56/1.56 (opp 28%/0.77/1.03) | -8 | -16 (`+0.00`) | -119 |

### Gen 8.5 Flight Recorder (`WARNING`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`13.3%` / mid=`28.9%` | `fl_redir_p`=`50.4%`
- **Value:** `val_mse`=`0.4452` | `sign_acc`=`82.6%` | `bias`=`+0.050`
- **Alarms:** WARNING: redirect_spam (sec_fleet_fire_mid=0.504 > 0.35)

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g8l_b1` | selfplay | 9,248 | 1617.2 (1546.8/1687.6) | 1698.6 | 1120.1 | NEW_BEST |
| `g8l_b2` | selfplay | 18,480 | 1625.7 (1588.0/1663.3) | 1750.8 | 1280.3 | NEW_BEST |
