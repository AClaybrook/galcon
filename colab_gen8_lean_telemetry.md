# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b3` (NEW_BEST)

- **Updated:** `2026-12-08 20:35:15 UTC` | **Elapsed:** `3.61h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1635.0 +/- 73.3** | #5/15 | 67-0-93 (41.9%) | 9.5 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:12-8 waffle:9-11 counter:12-8 |
| `pure_26r_50k` | **1734.1 +/- 74.5** | #4/15 | 80-0-80 (50.0%) | 9.7 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:16-4 waffle:14-6 counter:15-5 |
| `pure_16r_40k` | **1259.7 +/- 44.9** | #5/27 | 54-0-74 (42.2%) | 9.0 ms/t | wafflenn_im5:1-15 wafflenn:4-12 waffleopt:11-5 waffle:8-8 hivemind:8-8 |
| `search_26r_40k` | **1635.0 +/- 73.3** | #5/15 | 67-0-93 (41.9%) | 32.3 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:9-11 waffle:12-8 counter:16-4 |
| `search_26r_50k` | **1771.3 +/- 75.2** | #4/15 | 84-0-76 (52.5%) | 32.6 ms/t | wafflenn_im5:0-20 wafflenn:3-17 waffleopt:17-3 waffle:18-2 counter:17-3 |

### Wave `g8l_b3` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-163`, `wo t30=+44`), `midgame_passive=False` (`wn mid rdr/t=1.99`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (186t) | 21%/0.97/2.12 (opp 17%/1.23/0.88) | 17%/0.46/1.99 (opp 57%/0.63/0.90) | +1 | -163 (`-0.60`) | -244 |
| `arena:waffleopt` | 8-0-8 (201t) | 30%/0.82/1.97 (opp 5%/0.95/1.61) | 46%/0.51/1.10 (opp 43%/0.69/1.01) | +22 | -9 (`+0.25`) | -149 |

### Gen 8.5 Flight Recorder (`WARNING`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`11.4%` / mid=`23.8%` | `fl_redir_p`=`44.5%`
- **Value:** `val_mse`=`0.3316` | `sign_acc`=`80.9%` | `bias`=`+0.019`
- **Alarms:** WARNING: redirect_spam (sec_fleet_fire_mid=0.445 > 0.35)

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g8l_b1` | selfplay | 9,248 | 1617.2 (1546.8/1687.6) | 1698.6 | 1120.1 | NEW_BEST |
| `g8l_b2` | selfplay | 18,480 | 1625.7 (1588.0/1663.3) | 1750.8 | 1280.3 | NEW_BEST |
| `g8l_b3` | selfplay | 27,728 | 1684.5 (1635.0/1734.1) | 1703.2 | 1259.7 | NEW_BEST |
