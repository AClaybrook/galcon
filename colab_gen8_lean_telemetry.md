# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b5` (CHECKPOINT)

- **Updated:** `2026-12-08 23:24:52 UTC` | **Elapsed:** `2.72h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1553.2 +/- 72.8** | #6/15 | 56-0-104 (35.0%) | 10.3 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:11-9 waffle:8-12 counter:11-9 |
| `pure_26r_50k` | **1713.1 +/- 74.3** | #4/15 | 77-0-83 (48.1%) | 9.9 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:15-5 waffle:12-8 counter:14-6 |
| `pure_16r_40k` | **1300.6 +/- 45.3** | #5/27 | 56-6-66 (46.1%) | 9.2 ms/t | wafflenn_im5:0-14 wafflenn:3-13 waffleopt:8-8 waffle:7-7 hivemind:12-4 |
| `search_26r_40k` | **1596.9 +/- 73.0** | #6/15 | 62-0-98 (38.8%) | 33.7 ms/t | wafflenn_im5:1-19 wafflenn:2-18 waffleopt:8-12 waffle:12-8 counter:13-7 |
| `search_26r_50k` | **1736.8 +/- 74.6** | #4/15 | 80-0-80 (50.0%) | 34.3 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:14-6 waffle:13-7 counter:15-5 |

### Wave `g8l_b5` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-159`, `wo t30=-26`), `midgame_passive=False` (`wn mid rdr/t=1.29`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (176t) | 8%/1.66/1.40 (opp 21%/1.04/0.89) | 19%/0.62/1.29 (opp 54%/0.63/0.79) | +2 | -159 (`-0.50`) | -310 |
| `arena:waffleopt` | 8-0-8 (197t) | 11%/1.80/1.49 (opp 5%/0.94/1.38) | 52%/0.52/0.77 (opp 32%/0.82/0.71) | +25 | -4 (`-0.07`) | -136 |

### Gen 8.5 Flight Recorder (`WARNING`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`100%`
- **Gate & Redir:** `P(HOLD)` open=`13.8%` / mid=`40.7%` | `fl_redir_p`=`35.9%`
- **Value:** `val_mse`=`0.2849` | `sign_acc`=`89.9%` | `bias`=`-0.113`
- **Alarms:** WARNING: redirect_spam (sec_fleet_fire_mid=0.359 > 0.35)

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g8l_b1` | selfplay | 9,248 | 1617.2 (1546.8/1687.6) | 1698.6 | 1120.1 | NEW_BEST |
| `g8l_b2` | selfplay | 18,480 | 1625.7 (1588.0/1663.3) | 1750.8 | 1280.3 | NEW_BEST |
| `g8l_b3` | selfplay | 27,728 | 1684.5 (1635.0/1734.1) | 1703.2 | 1259.7 | NEW_BEST |
| `g8l_b4` | selfplay | 36,960 | 1665.3 (1592.6/1738.1) | 1757.9 | 1250.7 | CHECKPOINT |
| `g8l_b5` | selfplay | 46,208 | 1633.2 (1553.2/1713.1) | 1666.8 | 1300.6 | CHECKPOINT |
