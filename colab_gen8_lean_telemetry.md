# Gen 8.5 Lean (`2L/D=96`) Telemetry - `g8l_b1` (NEW_BEST)

- **Updated:** `2026-12-08 18:04:09 UTC` | **Elapsed:** `1.10h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1546.8 +/- 72.9** | #7/15 | 55-0-105 (34.4%) | 9.5 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:7-13 waffle:10-10 counter:14-6 |
| `pure_26r_50k` | **1687.6 +/- 73.9** | #4/15 | 74-0-86 (46.2%) | 9.2 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:15-5 waffle:11-9 counter:12-8 |
| `pure_16r_40k` | **1120.1 +/- 45.4** | #8/27 | 37-1-90 (29.3%) | 8.6 ms/t | wafflenn_im5:1-15 wafflenn:1-15 waffleopt:8-8 waffle:5-10 hivemind:8-8 |
| `search_26r_40k` | **1649.9 +/- 73.4** | #5/15 | 69-0-91 (43.1%) | 31.9 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:7-13 waffle:10-10 counter:15-5 |
| `search_26r_50k` | **1747.2 +/- 74.8** | #4/15 | 81-0-79 (50.6%) | 31.6 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:15-5 waffle:17-3 counter:17-3 |

### Wave `g8l_b1` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-228`, `wo t30=+8`), `midgame_passive=False` (`wn mid rdr/t=1.05`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (171t) | 10%/1.02/3.82 (opp 28%/0.96/0.77) | 23%/0.35/1.05 (opp 60%/0.67/0.50) | -61 | -228 (`-0.84`) | -276 |
| `arena:waffleopt` | 4-0-12 (190t) | 14%/1.01/4.28 (opp 10%/0.89/1.62) | 39%/0.29/0.78 (opp 43%/0.72/0.84) | -52 | -60 (`-0.41`) | -200 |

### Gen 8.5 Flight Recorder (`WARNING`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`10.4%` / mid=`34.6%` | `fl_redir_p`=`41.4%`
- **Value:** `val_mse`=`0.4202` | `sign_acc`=`81.7%` | `bias`=`-0.093`
- **Alarms:** WARNING: redirect_spam (sec_fleet_fire_mid=0.414 > 0.35)

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g8l_b1` | selfplay | 9,248 | 1617.2 (1546.8/1687.6) | 1698.6 | 1120.1 | NEW_BEST |
