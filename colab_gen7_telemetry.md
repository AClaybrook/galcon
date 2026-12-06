# Gen 7 PFSP Self-Play Telemetry - `gen7_b2` (NEW_BEST)

- **Updated:** `2026-12-06 11:55:33 UTC` | **Elapsed:** `0.51h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1229.7 +/- 75.3** | #9/15 | 35-0-125 (21.9%) | 7.5 ms/t | wafflenn:0-20 waffleopt:0-20 waffle:0-20 counter:9-11 |
| `pure_26r_50k` | **1292.7 +/- 73.8** | #9/15 | 42-0-118 (26.2%) | 7.7 ms/t | wafflenn:1-19 waffleopt:2-18 waffle:2-18 counter:11-9 |
| `pure_16r_40k` | **1033.8 +/- 43.9** | #16/27 | 36-1-91 (28.5%) | 6.7 ms/t | wafflenn:0-16 waffleopt:5-11 waffle:4-12 hivemind:5-10 counter:12-4 |

### Wave `gen7_b2` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-200`, `wo t30=-160`), `midgame_passive=False` (`wn mid rdr/t=0.94`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-200, wo t30=-160): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (112t) | 16%/0.43/4.63 (opp 24%/0.93/0.99) | 82%/0.11/0.94 (opp 78%/0.23/0.21) | -178 | -200 (`-0.54`) | -143 |
| `arena:waffleopt` | 0-0-16 (118t) | 4%/0.70/6.30 (opp 9%/0.85/1.35) | 67%/0.21/2.49 (opp 14%/1.09/1.60) | -131 | -178 (`-0.25`) | -224 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen7_b1` | 2,592 | 1137.8 (1175.5/1100.2) | 0.0 | 845.0 | NEW_BEST |
| `gen7_b2` | 5,184 | 1261.2 (1229.7/1292.7) | 0.0 | 1033.8 | NEW_BEST |
