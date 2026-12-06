# Gen 7 PFSP Self-Play Telemetry - `gen7_b4` (CHECKPOINT)

- **Updated:** `2026-12-06 13:16:00 UTC` | **Elapsed:** `0.45h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1183.7 +/- 77.1** | #9/15 | 30-0-130 (18.8%) | 7.7 ms/t | wafflenn:0-20 waffleopt:1-19 waffle:0-20 counter:2-18 |
| `pure_26r_50k` | **1318.8 +/- 73.9** | #9/15 | 44-0-116 (27.5%) | 7.7 ms/t | wafflenn:0-20 waffleopt:2-18 waffle:3-17 counter:7-13 |
| `pure_16r_40k` | **1082.1 +/- 43.2** | #9/27 | 42-1-85 (33.2%) | 6.4 ms/t | wafflenn:0-16 waffleopt:7-9 waffle:7-9 hivemind:3-13 counter:11-5 |

### Wave `gen7_b4` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-152`, `wo t30=-58`), `midgame_passive=False` (`wn mid rdr/t=0.74`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-152, wo t30=-58): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (132t) | 18%/0.92/5.88 (opp 22%/1.06/1.10) | 81%/0.14/0.74 (opp 67%/0.43/0.31) | -113 | -152 (`-0.54`) | -220 |
| `arena:waffleopt` | 1-0-15 (134t) | 19%/0.94/4.12 (opp 8%/0.89/1.67) | 65%/0.30/0.95 (opp 8%/1.28/2.11) | -82 | -153 (`-0.50`) | -214 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen7_b1` | 2,592 | 1137.8 (1175.5/1100.2) | 0.0 | 845.0 | NEW_BEST |
| `gen7_b2` | 5,184 | 1261.2 (1229.7/1292.7) | 0.0 | 1033.8 | NEW_BEST |
| `gen7_b3` | 7,776 | 1322.9 (1318.2/1327.6) | 0.0 | 1025.9 | NEW_BEST |
| `gen7_b4` | 10,368 | 1251.2 (1183.7/1318.8) | 0.0 | 1082.1 | CHECKPOINT |
