# Gen 7 PFSP Self-Play Telemetry - `gen7_b5` (NEW_BEST)

- **Updated:** `2026-12-06 13:30:01 UTC` | **Elapsed:** `0.69h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1394.4 +/- 73.0** | #8/15 | 53-0-107 (33.1%) | 7.7 ms/t | wafflenn:1-19 waffleopt:4-16 waffle:5-15 counter:7-13 |
| `pure_26r_50k` | **1406.8 +/- 72.8** | #8/15 | 55-0-105 (34.4%) | 7.5 ms/t | wafflenn:0-20 waffleopt:4-16 waffle:5-15 counter:10-10 |
| `pure_16r_40k` | **1091.8 +/- 43.0** | #9/27 | 44-0-84 (34.4%) | 6.6 ms/t | wafflenn:1-15 waffleopt:9-7 waffle:6-10 hivemind:7-9 counter:9-7 |

### Wave `gen7_b5` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-137`, `wo t30=-65`), `midgame_passive=False` (`wn mid rdr/t=2.25`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-137, wo t30=-65): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (121t) | 9%/0.99/7.43 (opp 22%/1.00/1.45) | 74%/0.19/2.25 (opp 70%/0.44/0.23) | -101 | -137 (`-0.65`) | -190 |
| `arena:waffleopt` | 1-0-15 (152t) | 11%/1.05/6.72 (opp 7%/0.92/1.80) | 68%/0.31/1.47 (opp 7%/1.27/1.85) | -76 | -78 (`-0.43`) | -100 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen7_b1` | 2,592 | 1137.8 (1175.5/1100.2) | 0.0 | 845.0 | NEW_BEST |
| `gen7_b2` | 5,184 | 1261.2 (1229.7/1292.7) | 0.0 | 1033.8 | NEW_BEST |
| `gen7_b3` | 7,776 | 1322.9 (1318.2/1327.6) | 0.0 | 1025.9 | NEW_BEST |
| `gen7_b4` | 10,368 | 1251.2 (1183.7/1318.8) | 0.0 | 1082.1 | CHECKPOINT |
| `gen7_b5` | 12,960 | 1400.6 (1394.4/1406.8) | 0.0 | 1091.8 | NEW_BEST |
