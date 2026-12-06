# Gen 7 PFSP Self-Play Telemetry - `gen7_b10` (CHECKPOINT)

- **Updated:** `2026-12-06 14:39:56 UTC` | **Elapsed:** `1.85h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1347.1 +/- 73.6** | #9/15 | 47-0-113 (29.4%) | 8.1 ms/t | wafflenn:1-19 waffleopt:2-18 waffle:4-16 counter:7-13 |
| `pure_26r_50k` | **1442.8 +/- 72.5** | #7/15 | 60-0-100 (37.5%) | 8.1 ms/t | wafflenn:0-20 waffleopt:5-15 waffle:8-12 counter:8-12 |
| `pure_16r_40k` | **803.7 +/- 55.5** | #20/27 | 14-0-114 (10.9%) | 6.7 ms/t | wafflenn:0-16 waffleopt:3-13 waffle:2-14 hivemind:2-14 counter:2-14 |

### Wave `gen7_b10` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-122`, `wo t30=-64`), `midgame_passive=False` (`wn mid rdr/t=1.93`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-122, wo t30=-64): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (123t) | 27%/0.99/1.76 (opp 19%/1.09/1.24) | 72%/0.36/1.93 (opp 41%/0.95/0.38) | -35 | -122 (`-0.60`) | -183 |
| `arena:waffleopt` | 0-0-16 (132t) | 23%/1.09/2.40 (opp 6%/1.00/1.62) | 81%/0.31/0.33 (opp 3%/1.37/1.29) | -12 | -123 (`-0.38`) | -196 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen7_b1` | 2,592 | 1137.8 (1175.5/1100.2) | 0.0 | 845.0 | NEW_BEST |
| `gen7_b2` | 5,184 | 1261.2 (1229.7/1292.7) | 0.0 | 1033.8 | NEW_BEST |
| `gen7_b3` | 7,776 | 1322.9 (1318.2/1327.6) | 0.0 | 1025.9 | NEW_BEST |
| `gen7_b4` | 10,368 | 1251.2 (1183.7/1318.8) | 0.0 | 1082.1 | CHECKPOINT |
| `gen7_b5` | 12,960 | 1400.6 (1394.4/1406.8) | 0.0 | 1091.8 | NEW_BEST |
| `gen7_b6` | 15,552 | 1398.1 (1313.3/1482.9) | 0.0 | 1077.1 | CHECKPOINT |
| `gen7_b7` | 18,144 | 1381.2 (1379.3/1383.0) | 0.0 | 997.2 | CHECKPOINT |
| `gen7_b8` | 20,736 | 1382.6 (1358.9/1406.2) | 0.0 | 1092.8 | CHECKPOINT |
| `gen7_b9` | 23,328 | 1471.4 (1453.5/1489.3) | 0.0 | 962.4 | NEW_BEST |
| `gen7_b10` | 25,920 | 1394.9 (1347.1/1442.8) | 0.0 | 803.7 | CHECKPOINT |
