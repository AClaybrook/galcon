# Gen 7 PFSP Self-Play Telemetry - `gen7_b14` (CHECKPOINT)

- **Updated:** `2026-12-06 15:40:59 UTC` | **Elapsed:** `2.87h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1431.7 +/- 72.7** | #7/15 | 58-0-102 (36.2%) | 8.0 ms/t | wafflenn:1-19 waffleopt:7-13 waffle:5-15 counter:9-11 |
| `pure_26r_50k` | **1552.2 +/- 72.6** | #6/15 | 75-0-85 (46.9%) | 7.8 ms/t | wafflenn:0-20 waffleopt:11-9 waffle:9-11 counter:11-9 |
| `pure_16r_40k` | **1088.8 +/- 43.1** | #9/27 | 40-7-81 (34.0%) | 6.6 ms/t | wafflenn:1-15 waffleopt:12-4 waffle:5-9 hivemind:4-10 counter:6-8 |

### Wave `gen7_b14` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-38`, `wo t30=-48`), `midgame_passive=True` (`wn mid rdr/t=0.29`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-38, wo t30=-48): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (140t) | 30%/0.97/1.38 (opp 17%/1.03/1.12) | 70%/0.43/0.29 (opp 52%/0.74/0.54) | -26 | -38 (`-0.51`) | -142 |
| `arena:waffleopt` | 4-0-12 (142t) | 37%/0.83/1.44 (opp 14%/0.88/1.38) | 52%/0.54/0.53 (opp 12%/1.18/1.50) | -2 | -101 (`-0.45`) | -78 |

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
| `gen7_b11` | 28,512 | 1411.1 (1375.7/1446.5) | 0.0 | 869.6 | CHECKPOINT |
| `gen7_b12` | 31,104 | 1500.4 (1461.1/1539.8) | 1481.0 | 1029.5 | NEW_BEST |
| `gen7_b13` | 33,696 | 1489.2 (1438.7/1539.8) | 0.0 | 1084.2 | CHECKPOINT |
| `gen7_b14` | 36,288 | 1492.0 (1431.7/1552.2) | 0.0 | 1088.8 | CHECKPOINT |
