# Gen 7 PFSP Self-Play Telemetry - `gen7_b13` (CHECKPOINT)

- **Updated:** `2026-12-06 15:26:34 UTC` | **Elapsed:** `2.63h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1438.7 +/- 72.7** | #7/15 | 59-0-101 (36.9%) | 8.3 ms/t | wafflenn:0-20 waffleopt:5-15 waffle:7-13 counter:11-9 |
| `pure_26r_50k` | **1539.8 +/- 72.6** | #7/15 | 73-0-87 (45.6%) | 8.2 ms/t | wafflenn:0-20 waffleopt:7-13 waffle:9-11 counter:13-7 |
| `pure_16r_40k` | **1084.2 +/- 43.1** | #9/27 | 43-0-85 (33.6%) | 6.6 ms/t | wafflenn:0-16 waffleopt:6-10 waffle:5-11 hivemind:7-9 counter:7-9 |

### Wave `gen7_b13` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-66`, `wo t30=-29`), `midgame_passive=True` (`wn mid rdr/t=0.10`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** healthy progression — keeping remote base dials unchanged

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (149t) | 25%/1.03/2.22 (opp 16%/1.05/1.14) | 83%/0.25/0.10 (opp 40%/1.02/0.40) | -25 | -66 (`-0.42`) | -164 |
| `arena:waffleopt` | 3-0-13 (140t) | 22%/1.05/2.88 (opp 8%/0.85/1.19) | 54%/0.58/1.47 (opp 8%/1.17/1.41) | -12 | -58 (`-0.17`) | -80 |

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
