# Gen 7 PFSP Self-Play Telemetry - `gen7_b16` (NEW_BEST)

- **Updated:** `2026-12-06 20:40:51 UTC` | **Elapsed:** `0.39h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1463.9 +/- 72.4** | #7/15 | 63-0-97 (39.4%) | 7.9 ms/t | wafflenn:1-19 waffleopt:8-12 waffle:8-12 counter:9-11 |
| `pure_26r_50k` | **1582.7 +/- 72.8** | #6/15 | 79-0-81 (49.4%) | 7.7 ms/t | wafflenn:1-19 waffleopt:7-13 waffle:11-9 counter:11-9 |
| `pure_16r_40k` | **1078.1 +/- 43.3** | #10/27 | 41-2-85 (32.8%) | 6.3 ms/t | wafflenn:0-16 waffleopt:6-10 waffle:7-9 hivemind:3-11 counter:9-7 |
| `search_26r_40k` | **1513.0 +/- 72.6** | #7/15 | 69-0-91 (43.1%) | 28.3 ms/t | wafflenn:1-19 waffleopt:5-15 waffle:6-14 counter:14-6 |
| `search_26r_50k` | **1635.2 +/- 73.2** | #5/15 | 86-0-74 (53.8%) | 28.9 ms/t | wafflenn:0-20 waffleopt:10-10 waffle:13-7 counter:14-6 |

### Wave `gen7_b16` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-130`, `wo t30=-33`), `midgame_passive=False` (`wn mid rdr/t=0.92`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (123t) | 29%/1.15/2.15 (opp 15%/1.07/0.97) | 59%/0.70/0.92 (opp 34%/0.96/0.99) | -1 | -130 (`-0.57`) | -106 |
| `arena:waffleopt` | 6-0-10 (134t) | 29%/1.17/1.78 (opp 7%/1.05/1.79) | 37%/0.61/1.32 (opp 12%/1.22/2.06) | +14 | -41 (`-0.24`) | -214 |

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
| `gen7_b15` | 38,880 | 1422.7 (1424.7/1420.6) | 0.0 | 1069.4 | CHECKPOINT |
| `gen7_b16` | 42,272 | 1523.3 (1463.9/1582.7) | 1574.1 | 1078.1 | NEW_BEST |
