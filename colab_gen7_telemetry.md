# Gen 7 PFSP Self-Play Telemetry - `gen7_b17` (CHECKPOINT)

- **Updated:** `2026-12-06 21:00:33 UTC` | **Elapsed:** `0.72h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1395.3 +/- 73.1** | #8/15 | 53-0-107 (33.1%) | 7.5 ms/t | wafflenn:1-19 waffleopt:3-17 waffle:7-13 counter:8-12 |
| `pure_26r_50k` | **1544.8 +/- 72.5** | #7/15 | 74-0-86 (46.2%) | 7.7 ms/t | wafflenn:0-20 waffleopt:11-9 waffle:8-12 counter:12-8 |
| `pure_16r_40k` | **1062.6 +/- 43.5** | #13/27 | 40-0-88 (31.2%) | 6.3 ms/t | wafflenn:2-14 waffleopt:10-6 waffle:7-9 hivemind:2-14 counter:8-8 |

### Wave `gen7_b17` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-160`, `wo t30=-63`), `midgame_passive=False` (`wn mid rdr/t=1.22`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (113t) | 22%/1.18/1.93 (opp 18%/1.03/0.93) | 61%/0.46/1.22 (opp 50%/0.67/0.56) | +19 | -160 (`-0.61`) | -108 |
| `arena:waffleopt` | 1-0-15 (95t) | 27%/1.18/1.86 (opp 4%/1.11/1.50) | 55%/0.41/0.82 (opp 16%/1.17/0.63) | +22 | -152 (`-0.73`) | -258 |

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
| `gen7_b17` | 45,664 | 1470.0 (1395.3/1544.8) | 0.0 | 1062.6 | CHECKPOINT |
