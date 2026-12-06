# Gen 7 PFSP Self-Play Telemetry - `gen7_b21` (CHECKPOINT)

- **Updated:** `2026-12-06 22:32:33 UTC` | **Elapsed:** `2.26h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1496.3 +/- 72.5** | #7/15 | 67-0-93 (41.9%) | 7.8 ms/t | wafflenn:0-20 waffleopt:9-11 waffle:11-9 counter:13-7 |
| `pure_26r_50k` | **1546.9 +/- 72.6** | #7/15 | 74-0-86 (46.2%) | 7.6 ms/t | wafflenn:0-20 waffleopt:7-13 waffle:10-10 counter:11-9 |
| `pure_16r_40k` | **1138.3 +/- 42.8** | #8/27 | 50-0-78 (39.1%) | 6.5 ms/t | wafflenn:0-16 waffleopt:9-7 waffle:8-8 hivemind:5-11 counter:7-9 |
| `search_26r_40k` | **1525.2 +/- 72.5** | #7/15 | 71-0-89 (44.4%) | 27.8 ms/t | wafflenn:0-20 waffleopt:8-12 waffle:11-9 counter:9-11 |
| `search_26r_50k` | **1680.5 +/- 73.8** | #4/15 | 92-0-68 (57.5%) | 30.3 ms/t | wafflenn:1-19 waffleopt:11-9 waffle:13-7 counter:14-6 |

### Wave `gen7_b21` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-97`, `wo t30=+13`), `midgame_passive=False` (`wn mid rdr/t=0.40`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (106t) | 12%/1.36/2.02 (opp 11%/1.15/1.07) | 68%/0.48/0.40 (opp 56%/0.62/0.58) | +46 | -97 (`-0.51`) | -191 |
| `arena:waffleopt` | 5-0-11 (122t) | 18%/1.35/2.57 (opp 6%/0.95/1.65) | 31%/0.56/1.10 (opp 29%/0.96/0.57) | +36 | -23 (`-0.21`) | -121 |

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
| `gen7_b18` | 49,056 | 1544.4 (1486.1/1602.7) | 1573.8 | 1085.3 | PR_OPEN |
| `gen7_b19` | 52,448 | 1539.5 (1438.2/1640.8) | 1555.2 | 1055.0 | CHECKPOINT |
| `gen7_b20` | 55,840 | 1507.1 (1401.6/1612.6) | 1527.5 | 1137.1 | CHECKPOINT |
| `gen7_b21` | 59,232 | 1521.6 (1496.3/1546.9) | 1602.8 | 1138.3 | CHECKPOINT |
