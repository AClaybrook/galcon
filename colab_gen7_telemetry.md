# Gen 7 PFSP Self-Play Telemetry - `gen7_b23` (CHECKPOINT)

- **Updated:** `2026-12-06 23:22:33 UTC` | **Elapsed:** `3.09h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1411.7 +/- 73.0** | #8/15 | 55-0-105 (34.4%) | 7.7 ms/t | wafflenn:1-19 waffleopt:6-14 waffle:3-17 counter:8-12 |
| `pure_26r_50k` | **1627.3 +/- 73.2** | #5/15 | 85-0-75 (53.1%) | 7.7 ms/t | wafflenn:0-20 waffleopt:10-10 waffle:12-8 counter:13-7 |
| `pure_16r_40k` | **1107.1 +/- 42.9** | #8/27 | 46-0-82 (35.9%) | 6.7 ms/t | wafflenn:0-16 waffleopt:10-6 waffle:5-11 hivemind:7-9 counter:7-9 |
| `search_26r_40k` | **1475.1 +/- 72.5** | #7/15 | 64-0-96 (40.0%) | 28.8 ms/t | wafflenn:0-20 waffleopt:10-10 waffle:6-14 counter:7-13 |
| `search_26r_50k` | **1697.6 +/- 74.1** | #4/15 | 94-0-66 (58.8%) | 29.7 ms/t | wafflenn:0-20 waffleopt:11-9 waffle:14-6 counter:14-6 |

### Wave `gen7_b23` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-62`, `wo t30=-38`), `midgame_passive=False` (`wn mid rdr/t=1.16`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (128t) | 11%/1.40/2.89 (opp 13%/1.06/1.37) | 49%/0.95/1.16 (opp 41%/0.82/1.32) | -19 | -62 (`-0.40`) | -134 |
| `arena:waffleopt` | 4-0-12 (137t) | 12%/1.30/2.07 (opp 6%/0.96/1.62) | 42%/0.60/1.19 (opp 21%/1.01/1.40) | +3 | -14 (`-0.23`) | -248 |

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
| `gen7_b22` | 63,984 | 1597.3 (1524.4/1670.3) | 1601.9 | 1147.1 | PR_OPEN |
| `gen7_b23` | 66,016 | 1519.5 (1411.7/1627.3) | 1586.3 | 1107.1 | CHECKPOINT |
