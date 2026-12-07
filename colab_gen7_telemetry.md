# Gen 7 PFSP Self-Play Telemetry - `gen7_b24` (CHECKPOINT)

- **Updated:** `2026-12-07 00:06:03 UTC` | **Elapsed:** `0.22h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1480.7 +/- 73.0** | #7/15 | 46-0-114 (28.7%) | 2.5 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:9-11 waffle:7-13 counter:7-13 |
| `pure_26r_50k` | **1649.4 +/- 73.4** | #5/15 | 69-0-91 (43.1%) | 2.5 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:14-6 waffle:12-8 counter:12-8 |
| `pure_16r_40k` | **1092.1 +/- 46.0** | #9/27 | 34-0-94 (26.6%) | 1.9 ms/t | wafflenn_im5:0-16 wafflenn:0-16 waffleopt:8-8 waffle:5-11 hivemind:3-13 |
| `search_26r_40k` | **1532.3 +/- 72.8** | #7/15 | 53-0-107 (33.1%) | 9.1 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:5-15 waffle:7-13 counter:10-10 |
| `search_26r_50k` | **1698.5 +/- 74.0** | #4/15 | 75-0-85 (46.9%) | 9.7 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:10-10 waffle:13-7 counter:16-4 |

### Wave `gen7_b24` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-112`, `wo t30=+10`), `midgame_passive=False` (`wn mid rdr/t=0.55`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (116t) | 18%/1.32/2.07 (opp 14%/1.15/1.51) | 65%/0.68/0.55 (opp 40%/0.90/1.03) | +7 | -112 (`-0.77`) | -201 |
| `arena:waffleopt` | 7-0-9 (138t) | 13%/1.46/2.39 (opp 5%/0.98/1.54) | 32%/0.81/1.78 (opp 20%/1.01/1.32) | +40 | -17 (`-0.26`) | -49 |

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
| `gen7_b24` | 74,336 | 1565.1 (1480.7/1649.4) | 1615.4 | 1092.1 | CHECKPOINT |
