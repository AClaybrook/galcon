# Gen 7 PFSP Self-Play Telemetry - `gen7_b25` (CHECKPOINT)

- **Updated:** `2026-12-07 00:18:53 UTC` | **Elapsed:** `0.44h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1533.2 +/- 72.9** | #7/15 | 53-0-107 (33.1%) | 2.5 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:9-11 waffle:11-9 counter:15-5 |
| `pure_26r_50k` | **1625.9 +/- 73.2** | #5/15 | 66-0-94 (41.2%) | 2.5 ms/t | wafflenn_im5:0-20 wafflenn:3-17 waffleopt:13-7 waffle:13-7 counter:13-7 |
| `pure_16r_40k` | **1168.9 +/- 45.0** | #7/27 | 43-0-85 (33.6%) | 1.9 ms/t | wafflenn_im5:0-16 wafflenn:2-14 waffleopt:11-5 waffle:6-10 hivemind:6-10 |
| `search_26r_40k` | **1530.9 +/- 72.8** | #7/15 | 53-0-107 (33.1%) | 9.3 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:8-12 waffle:10-10 counter:12-8 |
| `search_26r_50k` | **1704.1 +/- 74.1** | #4/15 | 76-0-84 (47.5%) | 9.4 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:16-4 waffle:15-5 counter:15-5 |

### Wave `gen7_b25` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-148`, `wo t30=+52`), `midgame_passive=False` (`wn mid rdr/t=0.65`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (119t) | 9%/1.29/3.66 (opp 19%/1.06/1.13) | 69%/0.52/0.65 (opp 58%/0.53/0.63) | -7 | -148 (`-0.68`) | -261 |
| `arena:waffleopt` | 6-0-10 (129t) | 10%/1.26/3.10 (opp 8%/0.98/1.46) | 32%/0.69/2.41 (opp 14%/1.12/1.54) | +19 | -39 (`-0.16`) | -143 |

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
| `gen7_b25` | 82,656 | 1579.6 (1533.2/1625.9) | 1617.5 | 1168.9 | CHECKPOINT |
