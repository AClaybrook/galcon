# Gen 7 PFSP Self-Play Telemetry - `gen7_b26` (PR_OPEN)

- **Updated:** `2026-12-07 00:31:31 UTC` | **Elapsed:** `0.65h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1606.3 +/- 73.1** | #5/15 | 63-0-97 (39.4%) | 2.4 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:9-11 waffle:12-8 counter:17-3 |
| `pure_26r_50k` | **1611.7 +/- 73.1** | #5/15 | 64-0-96 (40.0%) | 2.4 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:10-10 waffle:14-6 counter:17-3 |
| `pure_16r_40k` | **1025.2 +/- 47.7** | #16/27 | 27-0-101 (21.1%) | 1.9 ms/t | wafflenn_im5:0-16 wafflenn:1-15 waffleopt:11-5 waffle:5-11 hivemind:2-14 |
| `search_26r_40k` | **1611.4 +/- 73.1** | #5/15 | 64-0-96 (40.0%) | 8.6 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:12-8 waffle:10-10 counter:13-7 |
| `search_26r_50k` | **1655.9 +/- 73.4** | #5/15 | 70-0-90 (43.8%) | 9.1 ms/t | wafflenn_im5:3-17 wafflenn:0-20 waffleopt:13-7 waffle:11-9 counter:12-8 |

### Wave `gen7_b26` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-121`, `wo t30=+12`), `midgame_passive=False` (`wn mid rdr/t=2.19`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (126t) | 17%/1.21/3.35 (opp 15%/1.00/1.29) | 58%/0.64/2.19 (opp 42%/0.91/1.03) | -13 | -121 (`-0.72`) | -167 |
| `arena:waffleopt` | 7-0-9 (151t) | 11%/1.31/3.14 (opp 10%/0.86/1.38) | 27%/0.64/1.58 (opp 16%/1.08/1.17) | +16 | -37 (`-0.30`) | -105 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b26` | 90,976 | 1609.0 (1606.3/1611.7) | 1633.7 | 1025.2 | PR_OPEN |
