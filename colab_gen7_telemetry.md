# Gen 7 PFSP Self-Play Telemetry - `gen7_b33` (PR_OPEN)

- **Updated:** `2026-12-07 01:58:28 UTC` | **Elapsed:** `2.10h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1552.7 +/- 72.8** | #6/15 | 56-0-104 (35.0%) | 2.4 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:11-9 waffle:5-15 counter:10-10 |
| `pure_26r_50k` | **1781.6 +/- 75.4** | #4/15 | 85-0-75 (53.1%) | 2.4 ms/t | wafflenn_im5:1-19 wafflenn:2-18 waffleopt:18-2 waffle:17-3 counter:19-1 |
| `pure_16r_40k` | **1289.5 +/- 45.3** | #5/27 | 56-2-70 (44.5%) | 1.8 ms/t | wafflenn_im5:0-15 wafflenn:0-16 waffleopt:15-1 waffle:10-6 hivemind:6-10 |
| `search_26r_40k` | **1590.5 +/- 73.0** | #6/15 | 59-4-97 (38.1%) | 8.4 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:10-10 waffle:11-9 counter:15-5 |
| `search_26r_50k` | **1849.0 +/- 76.4** | #4/15 | 93-0-67 (58.1%) | 9.7 ms/t | wafflenn_im5:3-17 wafflenn:2-18 waffleopt:18-2 waffle:18-2 counter:17-3 |

### Wave `gen7_b33` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-124`, `wo t30=+25`), `midgame_passive=False` (`wn mid rdr/t=3.30`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (154t) | 13%/1.10/4.53 (opp 20%/1.00/1.08) | 68%/0.57/3.30 (opp 38%/0.91/0.60) | -18 | -124 (`-0.42`) | -91 |
| `arena:waffleopt` | 9-0-7 (138t) | 16%/1.18/3.16 (opp 10%/0.84/1.45) | 30%/0.62/3.04 (opp 18%/0.94/1.10) | +8 | -45 (`-0.14`) | -81 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b27` | 99,296 | 1583.2 (1533.2/1633.1) | 1649.7 | 1148.8 | CHECKPOINT |
| `gen7_b28` | 107,616 | 1583.8 (1533.3/1634.2) | 1619.8 | 1223.8 | CHECKPOINT |
| `gen7_b29` | 115,936 | 1611.2 (1532.2/1690.3) | 1680.2 | 1214.2 | NEW_BEST |
| `gen7_b30` | 124,256 | 1634.0 (1588.9/1679.1) | 1642.8 | 1210.1 | PR_OPEN |
| `gen7_b31` | 132,576 | 1596.2 (1596.7/1595.8) | 1657.4 | 1215.0 | CHECKPOINT |
| `gen7_b32` | 140,896 | 1649.2 (1574.1/1724.4) | 1685.7 | 1181.3 | PR_OPEN |
| `gen7_b33` | 149,216 | 1667.2 (1552.7/1781.6) | 1719.8 | 1289.5 | PR_OPEN |
