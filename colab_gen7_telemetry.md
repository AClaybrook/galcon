# Gen 7 PFSP Self-Play Telemetry - `gen7_b34` (PR_OPEN)

- **Updated:** `2026-12-07 02:10:58 UTC` | **Elapsed:** `2.30h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1634.9 +/- 73.3** | #5/15 | 65-4-91 (41.9%) | 2.3 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:10-10 waffle:11-9 counter:16-4 |
| `pure_26r_50k` | **1749.9 +/- 75.0** | #4/15 | 81-0-79 (50.6%) | 2.4 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:16-4 waffle:17-3 counter:17-3 |
| `pure_16r_40k` | **1239.8 +/- 44.9** | #6/27 | 50-3-75 (40.2%) | 1.9 ms/t | wafflenn_im5:0-14 wafflenn:1-15 waffleopt:12-4 waffle:6-10 hivemind:8-8 |
| `search_26r_40k` | **1554.2 +/- 72.9** | #6/15 | 54-4-102 (35.0%) | 7.9 ms/t | wafflenn_im5:2-18 wafflenn:0-20 waffleopt:8-12 waffle:9-11 counter:9-11 |
| `search_26r_50k` | **1757.2 +/- 75.0** | #4/15 | 82-0-78 (51.2%) | 8.8 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:15-5 waffle:15-5 counter:15-5 |

### Wave `gen7_b34` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-111`, `wo t30=-13`), `midgame_passive=False` (`wn mid rdr/t=1.06`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (136t) | 17%/1.15/4.13 (opp 22%/1.02/1.06) | 65%/0.53/1.06 (opp 54%/0.63/0.61) | -43 | -111 (`-0.51`) | -142 |
| `arena:waffleopt` | 8-0-8 (145t) | 20%/1.21/3.36 (opp 12%/0.83/1.29) | 34%/0.58/2.88 (opp 19%/0.90/1.30) | +8 | -50 (`-0.04`) | -51 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b34` | 157,536 | 1692.4 (1634.9/1749.9) | 1655.7 | 1239.8 | PR_OPEN |
