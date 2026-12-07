# Gen 7 PFSP Self-Play Telemetry - `gen7_b40` (CHECKPOINT)

- **Updated:** `2026-12-07 06:15:28 UTC` | **Elapsed:** `0.40h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1467.8 +/- 73.1** | #7/15 | 42-4-114 (27.5%) | 2.3 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:6-14 waffle:8-12 counter:9-11 |
| `pure_26r_50k` | **1635.9 +/- 73.3** | #5/15 | 67-0-93 (41.9%) | 2.4 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:8-12 waffle:14-6 counter:15-5 |
| `pure_16r_40k` | **1202.6 +/- 44.9** | #7/27 | 43-8-77 (36.7%) | 1.8 ms/t | wafflenn_im5:0-16 wafflenn:1-15 waffleopt:13-3 waffle:7-7 hivemind:6-8 |
| `search_26r_40k` | **1581.8 +/- 72.9** | #6/15 | 58-4-98 (37.5%) | 8.1 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:9-11 waffle:9-11 counter:10-10 |
| `search_26r_50k` | **1674.6 +/- 73.8** | #4/15 | 72-0-88 (45.0%) | 8.7 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:11-9 waffle:14-6 counter:15-5 |

### Wave `gen7_b40` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-151`, `wo t30=-39`), `midgame_passive=False` (`wn mid rdr/t=0.73`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (155t) | 24%/0.99/3.08 (opp 26%/0.88/0.99) | 63%/0.62/0.73 (opp 42%/0.81/0.98) | -36 | -151 (`-0.59`) | -138 |
| `arena:waffleopt` | 5-0-11 (138t) | 32%/0.94/3.09 (opp 14%/0.85/1.02) | 53%/0.48/0.90 (opp 8%/1.07/1.13) | -29 | -59 (`-0.28`) | -138 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b35` | 165,856 | 1600.5 (1568.3/1632.7) | 1647.2 | 1201.2 | CHECKPOINT |
| `gen7_b36` | 174,176 | 1614.7 (1595.8/1633.6) | 1665.8 | 1243.4 | CHECKPOINT |
| `gen7_b37` | 182,496 | 1616.7 (1590.6/1642.8) | 1641.3 | 1218.0 | CHECKPOINT |
| `gen7_b38` | 190,816 | 1587.2 (1503.2/1671.2) | 1629.9 | 1102.6 | CHECKPOINT |
| `gen7_b39` | 199,136 | 1641.1 (1577.5/1704.7) | 1680.1 | 1272.5 | CHECKPOINT |
| `gen7_b40` | 207,456 | 1551.8 (1467.8/1635.9) | 1628.2 | 1202.6 | CHECKPOINT |
