# Gen 7 PFSP Self-Play Telemetry - `gen7_b43` (CHECKPOINT)

- **Updated:** `2026-12-07 06:52:28 UTC` | **Elapsed:** `1.02h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1490.2 +/- 73.0** | #7/15 | 45-4-111 (29.4%) | 2.4 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:7-13 waffle:8-12 counter:10-10 |
| `pure_26r_50k` | **1747.1 +/- 74.8** | #4/15 | 81-0-79 (50.6%) | 2.4 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:16-4 waffle:16-4 counter:18-2 |
| `pure_16r_40k` | **1239.5 +/- 44.9** | #6/27 | 42-19-67 (40.2%) | 1.8 ms/t | wafflenn_im5:1-13 wafflenn:1-15 waffleopt:8-6 waffle:11-3 hivemind:7-6 |
| `search_26r_40k` | **1555.3 +/- 72.9** | #6/15 | 54-4-102 (35.0%) | 7.8 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:10-10 waffle:10-10 counter:12-8 |
| `search_26r_50k` | **1806.8 +/- 76.2** | #4/15 | 87-0-73 (54.4%) | 9.3 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:16-4 waffle:17-3 counter:17-3 |

### Wave `gen7_b43` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-145`, `wo t30=-23`), `midgame_passive=False` (`wn mid rdr/t=0.80`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (153t) | 28%/0.93/3.40 (opp 25%/0.98/0.81) | 67%/0.50/0.80 (opp 45%/0.70/0.87) | -53 | -145 (`-0.59`) | -97 |
| `arena:waffleopt` | 6-0-10 (144t) | 27%/1.05/3.29 (opp 15%/0.86/1.26) | 36%/0.70/3.86 (opp 11%/0.95/1.51) | -12 | -55 (`-0.35`) | -146 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b41` | 215,776 | 1617.0 (1542.4/1691.5) | 1631.8 | 1209.2 | CHECKPOINT |
| `gen7_b42` | 224,096 | 1642.9 (1606.1/1679.7) | 1674.8 | 1209.8 | CHECKPOINT |
| `gen7_b43` | 232,416 | 1618.7 (1490.2/1747.1) | 1681.0 | 1239.5 | CHECKPOINT |
