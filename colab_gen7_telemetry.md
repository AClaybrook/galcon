# Gen 7 PFSP Self-Play Telemetry - `gen7_b45` (NEW_BEST)

- **Updated:** `2026-12-07 07:16:46 UTC` | **Elapsed:** `1.43h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1639.4 +/- 73.3** | #5/15 | 66-4-90 (42.5%) | 2.3 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:15-5 waffle:10-10 counter:13-7 |
| `pure_26r_50k` | **1751.9 +/- 74.8** | #4/15 | 82-0-78 (51.2%) | 2.3 ms/t | wafflenn_im5:3-17 wafflenn:1-19 waffleopt:16-4 waffle:15-5 counter:17-3 |
| `pure_16r_40k` | **1302.5 +/- 45.4** | #5/27 | 58-2-68 (46.1%) | 1.8 ms/t | wafflenn_im5:1-13 wafflenn:2-14 waffleopt:10-6 waffle:13-3 hivemind:11-5 |
| `search_26r_40k` | **1664.5 +/- 73.6** | #5/15 | 69-4-87 (44.4%) | 8.2 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:13-7 waffle:11-9 counter:14-6 |
| `search_26r_50k` | **1865.3 +/- 77.0** | #4/15 | 94-0-66 (58.8%) | 8.9 ms/t | wafflenn_im5:3-17 wafflenn:2-18 waffleopt:19-1 waffle:17-3 counter:16-4 |

### Wave `gen7_b45` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-113`, `wo t30=-8`), `midgame_passive=False` (`wn mid rdr/t=0.79`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (161t) | 14%/1.14/4.01 (opp 19%/1.17/0.85) | 63%/0.55/0.79 (opp 45%/0.75/0.67) | -40 | -113 (`-0.50`) | -119 |
| `arena:waffleopt` | 12-0-4 (166t) | 23%/1.06/3.70 (opp 11%/0.84/1.33) | 36%/0.54/1.91 (opp 22%/0.86/0.93) | +1 | +71 (`+0.06`) | -9 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b44` | 240,736 | 1678.3 (1677.2/1679.4) | 1756.4 | 1350.0 | CHECKPOINT |
| `gen7_b45` | 249,056 | 1695.7 (1639.4/1751.9) | 1764.9 | 1302.5 | NEW_BEST |
