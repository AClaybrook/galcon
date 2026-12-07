# Gen 7 PFSP Self-Play Telemetry - `gen7_b54` (CHECKPOINT)

- **Updated:** `2026-12-07 10:22:06 UTC` | **Elapsed:** `0.49h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1611.1 +/- 73.1** | #5/15 | 62-4-94 (40.0%) | 7.8 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:11-9 waffle:11-9 counter:12-8 |
| `pure_26r_50k` | **1777.5 +/- 75.3** | #4/15 | 85-0-75 (53.1%) | 7.8 ms/t | wafflenn_im5:2-18 wafflenn:1-19 waffleopt:18-2 waffle:19-1 counter:16-4 |
| `pure_16r_40k` | **1220.3 +/- 44.9** | #7/27 | 48-2-78 (38.3%) | 6.6 ms/t | wafflenn_im5:0-16 wafflenn:0-16 waffleopt:15-1 waffle:7-9 hivemind:6-10 |
| `search_26r_40k` | **1649.0 +/- 73.4** | #5/15 | 67-4-89 (43.1%) | 25.9 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:12-8 waffle:12-8 counter:13-7 |
| `search_26r_50k` | **1807.4 +/- 75.8** | #4/15 | 88-0-72 (55.0%) | 28.5 ms/t | wafflenn_im5:3-17 wafflenn:1-19 waffleopt:16-4 waffle:17-3 counter:19-1 |

### Wave `gen7_b54` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-143`, `wo t30=-63`), `midgame_passive=False` (`wn mid rdr/t=0.81`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (144t) | 25%/0.97/2.91 (opp 19%/1.00/1.33) | 56%/0.53/0.81 (opp 38%/0.67/1.23) | -2 | -143 (`-0.56`) | -156 |
| `arena:waffleopt` | 7-0-9 (162t) | 33%/0.91/3.11 (opp 7%/0.95/1.25) | 43%/0.53/1.44 (opp 15%/0.93/1.28) | -2 | -111 (`-0.27`) | -82 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b46` | 257,376 | 1665.1 (1648.9/1681.2) | 1749.8 | 1252.4 | CHECKPOINT |
| `gen7_b47` | 265,696 | 1711.5 (1611.7/1811.2) | 1715.5 | 1204.5 | PR_OPEN |
| `gen7_b48` | 274,016 | 1703.1 (1633.9/1772.3) | 1724.8 | 1259.2 | CHECKPOINT |
| `gen7_b49` | 282,336 | 1691.4 (1611.2/1771.6) | 1750.1 | 1283.1 | CHECKPOINT |
| `gen7_b50` | 290,656 | 1684.4 (1589.6/1779.3) | 1732.9 | 1303.8 | CHECKPOINT |
| `gen7_b51` | 298,976 | 1619.0 (1546.8/1691.2) | 1678.7 | 1227.0 | CHECKPOINT |
| `gen7_b52` | 307,296 | 1676.1 (1581.5/1770.7) | 1710.5 | 1167.3 | CHECKPOINT |
| `gen7_b53` | 315,616 | 1720.1 (1679.2/1761.0) | 1741.1 | 1239.8 | NEW_BEST |
| `gen7_b54` | 320,368 | 1694.3 (1611.1/1777.5) | 1728.2 | 1220.3 | CHECKPOINT |
