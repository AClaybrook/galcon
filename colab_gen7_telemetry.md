# Gen 7 PFSP Self-Play Telemetry - `gen7_b47` (PR_OPEN)

- **Updated:** `2026-12-07 07:41:34 UTC` | **Elapsed:** `1.84h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1611.7 +/- 73.1** | #5/15 | 62-4-94 (40.0%) | 2.4 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:7-13 waffle:14-6 counter:12-8 |
| `pure_26r_50k` | **1811.2 +/- 76.1** | #4/15 | 88-0-72 (55.0%) | 2.4 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:15-5 waffle:20-0 counter:18-2 |
| `pure_16r_40k` | **1204.5 +/- 45.0** | #7/27 | 43-8-77 (36.7%) | 1.8 ms/t | wafflenn_im5:0-15 wafflenn:0-16 waffleopt:11-5 waffle:9-7 hivemind:4-10 |
| `search_26r_40k` | **1635.6 +/- 73.4** | #5/15 | 65-4-91 (41.9%) | 8.2 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:9-11 waffle:14-6 counter:15-5 |
| `search_26r_50k` | **1795.4 +/- 75.9** | #4/15 | 86-0-74 (53.8%) | 8.9 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:18-2 waffle:16-4 counter:16-4 |

### Wave `gen7_b47` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-47`, `wo t30=+12`), `midgame_passive=False` (`wn mid rdr/t=0.99`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (175t) | 18%/1.10/3.83 (opp 22%/1.05/1.04) | 63%/0.59/0.99 (opp 47%/0.70/0.64) | -15 | -47 (`-0.34`) | -54 |
| `arena:waffleopt` | 5-0-11 (106t) | 27%/1.06/3.67 (opp 11%/0.85/1.29) | 43%/0.61/2.13 (opp 19%/1.09/1.13) | +7 | -128 (`-0.37`) | -131 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b46` | 257,376 | 1665.1 (1648.9/1681.2) | 1749.8 | 1252.4 | CHECKPOINT |
| `gen7_b47` | 265,696 | 1711.5 (1611.7/1811.2) | 1715.5 | 1204.5 | PR_OPEN |
