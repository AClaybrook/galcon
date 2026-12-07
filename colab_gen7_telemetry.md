# Gen 7 PFSP Self-Play Telemetry - `gen7_b58` (CHECKPOINT)

- **Updated:** `2026-12-07 12:17:53 UTC` | **Elapsed:** `2.42h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1626.2 +/- 73.2** | #5/15 | 64-4-92 (41.2%) | 8.1 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:13-7 waffle:11-9 counter:14-6 |
| `pure_26r_50k` | **1619.4 +/- 73.2** | #5/15 | 65-0-95 (40.6%) | 8.0 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:13-7 waffle:14-6 counter:15-5 |
| `pure_16r_40k` | **1168.6 +/- 45.0** | #7/27 | 41-4-83 (33.6%) | 6.5 ms/t | wafflenn_im5:1-15 wafflenn:0-16 waffleopt:8-8 waffle:9-7 hivemind:7-9 |
| `search_26r_40k` | **1596.7 +/- 73.0** | #6/15 | 60-4-96 (38.8%) | 26.7 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:11-9 waffle:9-11 counter:11-9 |
| `search_26r_50k` | **1739.0 +/- 74.7** | #4/15 | 80-0-80 (50.0%) | 30.7 ms/t | wafflenn_im5:2-18 wafflenn:1-19 waffleopt:15-5 waffle:17-3 counter:16-4 |

### Wave `gen7_b58` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-104`, `wo t30=-3`), `midgame_passive=False` (`wn mid rdr/t=0.39`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (148t) | 25%/0.93/2.71 (opp 24%/0.98/0.97) | 69%/0.47/0.39 (opp 45%/0.82/0.50) | -62 | -104 (`-0.58`) | -127 |
| `arena:waffleopt` | 9-0-7 (170t) | 22%/0.92/2.86 (opp 14%/0.81/1.01) | 28%/0.92/2.97 (opp 26%/0.74/0.89) | +8 | -38 (`-0.24`) | -43 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b55` | 325,120 | 1709.8 (1680.3/1739.3) | 1732.8 | 1271.8 | CHECKPOINT |
| `gen7_b56` | 329,872 | 1698.2 (1642.3/1754.1) | 1716.1 | 1192.1 | CHECKPOINT |
| `gen7_b57` | 334,624 | 1615.5 (1575.4/1655.5) | 1742.8 | 1160.0 | CHECKPOINT |
| `gen7_b58` | 339,376 | 1622.8 (1626.2/1619.4) | 1667.8 | 1168.6 | CHECKPOINT |
