# Gen 7 PFSP Self-Play Telemetry - `gen7_b57` (CHECKPOINT)

- **Updated:** `2026-12-07 11:48:18 UTC` | **Elapsed:** `1.92h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1575.4 +/- 72.9** | #6/15 | 57-4-99 (36.9%) | 8.0 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:8-12 waffle:11-9 counter:13-7 |
| `pure_26r_50k` | **1655.5 +/- 73.5** | #5/15 | 70-0-90 (43.8%) | 8.1 ms/t | wafflenn_im5:0-20 wafflenn:3-17 waffleopt:12-8 waffle:16-4 counter:14-6 |
| `pure_16r_40k` | **1160.0 +/- 45.0** | #8/27 | 36-12-80 (32.8%) | 6.5 ms/t | wafflenn_im5:0-15 wafflenn:0-16 waffleopt:7-9 waffle:6-10 hivemind:5-8 |
| `search_26r_40k` | **1611.8 +/- 73.1** | #5/15 | 62-4-94 (40.0%) | 26.2 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:9-11 waffle:11-9 counter:13-7 |
| `search_26r_50k` | **1873.9 +/- 77.5** | #4/15 | 94-0-66 (58.8%) | 30.0 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:17-3 waffle:19-1 counter:17-3 |

### Wave `gen7_b57` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-141`, `wo t30=-34`), `midgame_passive=False` (`wn mid rdr/t=0.74`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (125t) | 31%/0.82/1.89 (opp 21%/1.00/0.84) | 69%/0.38/0.74 (opp 37%/0.89/0.96) | -62 | -141 (`-0.61`) | -164 |
| `arena:waffleopt` | 5-0-11 (136t) | 27%/0.95/3.15 (opp 11%/0.88/1.15) | 44%/0.65/1.25 (opp 13%/1.03/1.06) | -13 | -48 (`-0.30`) | -121 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b55` | 325,120 | 1709.8 (1680.3/1739.3) | 1732.8 | 1271.8 | CHECKPOINT |
| `gen7_b56` | 329,872 | 1698.2 (1642.3/1754.1) | 1716.1 | 1192.1 | CHECKPOINT |
| `gen7_b57` | 334,624 | 1615.5 (1575.4/1655.5) | 1742.8 | 1160.0 | CHECKPOINT |
