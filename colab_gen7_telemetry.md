# Gen 7 PFSP Self-Play Telemetry - `gen7_b67` (CHECKPOINT)

- **Updated:** `2026-12-07 23:29:51 UTC` | **Elapsed:** `0.43h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1672.0 +/- 73.7** | #4/15 | 72-0-88 (45.0%) | 8.0 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:12-8 waffle:10-10 counter:16-4 |
| `pure_26r_50k` | **1778.0 +/- 75.3** | #4/15 | 85-0-75 (53.1%) | 8.1 ms/t | wafflenn_im5:2-18 wafflenn:2-18 waffleopt:18-2 waffle:18-2 counter:17-3 |
| `pure_16r_40k` | **1251.1 +/- 45.0** | #5/27 | 53-0-75 (41.4%) | 6.7 ms/t | wafflenn_im5:0-16 wafflenn:1-15 waffleopt:11-5 waffle:13-3 hivemind:11-5 |
| `search_26r_40k` | **1697.1 +/- 74.0** | #4/15 | 75-0-85 (46.9%) | 31.3 ms/t | wafflenn_im5:2-18 wafflenn:0-20 waffleopt:9-11 waffle:15-5 counter:16-4 |
| `search_26r_50k` | **1810.6 +/- 76.0** | #4/15 | 88-0-72 (55.0%) | 32.1 ms/t | wafflenn_im5:2-18 wafflenn:1-19 waffleopt:16-4 waffle:19-1 counter:18-2 |

### Wave `gen7_b67` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-162`, `wo t30=+3`), `midgame_passive=False` (`wn mid rdr/t=1.32`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (184t) | 9%/1.14/3.40 (opp 28%/0.83/0.97) | 6%/0.50/1.32 (opp 50%/0.60/0.78) | -24 | -162 (`-0.56`) | -200 |
| `arena:waffleopt` | 8-0-8 (172t) | 6%/1.09/3.83 (opp 12%/0.82/1.34) | 17%/0.76/3.34 (opp 34%/0.76/0.95) | -2 | +33 (`+0.13`) | -51 |

### Gen 7.5 Live Flight Recorder (`OK` | bottleneck=`opening_limited`)
- **Freeze Scan (`20` eval seeds):** `0` deadlocks | tick-0 send=`100%` | first move mean/max=`0.0/0t`
- **Held-Out Value & Action Health (`67` probe states):** `val_mse=0.296` | `sign_acc=83.6%` | `P(HOLD) open/mid=1.7%/8.6%` | `MarginTarget=1.5%` | `hold_lp_mid=-3.15 med (p10 -42.26, mean -11.34)` | `ent_act open/mid=1.52/1.59`
- **PFSP League Health:** `pool=5` | `game_span=153,712g` | `wr_ema=[45%..74%]` | `obsolete_pinned=0`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b59` | 343,456 | 1649.1 (1583.2/1714.9) | 1695.2 | 1210.6 | CHECKPOINT |
| `gen7_b60` | 345,488 | 1641.6 (1617.6/1665.6) | 1675.7 | 1198.2 | CHECKPOINT |
| `gen7_b61` | 274,576 | 1750.6 (1703.7/1797.4) | 1849.0 | 1181.3 | PR_OPEN |
| `gen7_b62` | 283,456 | 1722.8 (1750.1/1695.6) | 1784.9 | 1347.0 | CHECKPOINT |
| `gen7_b63` | 292,336 | 1707.0 (1634.2/1779.8) | 0.0 | 1163.0 | CHECKPOINT |
| `gen7_b64` | 301,216 | 1673.2 (1583.2/1763.2) | 1720.9 | 1259.0 | CHECKPOINT |
| `gen7_b65` | 310,096 | 1645.8 (1582.4/1709.3) | 0.0 | 1255.8 | CHECKPOINT |
| `gen7_b66` | 318,976 | 1659.0 (1597.9/1720.0) | 1695.4 | 1271.6 | CHECKPOINT |
| `gen7_b67` | 279,328 | 1725.0 (1672.0/1778.0) | 1753.8 | 1251.1 | CHECKPOINT |
