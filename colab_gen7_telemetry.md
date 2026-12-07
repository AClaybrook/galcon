# Gen 7 PFSP Self-Play Telemetry - `gen7_b61` (PR_OPEN)

- **Updated:** `2026-12-07 19:21:26 UTC` | **Elapsed:** `0.46h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1703.7 +/- 74.1** | #4/15 | 76-0-84 (47.5%) | 8.4 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:15-5 waffle:15-5 counter:12-8 |
| `pure_26r_50k` | **1797.4 +/- 75.6** | #4/15 | 87-0-73 (54.4%) | 8.2 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:14-6 waffle:17-3 counter:20-0 |
| `pure_16r_40k` | **1181.3 +/- 44.9** | #7/27 | 44-1-83 (34.8%) | 6.7 ms/t | wafflenn_im5:1-14 wafflenn:2-14 waffleopt:10-6 waffle:11-5 hivemind:6-10 |
| `search_26r_40k` | **1783.3 +/- 75.4** | #4/15 | 85-0-75 (53.1%) | 29.4 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:12-8 waffle:16-4 counter:18-2 |
| `search_26r_50k` | **1914.7 +/- 78.3** | #4/15 | 98-0-62 (61.3%) | 30.9 ms/t | wafflenn_im5:2-18 wafflenn:1-19 waffleopt:19-1 waffle:19-1 counter:20-0 |

### Wave `gen7_b61` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-104`, `wo t30=+9`), `midgame_passive=False` (`wn mid rdr/t=1.08`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (184t) | 6%/1.08/4.32 (opp 24%/0.95/1.21) | 6%/0.58/1.08 (opp 57%/0.60/0.50) | -57 | -104 (`-0.71`) | -184 |
| `arena:waffleopt` | 11-0-5 (162t) | 6%/1.14/4.18 (opp 10%/0.73/1.44) | 17%/0.82/5.56 (opp 27%/0.78/1.54) | +12 | +11 (`+0.30`) | +16 |

### Gen 7.5 Live Flight Recorder (`ALERT` | bottleneck=`red_flag_bug`)
- **Freeze Scan (`20` eval seeds):** `0` deadlocks | tick-0 send=`100%` | first move mean/max=`0.0/0t`
- **Held-Out Value & Action Health (`86` probe states):** `val_mse=0.258` | `sign_acc=90.7%` | `P(HOLD) open/mid=2.5%/14.5%` | `MarginTarget=4.7%` | `hold_lp=-24.64 (min -136.99)` | `ent_act open/mid=1.37/1.48`
- **PFSP League Health:** `pool=7` | `game_span=149,328g` | `wr_ema=[41%..72%]` | `obsolete_pinned=0`
- **RED FLAGS:** `hold_head_collapsed (p_hold_mid=0.145, hold_lp_min=-136.99)`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b59` | 343,456 | 1649.1 (1583.2/1714.9) | 1695.2 | 1210.6 | CHECKPOINT |
| `gen7_b60` | 345,488 | 1641.6 (1617.6/1665.6) | 1675.7 | 1198.2 | CHECKPOINT |
| `gen7_b61` | 274,576 | 1750.6 (1703.7/1797.4) | 1849.0 | 1181.3 | PR_OPEN |
