# Gen 7 PFSP Self-Play Telemetry - `gen7_b62` (CHECKPOINT)

- **Updated:** `2026-12-07 19:46:20 UTC` | **Elapsed:** `0.88h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1750.1 +/- 74.6** | #4/15 | 82-0-78 (51.2%) | 8.1 ms/t | wafflenn_im5:3-17 wafflenn:2-18 waffleopt:16-4 waffle:13-7 counter:15-5 |
| `pure_26r_50k` | **1695.6 +/- 74.0** | #4/15 | 75-0-85 (46.9%) | 8.0 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:16-4 waffle:16-4 counter:19-1 |
| `pure_16r_40k` | **1347.0 +/- 46.0** | #4/27 | 64-0-64 (50.0%) | 6.7 ms/t | wafflenn_im5:1-15 wafflenn:0-16 waffleopt:16-0 waffle:11-5 hivemind:12-4 |
| `search_26r_40k` | **1754.5 +/- 74.9** | #4/15 | 82-0-78 (51.2%) | 29.7 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:15-5 waffle:15-5 counter:17-3 |
| `search_26r_50k` | **1815.3 +/- 75.9** | #4/15 | 89-0-71 (55.6%) | 30.8 ms/t | wafflenn_im5:1-19 wafflenn:2-18 waffleopt:17-3 waffle:17-3 counter:18-2 |

### Wave `gen7_b62` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-41`, `wo t30=+41`), `midgame_passive=False` (`wn mid rdr/t=1.27`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (168t) | 6%/1.07/4.00 (opp 20%/0.95/1.36) | 7%/0.49/1.27 (opp 56%/0.60/0.58) | -5 | -41 (`-0.35`) | -213 |
| `arena:waffleopt` | 13-0-3 (154t) | 6%/1.01/4.48 (opp 10%/0.74/1.45) | 8%/0.78/5.97 (opp 29%/0.76/1.37) | -6 | +48 (`+0.32`) | +26 |

### Gen 7.5 Live Flight Recorder (`ALERT` | bottleneck=`red_flag_bug`)
- **Freeze Scan (`20` eval seeds):** `0` deadlocks | tick-0 send=`100%` | first move mean/max=`0.0/0t`
- **Held-Out Value & Action Health (`86` probe states):** `val_mse=0.281` | `sign_acc=88.4%` | `P(HOLD) open/mid=1.6%/9.6%` | `MarginTarget=0.0%` | `hold_lp=-24.84 (min -136.46)` | `ent_act open/mid=1.44/1.62`
- **PFSP League Health:** `pool=11` | `game_span=158,208g` | `wr_ema=[37%..81%]` | `obsolete_pinned=0`
- **RED FLAGS:** `hold_head_collapsed (p_hold_mid=0.096, hold_lp_min=-136.46)`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b62` | 283,456 | 1722.8 (1750.1/1695.6) | 1784.9 | 1347.0 | CHECKPOINT |
