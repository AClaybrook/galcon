# Gen 7 PFSP Self-Play Telemetry - `gen7_b64` (CHECKPOINT)

- **Updated:** `2026-12-07 20:36:50 UTC` | **Elapsed:** `1.72h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1583.2 +/- 73.0** | #6/15 | 60-0-100 (37.5%) | 8.4 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:9-11 waffle:13-7 counter:15-5 |
| `pure_26r_50k` | **1763.2 +/- 74.9** | #4/15 | 83-0-77 (51.9%) | 8.1 ms/t | wafflenn_im5:2-18 wafflenn:2-18 waffleopt:12-8 waffle:17-3 counter:18-2 |
| `pure_16r_40k` | **1259.0 +/- 45.0** | #5/27 | 54-0-74 (42.2%) | 6.8 ms/t | wafflenn_im5:0-16 wafflenn:4-12 waffleopt:10-6 waffle:10-6 hivemind:11-5 |
| `search_26r_40k` | **1581.7 +/- 72.9** | #6/15 | 60-0-100 (37.5%) | 29.0 ms/t | wafflenn_im5:2-18 wafflenn:0-20 waffleopt:9-11 waffle:11-9 counter:14-6 |
| `search_26r_50k` | **1860.1 +/- 77.0** | #4/15 | 93-0-67 (58.1%) | 31.2 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:17-3 waffle:18-2 counter:18-2 |

### Wave `gen7_b64` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-120`, `wo t30=+34`), `midgame_passive=False` (`wn mid rdr/t=0.92`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (171t) | 9%/1.25/2.47 (opp 24%/0.84/1.36) | 8%/0.60/0.92 (opp 62%/0.64/0.46) | -4 | -120 (`-0.71`) | -227 |
| `arena:waffleopt` | 5-0-11 (172t) | 13%/1.20/2.53 (opp 9%/0.86/1.25) | 8%/0.49/3.77 (opp 48%/0.64/1.23) | +39 | -52 (`-0.20`) | -207 |

### Gen 7.5 Live Flight Recorder (`ALERT` | bottleneck=`red_flag_bug`)
- **Freeze Scan (`20` eval seeds):** `0` deadlocks | tick-0 send=`100%` | first move mean/max=`0.0/0t`
- **Held-Out Value & Action Health (`86` probe states):** `val_mse=0.258` | `sign_acc=90.7%` | `P(HOLD) open/mid=0.7%/4.2%` | `MarginTarget=0.0%` | `hold_lp=-25.50 (min -133.75)` | `ent_act open/mid=1.59/1.76`
- **PFSP League Health:** `pool=19` | `game_span=175,968g` | `wr_ema=[38%..75%]` | `obsolete_pinned=0`
- **RED FLAGS:** `hold_head_collapsed (p_hold_mid=0.042, hold_lp_min=-133.75)`
- **Plateau Watch:** 2-block delta `-43.6` Elo (`search_lift=+47.7` Elo)

#### Live Plateau Decoding A/B Sweep (`arena:waffleopt`, 12g/variant)
| Variant | W-D-L | Win% | Δ vs Base | Mean Len |
|---|---:|---:|---:|---:|
| `multi_surge (thr=0.38)` | 7-0-5 | 58.3% | +25.0% | 146.3t |
| `focused_send (thr=0.62)` | 6-0-6 | 50.0% | +16.7% | 176.6t |
| `aggressive (-0.45 hold)` | 4-0-8 | 33.3% | +0.0% | 155.7t |
| `argmax_hold` | 4-0-8 | 33.3% | +0.0% | 161.3t |
| `baseline` | 4-0-8 | 33.3% | +0.0% | 155.7t |
| `patient (+0.45 hold)` | 4-0-8 | 33.3% | +0.0% | 155.7t |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b63` | 292,336 | 1707.0 (1634.2/1779.8) | 0.0 | 1163.0 | CHECKPOINT |
| `gen7_b64` | 301,216 | 1673.2 (1583.2/1763.2) | 1720.9 | 1259.0 | CHECKPOINT |
