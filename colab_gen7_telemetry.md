# Gen 7 PFSP Self-Play Telemetry - `gen7_b66` (CHECKPOINT)

- **Updated:** `2026-12-07 21:30:55 UTC` | **Elapsed:** `2.62h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1597.9 +/- 73.0** | #6/15 | 62-0-98 (38.8%) | 8.2 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:10-10 waffle:9-11 counter:13-7 |
| `pure_26r_50k` | **1720.0 +/- 74.3** | #4/15 | 78-0-82 (48.8%) | 8.3 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:13-7 waffle:15-5 counter:17-3 |
| `pure_16r_40k` | **1271.6 +/- 45.2** | #5/27 | 54-2-72 (43.0%) | 6.8 ms/t | wafflenn_im5:0-14 wafflenn:1-15 waffleopt:12-4 waffle:11-5 hivemind:7-9 |
| `search_26r_40k` | **1674.7 +/- 73.8** | #4/15 | 72-0-88 (45.0%) | 28.3 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:10-10 waffle:13-7 counter:16-4 |
| `search_26r_50k` | **1716.1 +/- 74.3** | #4/15 | 77-0-83 (48.1%) | 29.3 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:10-10 waffle:16-4 counter:18-2 |

### Wave `gen7_b66` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-114`, `wo t30=-2`), `midgame_passive=False` (`wn mid rdr/t=0.75`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (143t) | 10%/1.06/2.56 (opp 28%/0.88/1.01) | 9%/0.47/0.75 (opp 65%/0.58/0.30) | -38 | -114 (`-0.76`) | -290 |
| `arena:waffleopt` | 8-0-8 (172t) | 9%/0.98/3.93 (opp 10%/0.88/1.42) | 12%/0.47/1.52 (opp 44%/0.59/0.71) | +8 | -137 (`-0.21`) | -179 |

### Gen 7.5 Live Flight Recorder (`ALERT` | bottleneck=`red_flag_bug`)
- **Freeze Scan (`20` eval seeds):** `0` deadlocks | tick-0 send=`100%` | first move mean/max=`0.0/0t`
- **Held-Out Value & Action Health (`86` probe states):** `val_mse=0.327` | `sign_acc=84.9%` | `P(HOLD) open/mid=0.8%/4.8%` | `MarginTarget=0.0%` | `hold_lp=-24.79 (min -137.40)` | `ent_act open/mid=1.57/1.68`
- **PFSP League Health:** `pool=24` | `game_span=193,728g` | `wr_ema=[40%..66%]` | `obsolete_pinned=0`
- **RED FLAGS:** `hold_head_collapsed (p_hold_mid=0.048, hold_lp_min=-137.40)`
- **Plateau Watch:** 2-block delta `-48.0` Elo (`search_lift=+36.5` Elo)

#### Live Plateau Decoding A/B Sweep (`arena:waffleopt`, 12g/variant)
| Variant | W-D-L | Win% | Δ vs Base | Mean Len |
|---|---:|---:|---:|---:|
| `aggressive (-0.45 hold)` | 4-0-8 | 33.3% | +0.0% | 171.0t |
| `argmax_hold` | 4-0-8 | 33.3% | +0.0% | 169.7t |
| `baseline` | 4-0-8 | 33.3% | +0.0% | 171.0t |
| `focused_send (thr=0.62)` | 4-0-8 | 33.3% | +0.0% | 178.2t |
| `patient (+0.45 hold)` | 4-0-8 | 33.3% | +0.0% | 171.0t |
| `multi_surge (thr=0.38)` | 2-0-10 | 16.7% | -16.6% | 177.5t |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b65` | 310,096 | 1645.8 (1582.4/1709.3) | 0.0 | 1255.8 | CHECKPOINT |
| `gen7_b66` | 318,976 | 1659.0 (1597.9/1720.0) | 1695.4 | 1271.6 | CHECKPOINT |
