# Gen 7 PFSP Self-Play Telemetry - `gen7_b70` (CHECKPOINT)

- **Updated:** `2026-12-08 00:37:38 UTC` | **Elapsed:** `1.56h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1583.5 +/- 73.0** | #6/15 | 60-0-100 (37.5%) | 8.2 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:15-5 waffle:8-12 counter:12-8 |
| `pure_26r_50k` | **1714.7 +/- 74.3** | #4/15 | 77-0-83 (48.1%) | 8.2 ms/t | wafflenn_im5:0-20 wafflenn:2-18 waffleopt:13-7 waffle:18-2 counter:18-2 |
| `pure_16r_40k` | **1193.5 +/- 44.8** | #7/27 | 45-2-81 (35.9%) | 6.7 ms/t | wafflenn_im5:1-14 wafflenn:3-13 waffleopt:8-7 waffle:11-5 hivemind:7-9 |
| `search_26r_40k` | **1781.4 +/- 75.4** | #4/15 | 85-0-75 (53.1%) | 31.7 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:16-4 waffle:14-6 counter:16-4 |
| `search_26r_50k` | **1772.7 +/- 75.3** | #4/15 | 84-0-76 (52.5%) | 32.1 ms/t | wafflenn_im5:0-20 wafflenn:4-16 waffleopt:15-5 waffle:18-2 counter:19-1 |

### Wave `gen7_b70` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-125`, `wo t30=-26`), `midgame_passive=False` (`wn mid rdr/t=2.21`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (173t) | 5%/1.01/3.56 (opp 21%/0.93/1.32) | 9%/0.71/2.21 (opp 47%/0.66/0.97) | -22 | -125 (`-0.59`) | -147 |
| `arena:waffleopt` | 11-0-5 (171t) | 9%/0.93/3.77 (opp 14%/0.79/1.27) | 18%/0.89/3.39 (opp 29%/0.73/1.08) | -2 | +34 (`+0.29`) | -84 |

### Gen 7.5 Live Flight Recorder (`OK` | bottleneck=`opening_limited`)
- **Freeze Scan (`20` eval seeds):** `0` deadlocks | tick-0 send=`100%` | first move mean/max=`0.0/0t`
- **Held-Out Value & Action Health (`67` probe states):** `val_mse=0.332` | `sign_acc=80.6%` | `P(HOLD) open/mid=1.0%/3.4%` | `MarginTarget=0.0%` | `hold_lp_mid=-5.38 med (p10 -34.03, mean -12.91)` | `ent_act open/mid=1.44/1.58`
- **PFSP League Health:** `pool=8` | `game_span=167,968g` | `wr_ema=[46%..71%]` | `obsolete_pinned=0`
- **Plateau Watch:** 2-block delta `-18.2` Elo (`search_lift=+128.0` Elo)

#### Live Plateau Decoding A/B Sweep (`arena:waffleopt`, 12g/variant)
| Variant | W-D-L | Win% | Δ vs Base | Mean Len |
|---|---:|---:|---:|---:|
| `focused_send (thr=0.62)` | 8-0-4 | 66.7% | +8.4% | 192.6t |
| `multi_surge (thr=0.38)` | 8-0-4 | 66.7% | +8.4% | 172.2t |
| `aggressive (-0.45 hold)` | 7-0-5 | 58.3% | +0.0% | 180.6t |
| `argmax_hold` | 7-0-5 | 58.3% | +0.0% | 197.9t |
| `baseline` | 7-0-5 | 58.3% | +0.0% | 179.8t |
| `patient (+0.45 hold)` | 7-0-5 | 58.3% | +0.0% | 179.1t |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b68` | 284,080 | 1647.6 (1674.0/1621.2) | 1725.2 | 1264.1 | CHECKPOINT |
| `gen7_b69` | 288,832 | 1706.8 (1694.8/1718.7) | 0.0 | 1319.9 | CHECKPOINT |
| `gen7_b70` | 293,584 | 1649.1 (1583.5/1714.7) | 1777.1 | 1193.5 | CHECKPOINT |
