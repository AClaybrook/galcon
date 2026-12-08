# Gen 7 PFSP Self-Play Telemetry - `gen7_b69` (CHECKPOINT)

- **Updated:** `2026-12-08 00:13:47 UTC` | **Elapsed:** `1.16h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1694.8 +/- 74.0** | #4/15 | 75-0-85 (46.9%) | 8.2 ms/t | wafflenn_im5:2-18 wafflenn:0-20 waffleopt:14-6 waffle:14-6 counter:13-7 |
| `pure_26r_50k` | **1718.7 +/- 74.3** | #4/15 | 78-0-82 (48.8%) | 8.3 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:15-5 waffle:18-2 counter:16-4 |
| `pure_16r_40k` | **1319.9 +/- 45.5** | #5/27 | 61-0-67 (47.7%) | 6.9 ms/t | wafflenn_im5:1-15 wafflenn:4-12 waffleopt:14-2 waffle:8-8 hivemind:10-6 |

### Wave `gen7_b69` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-103`, `wo t30=-2`), `midgame_passive=False` (`wn mid rdr/t=1.55`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (200t) | 4%/1.19/3.68 (opp 30%/0.84/0.97) | 8%/0.77/1.55 (opp 47%/0.62/0.87) | -27 | -103 (`-0.42`) | -106 |
| `arena:waffleopt` | 10-0-6 (190t) | 4%/1.19/3.85 (opp 13%/0.78/1.33) | 22%/0.70/2.32 (opp 32%/0.68/0.86) | +6 | -32 (`+0.05`) | -37 |

### Gen 7.5 Live Flight Recorder (`OK` | bottleneck=`opening_limited`)
- **Freeze Scan (`20` eval seeds):** `0` deadlocks | tick-0 send=`100%` | first move mean/max=`0.0/0t`
- **Held-Out Value & Action Health (`67` probe states):** `val_mse=0.288` | `sign_acc=85.1%` | `P(HOLD) open/mid=1.0%/4.3%` | `MarginTarget=0.0%` | `hold_lp_mid=-4.55 med (p10 -34.75, mean -11.81)` | `ent_act open/mid=1.45/1.54`
- **PFSP League Health:** `pool=7` | `game_span=163,216g` | `wr_ema=[40%..63%]` | `obsolete_pinned=0`
- **Plateau Watch:** 2-block delta `-18.2` Elo (`search_lift=+0.0` Elo)

#### Live Plateau Decoding A/B Sweep (`arena:waffleopt`, 12g/variant)
| Variant | W-D-L | Win% | Δ vs Base | Mean Len |
|---|---:|---:|---:|---:|
| `aggressive (-0.45 hold)` | 6-0-6 | 50.0% | +0.0% | 180.1t |
| `argmax_hold` | 6-0-6 | 50.0% | +0.0% | 192.8t |
| `baseline` | 6-0-6 | 50.0% | +0.0% | 180.1t |
| `multi_surge (thr=0.38)` | 6-0-6 | 50.0% | +0.0% | 156.6t |
| `patient (+0.45 hold)` | 6-0-6 | 50.0% | +0.0% | 180.1t |
| `focused_send (thr=0.62)` | 5-0-7 | 41.7% | -8.3% | 187.9t |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b68` | 284,080 | 1647.6 (1674.0/1621.2) | 1725.2 | 1264.1 | CHECKPOINT |
| `gen7_b69` | 288,832 | 1706.8 (1694.8/1718.7) | 0.0 | 1319.9 | CHECKPOINT |
