# Gen 7 PFSP Self-Play Telemetry - `gen7_b72` (CHECKPOINT)

- **Updated:** `2026-12-08 01:23:50 UTC` | **Elapsed:** `2.33h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1695.2 +/- 73.9** | #4/15 | 75-0-85 (46.9%) | 8.2 ms/t | wafflenn_im5:1-19 wafflenn:3-17 waffleopt:13-7 waffle:15-5 counter:14-6 |
| `pure_26r_50k` | **1663.2 +/- 73.5** | #5/15 | 71-0-89 (44.4%) | 8.2 ms/t | wafflenn_im5:1-19 wafflenn:3-17 waffleopt:15-5 waffle:10-10 counter:15-5 |
| `pure_16r_40k` | **1232.3 +/- 44.9** | #6/27 | 50-1-77 (39.5%) | 6.9 ms/t | wafflenn_im5:2-13 wafflenn:2-14 waffleopt:10-6 waffle:10-6 hivemind:6-10 |
| `search_26r_40k` | **1729.6 +/- 74.4** | #4/15 | 79-0-81 (49.4%) | 30.1 ms/t | wafflenn_im5:0-20 wafflenn:3-17 waffleopt:10-10 waffle:14-6 counter:15-5 |
| `search_26r_50k` | **1671.7 +/- 73.6** | #4/15 | 72-0-88 (45.0%) | 29.5 ms/t | wafflenn_im5:2-18 wafflenn:1-19 waffleopt:16-4 waffle:12-8 counter:15-5 |

### Wave `gen7_b72` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-88`, `wo t30=+13`), `midgame_passive=False` (`wn mid rdr/t=1.64`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (193t) | 5%/1.05/3.17 (opp 22%/0.90/1.11) | 8%/0.51/1.64 (opp 48%/0.54/1.03) | -24 | -88 (`-0.41`) | -133 |
| `arena:waffleopt` | 9-0-7 (176t) | 6%/0.99/3.27 (opp 11%/0.87/1.48) | 20%/0.64/1.60 (opp 36%/0.73/1.04) | +7 | -27 (`+0.04`) | -111 |

### Gen 7.5 Live Flight Recorder (`ALERT` | bottleneck=`red_flag_bug`)
- **Freeze Scan (`20` eval seeds):** `0` deadlocks | tick-0 send=`100%` | first move mean/max=`0.0/0t`
- **Held-Out Value & Action Health (`67` probe states):** `val_mse=0.300` | `sign_acc=94.0%` | `P(HOLD) open/mid=0.4%/2.4%` | `MarginTarget=0.0%` | `hold_lp_mid=-5.28 med (p10 -33.93, mean -13.07)` | `ent_act open/mid=1.05/1.53`
- **PFSP League Health:** `pool=10` | `game_span=177,568g` | `wr_ema=[46%..73%]` | `obsolete_pinned=0`
- **RED FLAGS:** `hold_head_collapsed (p_hold_mid=0.024, hold_lp_mid_med=-5.28)`
- **Plateau Watch:** 2-block delta `-27.5` Elo (`search_lift=+21.5` Elo)

#### Live Plateau Decoding A/B Sweep (`arena:waffleopt`, 12g/variant)
| Variant | W-D-L | Win% | Δ vs Base | Mean Len |
|---|---:|---:|---:|---:|
| `aggressive (-0.45 hold)` | 6-0-6 | 50.0% | +0.0% | 183.9t |
| `argmax_hold` | 6-0-6 | 50.0% | +0.0% | 202.8t |
| `baseline` | 6-0-6 | 50.0% | +0.0% | 183.9t |
| `focused_send (thr=0.62)` | 6-0-6 | 50.0% | +0.0% | 173.8t |
| `multi_surge (thr=0.38)` | 6-0-6 | 50.0% | +0.0% | 156.0t |
| `patient (+0.45 hold)` | 6-0-6 | 50.0% | +0.0% | 183.9t |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b71` | 298,336 | 1603.8 (1627.8/1579.8) | 0.0 | 1200.2 | CHECKPOINT |
| `gen7_b72` | 303,224 | 1679.2 (1695.2/1663.2) | 1700.7 | 1232.3 | CHECKPOINT |
