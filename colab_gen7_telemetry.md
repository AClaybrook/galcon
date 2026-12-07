# Gen 7 PFSP Self-Play Telemetry - `gen7_b68` (CHECKPOINT)

- **Updated:** `2026-12-07 23:53:36 UTC` | **Elapsed:** `0.83h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1674.0 +/- 73.7** | #4/15 | 72-0-88 (45.0%) | 8.4 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:10-10 waffle:13-7 counter:19-1 |
| `pure_26r_50k` | **1621.2 +/- 73.2** | #5/15 | 65-0-95 (40.6%) | 8.3 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:11-9 waffle:13-7 counter:16-4 |
| `pure_16r_40k` | **1264.1 +/- 45.0** | #5/27 | 54-1-73 (42.6%) | 6.8 ms/t | wafflenn_im5:0-15 wafflenn:0-16 waffleopt:13-3 waffle:11-5 hivemind:10-6 |
| `search_26r_40k` | **1680.1 +/- 73.8** | #4/15 | 73-0-87 (45.6%) | 30.3 ms/t | wafflenn_im5:0-20 wafflenn:1-19 waffleopt:14-6 waffle:13-7 counter:15-5 |
| `search_26r_50k` | **1770.2 +/- 75.2** | #4/15 | 84-0-76 (52.5%) | 31.0 ms/t | wafflenn_im5:0-20 wafflenn:3-17 waffleopt:16-4 waffle:18-2 counter:15-5 |

### Wave `gen7_b68` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-161`, `wo t30=-15`), `midgame_passive=False` (`wn mid rdr/t=1.33`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (184t) | 8%/1.14/3.45 (opp 24%/0.87/1.13) | 8%/0.55/1.33 (opp 52%/0.60/0.57) | -35 | -161 (`-0.51`) | -177 |
| `arena:waffleopt` | 8-0-8 (156t) | 6%/1.23/3.72 (opp 15%/0.73/1.44) | 12%/0.66/2.81 (opp 40%/0.72/0.97) | +22 | -100 (`-0.21`) | -192 |

### Gen 7.5 Live Flight Recorder (`OK` | bottleneck=`opening_limited`)
- **Freeze Scan (`20` eval seeds):** `0` deadlocks | tick-0 send=`100%` | first move mean/max=`0.0/0t`
- **Held-Out Value & Action Health (`67` probe states):** `val_mse=0.264` | `sign_acc=86.6%` | `P(HOLD) open/mid=1.8%/8.2%` | `MarginTarget=1.5%` | `hold_lp_mid=-3.80 med (p10 -35.67, mean -11.37)` | `ent_act open/mid=1.25/1.51`
- **PFSP League Health:** `pool=6` | `game_span=158,464g` | `wr_ema=[48%..77%]` | `obsolete_pinned=0`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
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
| `gen7_b68` | 284,080 | 1647.6 (1674.0/1621.2) | 1725.2 | 1264.1 | CHECKPOINT |
