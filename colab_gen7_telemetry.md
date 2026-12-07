# Gen 7 PFSP Self-Play Telemetry - `gen7_b37` (CHECKPOINT)

- **Updated:** `2026-12-07 02:45:47 UTC` | **Elapsed:** `2.88h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1590.6 +/- 73.0** | #6/15 | 59-4-97 (38.1%) | 2.3 ms/t | wafflenn_im5:1-19 wafflenn:0-20 waffleopt:7-13 waffle:10-10 counter:15-5 |
| `pure_26r_50k` | **1642.8 +/- 73.4** | #5/15 | 68-0-92 (42.5%) | 2.4 ms/t | wafflenn_im5:1-19 wafflenn:2-18 waffleopt:10-10 waffle:13-7 counter:16-4 |
| `pure_16r_40k` | **1218.0 +/- 44.8** | #7/27 | 48-2-78 (38.3%) | 1.8 ms/t | wafflenn_im5:0-14 wafflenn:0-16 waffleopt:8-8 waffle:10-6 hivemind:10-6 |
| `search_26r_40k` | **1520.3 +/- 72.9** | #7/15 | 49-4-107 (31.9%) | 7.5 ms/t | wafflenn_im5:0-20 wafflenn:0-20 waffleopt:6-14 waffle:9-11 counter:9-11 |
| `search_26r_50k` | **1762.4 +/- 74.9** | #4/15 | 83-0-77 (51.9%) | 8.7 ms/t | wafflenn_im5:1-19 wafflenn:1-19 waffleopt:12-8 waffle:15-5 counter:15-5 |

### Wave `gen7_b37` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-90`, `wo t30=-70`), `midgame_passive=False` (`wn mid rdr/t=0.51`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (144t) | 18%/1.07/3.96 (opp 20%/1.00/1.33) | 74%/0.42/0.51 (opp 39%/0.90/0.78) | -30 | -90 (`-0.46`) | -199 |
| `arena:waffleopt` | 6-0-10 (130t) | 34%/0.94/1.96 (opp 11%/0.87/1.22) | 41%/0.69/2.62 (opp 11%/1.03/1.35) | -15 | -42 (`-0.19`) | -40 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen7_b13` | 33,696 | 1489.2 (1438.7/1539.8) | 0.0 | 1084.2 | CHECKPOINT |
| `gen7_b14` | 36,288 | 1492.0 (1431.7/1552.2) | 0.0 | 1088.8 | CHECKPOINT |
| `gen7_b15` | 38,880 | 1422.7 (1424.7/1420.6) | 0.0 | 1069.4 | CHECKPOINT |
| `gen7_b16` | 42,272 | 1523.3 (1463.9/1582.7) | 1574.1 | 1078.1 | NEW_BEST |
| `gen7_b17` | 45,664 | 1470.0 (1395.3/1544.8) | 0.0 | 1062.6 | CHECKPOINT |
| `gen7_b18` | 49,056 | 1544.4 (1486.1/1602.7) | 1573.8 | 1085.3 | PR_OPEN |
| `gen7_b19` | 52,448 | 1539.5 (1438.2/1640.8) | 1555.2 | 1055.0 | CHECKPOINT |
| `gen7_b20` | 55,840 | 1507.1 (1401.6/1612.6) | 1527.5 | 1137.1 | CHECKPOINT |
| `gen7_b21` | 59,232 | 1521.6 (1496.3/1546.9) | 1602.8 | 1138.3 | CHECKPOINT |
| `gen7_b22` | 63,984 | 1597.3 (1524.4/1670.3) | 1601.9 | 1147.1 | PR_OPEN |
| `gen7_b23` | 66,016 | 1519.5 (1411.7/1627.3) | 1586.3 | 1107.1 | CHECKPOINT |
| `gen7_b24` | 74,336 | 1565.1 (1480.7/1649.4) | 1615.4 | 1092.1 | CHECKPOINT |
| `gen7_b25` | 82,656 | 1579.6 (1533.2/1625.9) | 1617.5 | 1168.9 | CHECKPOINT |
| `gen7_b26` | 90,976 | 1609.0 (1606.3/1611.7) | 1633.7 | 1025.2 | PR_OPEN |
| `gen7_b27` | 99,296 | 1583.2 (1533.2/1633.1) | 1649.7 | 1148.8 | CHECKPOINT |
| `gen7_b28` | 107,616 | 1583.8 (1533.3/1634.2) | 1619.8 | 1223.8 | CHECKPOINT |
| `gen7_b29` | 115,936 | 1611.2 (1532.2/1690.3) | 1680.2 | 1214.2 | NEW_BEST |
| `gen7_b30` | 124,256 | 1634.0 (1588.9/1679.1) | 1642.8 | 1210.1 | PR_OPEN |
| `gen7_b31` | 132,576 | 1596.2 (1596.7/1595.8) | 1657.4 | 1215.0 | CHECKPOINT |
| `gen7_b32` | 140,896 | 1649.2 (1574.1/1724.4) | 1685.7 | 1181.3 | PR_OPEN |
| `gen7_b33` | 149,216 | 1667.2 (1552.7/1781.6) | 1719.8 | 1289.5 | PR_OPEN |
| `gen7_b34` | 157,536 | 1692.4 (1634.9/1749.9) | 1655.7 | 1239.8 | PR_OPEN |
| `gen7_b35` | 165,856 | 1600.5 (1568.3/1632.7) | 1647.2 | 1201.2 | CHECKPOINT |
| `gen7_b36` | 174,176 | 1614.7 (1595.8/1633.6) | 1665.8 | 1243.4 | CHECKPOINT |
| `gen7_b37` | 182,496 | 1616.7 (1590.6/1642.8) | 1641.3 | 1218.0 | CHECKPOINT |
