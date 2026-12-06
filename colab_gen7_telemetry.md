# Gen 7 PFSP Self-Play Telemetry - `gen7_b19` (CHECKPOINT)

- **Updated:** `2026-12-06 21:46:18 UTC` | **Elapsed:** `1.48h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1438.2 +/- 72.7** | #7/15 | 59-0-101 (36.9%) | 8.0 ms/t | wafflenn:1-19 waffleopt:7-13 waffle:8-12 counter:10-10 |
| `pure_26r_50k` | **1640.8 +/- 73.2** | #5/15 | 87-0-73 (54.4%) | 7.9 ms/t | wafflenn:2-18 waffleopt:9-11 waffle:12-8 counter:13-7 |
| `pure_16r_40k` | **1055.0 +/- 43.6** | #16/27 | 39-0-89 (30.5%) | 6.5 ms/t | wafflenn:1-15 waffleopt:8-8 waffle:6-10 hivemind:2-14 counter:7-9 |
| `search_26r_40k` | **1481.6 +/- 72.5** | #7/15 | 65-0-95 (40.6%) | 29.7 ms/t | wafflenn:1-19 waffleopt:9-11 waffle:7-13 counter:6-14 |
| `search_26r_50k` | **1628.7 +/- 73.0** | #5/15 | 86-0-74 (53.8%) | 31.2 ms/t | wafflenn:1-19 waffleopt:11-9 waffle:12-8 counter:12-8 |

### Wave `gen7_b19` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-92`, `wo t30=+1`), `midgame_passive=False` (`wn mid rdr/t=2.50`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (129t) | 20%/1.13/1.61 (opp 17%/1.09/1.17) | 55%/0.52/2.50 (opp 45%/0.54/1.09) | +11 | -92 (`-0.49`) | -144 |
| `arena:waffleopt` | 5-0-11 (119t) | 23%/1.18/1.85 (opp 4%/1.04/1.37) | 32%/0.67/1.63 (opp 12%/1.21/2.16) | +8 | -104 (`-0.42`) | -70 |

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen7_b1` | 2,592 | 1137.8 (1175.5/1100.2) | 0.0 | 845.0 | NEW_BEST |
| `gen7_b2` | 5,184 | 1261.2 (1229.7/1292.7) | 0.0 | 1033.8 | NEW_BEST |
| `gen7_b3` | 7,776 | 1322.9 (1318.2/1327.6) | 0.0 | 1025.9 | NEW_BEST |
| `gen7_b4` | 10,368 | 1251.2 (1183.7/1318.8) | 0.0 | 1082.1 | CHECKPOINT |
| `gen7_b5` | 12,960 | 1400.6 (1394.4/1406.8) | 0.0 | 1091.8 | NEW_BEST |
| `gen7_b6` | 15,552 | 1398.1 (1313.3/1482.9) | 0.0 | 1077.1 | CHECKPOINT |
| `gen7_b7` | 18,144 | 1381.2 (1379.3/1383.0) | 0.0 | 997.2 | CHECKPOINT |
| `gen7_b8` | 20,736 | 1382.6 (1358.9/1406.2) | 0.0 | 1092.8 | CHECKPOINT |
| `gen7_b9` | 23,328 | 1471.4 (1453.5/1489.3) | 0.0 | 962.4 | NEW_BEST |
| `gen7_b10` | 25,920 | 1394.9 (1347.1/1442.8) | 0.0 | 803.7 | CHECKPOINT |
| `gen7_b11` | 28,512 | 1411.1 (1375.7/1446.5) | 0.0 | 869.6 | CHECKPOINT |
| `gen7_b12` | 31,104 | 1500.4 (1461.1/1539.8) | 1481.0 | 1029.5 | NEW_BEST |
| `gen7_b13` | 33,696 | 1489.2 (1438.7/1539.8) | 0.0 | 1084.2 | CHECKPOINT |
| `gen7_b14` | 36,288 | 1492.0 (1431.7/1552.2) | 0.0 | 1088.8 | CHECKPOINT |
| `gen7_b15` | 38,880 | 1422.7 (1424.7/1420.6) | 0.0 | 1069.4 | CHECKPOINT |
| `gen7_b16` | 42,272 | 1523.3 (1463.9/1582.7) | 1574.1 | 1078.1 | NEW_BEST |
| `gen7_b17` | 45,664 | 1470.0 (1395.3/1544.8) | 0.0 | 1062.6 | CHECKPOINT |
| `gen7_b18` | 49,056 | 1544.4 (1486.1/1602.7) | 1573.8 | 1085.3 | PR_OPEN |
| `gen7_b19` | 52,448 | 1539.5 (1438.2/1640.8) | 1555.2 | 1055.0 | CHECKPOINT |
