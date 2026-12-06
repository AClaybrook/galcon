# Gen 7 PFSP Self-Play Telemetry - `gen7_b11` (CHECKPOINT)

- **Updated:** `2026-12-06 14:54:22 UTC` | **Elapsed:** `2.09h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1375.7 +/- 73.1** | #8/15 | 51-0-109 (31.9%) | 8.3 ms/t | wafflenn:0-20 waffleopt:5-15 waffle:4-16 counter:6-14 |
| `pure_26r_50k` | **1446.5 +/- 72.7** | #7/15 | 60-0-100 (37.5%) | 8.3 ms/t | wafflenn:0-20 waffleopt:8-12 waffle:8-12 counter:8-12 |
| `pure_16r_40k` | **869.6 +/- 50.6** | #19/27 | 19-0-109 (14.8%) | 6.6 ms/t | wafflenn:0-16 waffleopt:2-14 waffle:2-14 hivemind:0-16 counter:2-14 |

### Wave `gen7_b11` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-226`, `wo t30=-36`), `midgame_passive=True` (`wn mid rdr/t=0.15`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-226, wo t30=-36): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (117t) | 29%/1.00/2.10 (opp 26%/0.99/0.77) | 85%/0.17/0.15 (opp 63%/0.48/0.29) | -38 | -226 (`-0.68`) | -177 |
| `arena:waffleopt` | 3-0-13 (122t) | 22%/1.10/2.05 (opp 10%/0.88/1.14) | 59%/0.59/1.47 (opp 9%/1.22/1.43) | +15 | -145 (`-0.53`) | -258 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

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
