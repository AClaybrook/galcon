# Gen 7 PFSP Self-Play Telemetry - `gen7_b7` (CHECKPOINT)

- **Updated:** `2026-12-06 13:57:47 UTC` | **Elapsed:** `1.15h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1379.3 +/- 73.2** | #8/15 | 51-0-109 (31.9%) | 7.7 ms/t | wafflenn:0-20 waffleopt:4-16 waffle:4-16 counter:10-10 |
| `pure_26r_50k` | **1383.0 +/- 73.0** | #8/15 | 52-0-108 (32.5%) | 7.7 ms/t | wafflenn:0-20 waffleopt:5-15 waffle:7-13 counter:8-12 |
| `pure_16r_40k` | **997.2 +/- 44.9** | #19/27 | 32-0-96 (25.0%) | 6.5 ms/t | wafflenn:0-16 waffleopt:6-10 waffle:5-11 hivemind:2-14 counter:3-13 |

### Wave `gen7_b7` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-98`, `wo t30=-18`), `midgame_passive=True` (`wn mid rdr/t=0.34`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** healthy progression — keeping remote base dials unchanged

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (122t) | 17%/0.92/4.67 (opp 18%/0.96/1.32) | 90%/0.10/0.34 (opp 62%/0.52/0.22) | -53 | -98 (`-0.70`) | -188 |
| `arena:waffleopt` | 3-0-13 (179t) | 13%/1.02/5.43 (opp 9%/0.87/1.42) | 51%/0.47/1.81 (opp 15%/1.01/1.40) | -31 | -51 (`-0.30`) | -128 |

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
