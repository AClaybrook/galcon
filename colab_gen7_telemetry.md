# Gen 7 PFSP Self-Play Telemetry - `gen7_b8` (CHECKPOINT)

- **Updated:** `2026-12-06 14:11:42 UTC` | **Elapsed:** `1.38h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1358.9 +/- 73.2** | #9/15 | 49-0-111 (30.6%) | 7.7 ms/t | wafflenn:0-20 waffleopt:7-13 waffle:5-15 counter:6-14 |
| `pure_26r_50k` | **1406.2 +/- 72.8** | #8/15 | 55-0-105 (34.4%) | 7.6 ms/t | wafflenn:0-20 waffleopt:5-15 waffle:6-14 counter:9-11 |
| `pure_16r_40k` | **1092.8 +/- 43.1** | #8/27 | 44-0-84 (34.4%) | 6.4 ms/t | wafflenn:0-16 waffleopt:7-9 waffle:7-9 hivemind:4-12 counter:7-9 |

### Wave `gen7_b8` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-111`, `wo t30=+8`), `midgame_passive=False` (`wn mid rdr/t=0.69`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-111, wo t30=+8): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (122t) | 21%/1.04/3.29 (opp 23%/1.03/0.96) | 75%/0.37/0.69 (opp 48%/0.72/0.46) | -54 | -111 (`-0.54`) | -209 |
| `arena:waffleopt` | 4-0-12 (140t) | 16%/1.06/3.38 (opp 6%/0.89/1.37) | 50%/0.65/2.06 (opp 13%/1.23/1.48) | -3 | -92 (`-0.40`) | -189 |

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
