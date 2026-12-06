# Gen 7 PFSP Self-Play Telemetry - `gen7_b9` (NEW_BEST)

- **Updated:** `2026-12-06 14:25:44 UTC` | **Elapsed:** `1.62h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1453.5 +/- 72.6** | #7/15 | 61-0-99 (38.1%) | 7.9 ms/t | wafflenn:0-20 waffleopt:7-13 waffle:8-12 counter:8-12 |
| `pure_26r_50k` | **1489.3 +/- 72.3** | #7/15 | 67-0-93 (41.9%) | 7.8 ms/t | wafflenn:0-20 waffleopt:11-9 waffle:8-12 counter:12-8 |
| `pure_16r_40k` | **962.4 +/- 46.1** | #19/27 | 28-0-100 (21.9%) | 6.6 ms/t | wafflenn:0-16 waffleopt:8-8 waffle:5-11 hivemind:0-16 counter:3-13 |

### Wave `gen7_b9` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-82`, `wo t30=-69`), `midgame_passive=False` (`wn mid rdr/t=0.37`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-82, wo t30=-69): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (137t) | 24%/0.91/2.14 (opp 19%/1.07/1.03) | 80%/0.23/0.37 (opp 59%/0.50/0.67) | -35 | -82 (`-0.52`) | -147 |
| `arena:waffleopt` | 5-0-11 (130t) | 19%/0.93/2.56 (opp 9%/0.85/1.13) | 60%/0.44/0.51 (opp 18%/1.10/1.51) | -19 | -77 (`-0.22`) | -142 |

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
