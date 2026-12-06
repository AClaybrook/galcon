# Gen 7 PFSP Self-Play Telemetry - `gen7_b6` (CHECKPOINT)

- **Updated:** `2026-12-06 13:44:22 UTC` | **Elapsed:** `0.93h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1313.3 +/- 74.1** | #9/15 | 43-0-117 (26.9%) | 7.7 ms/t | wafflenn:0-20 waffleopt:3-17 waffle:4-16 counter:6-14 |
| `pure_26r_50k` | **1482.9 +/- 72.6** | #7/15 | 65-0-95 (40.6%) | 7.4 ms/t | wafflenn:0-20 waffleopt:9-11 waffle:6-14 counter:12-8 |
| `pure_16r_40k` | **1077.1 +/- 43.2** | #10/27 | 42-0-86 (32.8%) | 6.5 ms/t | wafflenn:0-16 waffleopt:6-10 waffle:4-12 hivemind:6-10 counter:7-9 |

### Wave `gen7_b6` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-118`, `wo t30=-83`), `midgame_passive=False` (`wn mid rdr/t=1.10`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-118, wo t30=-83): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (125t) | 14%/1.04/6.35 (opp 22%/0.92/1.32) | 84%/0.11/1.10 (opp 48%/0.72/0.37) | -58 | -118 (`-0.67`) | -200 |
| `arena:waffleopt` | 1-0-15 (137t) | 12%/1.09/5.99 (opp 10%/0.85/1.65) | 70%/0.32/2.00 (opp 6%/1.42/1.71) | -27 | -147 (`-0.47`) | -270 |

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
