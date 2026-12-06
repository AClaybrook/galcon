# Gen 7 PFSP Self-Play Telemetry - `gen7_b3` (NEW_BEST)

- **Updated:** `2026-12-06 13:02:24 UTC` | **Elapsed:** `0.23h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1318.2 +/- 73.8** | #9/15 | 44-0-116 (27.5%) | 7.3 ms/t | wafflenn:0-20 waffleopt:4-16 waffle:1-19 counter:10-10 |
| `pure_26r_50k` | **1327.6 +/- 73.8** | #9/15 | 45-0-115 (28.1%) | 7.2 ms/t | wafflenn:0-20 waffleopt:2-18 waffle:0-20 counter:11-9 |
| `pure_16r_40k` | **1025.9 +/- 44.1** | #16/27 | 35-1-92 (27.7%) | 6.2 ms/t | wafflenn:1-15 waffleopt:4-12 waffle:5-11 hivemind:5-11 counter:11-5 |

### Wave `gen7_b3` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-183`, `wo t30=-127`), `midgame_passive=False` (`wn mid rdr/t=0.81`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-183, wo t30=-127): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (113t) | 22%/0.57/3.44 (opp 32%/0.80/0.81) | 82%/0.10/0.81 (opp 75%/0.31/0.12) | -138 | -183 (`-0.75`) | -193 |
| `arena:waffleopt` | 2-0-14 (118t) | 10%/0.74/7.25 (opp 9%/0.81/1.37) | 62%/0.29/2.59 (opp 22%/0.86/1.16) | -121 | -70 (`-0.41`) | -256 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen7_b1` | 2,592 | 1137.8 (1175.5/1100.2) | 0.0 | 845.0 | NEW_BEST |
| `gen7_b2` | 5,184 | 1261.2 (1229.7/1292.7) | 0.0 | 1033.8 | NEW_BEST |
| `gen7_b3` | 7,776 | 1322.9 (1318.2/1327.6) | 0.0 | 1025.9 | NEW_BEST |
