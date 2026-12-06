# Gen 7 PFSP Self-Play Telemetry - `gen7_b1` (NEW_BEST)

- **Updated:** `2026-12-06 11:42:08 UTC` | **Elapsed:** `0.28h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1175.5 +/- 76.6** | #9/15 | 30-0-130 (18.8%) | 8.1 ms/t | wafflenn:2-18 waffleopt:2-18 waffle:2-18 counter:6-14 |
| `pure_26r_50k` | **1100.2 +/- 77.4** | #9/15 | 25-0-135 (15.6%) | 7.9 ms/t | wafflenn:1-19 waffleopt:2-18 waffle:2-18 counter:9-11 |
| `pure_16r_40k` | **845.0 +/- 52.3** | #20/27 | 17-0-111 (13.3%) | 7.0 ms/t | wafflenn:0-16 waffleopt:4-12 waffle:2-14 hivemind:1-15 counter:7-9 |

### Wave `gen7_b1` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-269`, `wo t30=-190`), `midgame_passive=False` (`wn mid rdr/t=1.77`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-269, wo t30=-190): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (128t) | 21%/0.55/3.01 (opp 26%/0.93/0.81) | 42%/0.29/1.77 (opp 82%/0.24/0.29) | -210 | -269 (`-0.80`) | -258 |
| `arena:waffleopt` | 1-0-15 (107t) | 14%/0.74/6.31 (opp 11%/0.80/1.38) | 61%/0.24/0.95 (opp 36%/0.66/1.15) | -156 | -185 (`-0.41`) | -344 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Progression

| Block | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---:|---:|---:|---:|---|
| `gen7_b1` | 2,592 | 1137.8 (1175.5/1100.2) | 0.0 | 845.0 | NEW_BEST |
