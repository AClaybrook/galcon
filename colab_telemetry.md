# Colab Telemetry — `gen6_v22` (rejected)

- **Updated:** `2026-12-05 15:43:17 UTC` | **Workers:** `12` | **Elapsed:** `0.38h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1661.1 ± 73.7** | #4/14 | 89-0-71 (55.6%) | 11.9 ms/t | wafflenn:2-18 waffleopt:8-12 waffle:13-7 counter:19-1 |
| `pure_26r_50k` | **1634.3 ± 73.3** | #4/14 | 86-0-74 (53.8%) | 11.4 ms/t | wafflenn:0-20 waffleopt:9-11 waffle:13-7 counter:17-3 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.2 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1177.1 ± 42.9** | #6/26 | 55-0-73 (43.0%) | 9.6 ms/t | wafflenn:1-15 waffleopt:9-7 waffle:10-6 hivemind:4-12 counter:11-5 |
| `search_26r_40k` | **1788.1 ± 76.0** | #3/14 | 104-0-56 (65.0%) | 39.2 ms/t | wafflenn:2-18 waffleopt:16-4 waffle:14-6 counter:20-0 |
| `search_26r_50k` | **1753.4 ± 75.3** | #3/14 | 100-0-60 (62.5%) | 38.8 ms/t | wafflenn:0-20 waffleopt:13-7 waffle:15-5 counter:19-1 |

### Wave `gen6_v22` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-153`, `wo t30=-40`), `midgame_passive=True` (`wn mid rdr/t=0.14`), `eval_overfit=False`, `s16_dip=True`, `seed_gap(pure/search)=26.8/34.7`, `stagnation=1`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-153, wo t30=-40): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0 ; s16_dip (1177.1 < 1180): raised ppo.s16_frac=0.24 ; dynamic_opponents (wn=5%, wopt=42%, waf=65%): waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (123t) | 20%/0.72/0.81 (opp 21%/1.11/1.11) | 56%/0.55/0.14 (opp 41%/1.01/0.49) | -71 | -153 (`-0.41`) | -142 |
| `arena:waffleopt` | 5-0-11 (151t) | 16%/0.81/1.71 (opp 10%/0.82/1.29) | 30%/0.70/1.72 (opp 8%/0.96/2.38) | -18 | +7 (`-0.19`) | -136 |

**Active dials used this wave:** `lr=2.5e-05`, `open_lr_scale=0.35`, `kl_coef=0.1`, `temp=0.58`, `s16_frac=0.18`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=2.5e-05`, `open_lr_scale=0.35`, `kl_coef=0.1`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v22` | rejected | 1647.7 (1661.1/1634.3) | 1770.8 | 1634.0 | 1177.1 | 40.6% |
