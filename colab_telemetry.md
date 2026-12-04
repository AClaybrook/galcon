# Colab Telemetry — `gen6_v22` (rejected)

- **Updated:** `2026-12-04 22:57:58 UTC` | **Workers:** `12` | **Elapsed:** `0.35h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1654.8 ± 73.6** | #4/14 | 88-0-72 (55.0%) | 11.3 ms/t | wafflenn:0-20 waffleopt:7-13 waffle:11-9 counter:19-1 |
| `pure_26r_50k` | **1647.6 ± 73.4** | #4/14 | 88-0-72 (55.0%) | 10.8 ms/t | wafflenn:1-19 waffleopt:10-10 waffle:14-6 counter:17-3 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 6.8 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1190.9 ± 42.9** | #6/26 | 57-0-71 (44.5%) | 9.3 ms/t | wafflenn:2-14 waffleopt:9-7 waffle:10-6 hivemind:6-10 counter:10-6 |
| `search_26r_40k` | **1734.2 ± 74.8** | #3/14 | 98-0-62 (61.3%) | 37.9 ms/t | wafflenn:3-17 waffleopt:11-9 waffle:14-6 counter:19-1 |
| `search_26r_50k` | **1716.9 ± 74.5** | #3/14 | 96-0-64 (60.0%) | 37.7 ms/t | wafflenn:0-20 waffleopt:13-7 waffle:14-6 counter:18-2 |

### Wave `gen6_v22` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-169`, `wo t30=-66`), `midgame_passive=True` (`wn mid rdr/t=0.19`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=7.2/17.3`, `stagnation=1`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-169, wo t30=-66): set open_lr_scale=0.35, ei.open_epochs=2, ei.search_t=0.0 ; dynamic_opponents (wn=2%, wopt=42%, waf=62%): waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,hivemind,wafflenn

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (110t) | 19%/0.70/0.97 (opp 22%/1.08/0.96) | 53%/0.54/0.19 (opp 56%/0.86/0.15) | -82 | -169 (`-0.64`) | -183 |
| `arena:waffleopt` | 5-0-11 (151t) | 15%/0.79/1.76 (opp 9%/0.87/1.37) | 30%/0.79/1.68 (opp 12%/0.97/1.66) | -28 | -15 (`-0.37`) | -29 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.3`, `kl_coef=0.15`, `temp=0.45`, `s16_frac=0.18`, `eval_seed=35000`, `ei_open_ep=2`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.45`, `s16_frac=0.18`, `eval_seed=35000`, `ei_open_ep=2`, `ei_search_t=0.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v22` | rejected | 1651.2 (1654.8/1647.6) | 1725.6 | 1634.0 | 1190.9 | 37.5% |
