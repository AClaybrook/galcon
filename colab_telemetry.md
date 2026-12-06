# Colab Telemetry — `gen6_v40` (rejected)

- **Updated:** `2026-12-06 01:23:04 UTC` | **Workers:** `12` | **Elapsed:** `0.42h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1691.7 ± 74.1** | #3/14 | 93-0-67 (58.1%) | 11.7 ms/t | wafflenn:2-18 waffleopt:8-12 waffle:16-4 counter:18-2 |
| `pure_26r_50k` | **1638.6 ± 73.4** | #4/14 | 86-0-74 (53.8%) | 11.3 ms/t | wafflenn:0-20 waffleopt:8-12 waffle:11-9 counter:17-3 |
| `pure_26nr_40k` | **1611.7 ± 72.7** | #6/14 | 68-0-72 (48.6%) | 7.1 ms/t | wafflenn:1-19 waffleopt:14-6 waffle:10-10 counter:15-5 |
| `pure_16r_40k` | **1228.8 ± 43.2** | #5/26 | 62-0-66 (48.4%) | 9.4 ms/t | wafflenn:3-13 waffleopt:7-9 waffle:11-5 hivemind:7-9 counter:11-5 |
| `search_26r_40k` | **1782.0 ± 75.9** | #3/14 | 103-0-57 (64.4%) | 40.8 ms/t | wafflenn:3-17 waffleopt:10-10 waffle:16-4 counter:20-0 |
| `search_26r_50k` | **1804.8 ± 76.6** | #3/14 | 105-0-55 (65.6%) | 40.6 ms/t | wafflenn:0-20 waffleopt:13-7 waffle:16-4 counter:20-0 |

### Wave `gen6_v40` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-78`, `wo t30=+8`), `midgame_passive=True` (`wn mid rdr/t=0.15`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=53.1/22.8`, `stagnation=1`
- **Auto-steer decisions:** dynamic_opponents (wn=5%, wopt=40%, waf=68%): waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (126t) | 22%/0.72/0.64 (opp 23%/1.12/0.93) | 49%/0.62/0.15 (opp 55%/0.76/0.25) | -77 | -78 (`-0.39`) | -89 |
| `arena:waffleopt` | 7-0-9 (157t) | 17%/0.78/1.26 (opp 10%/0.82/1.57) | 30%/0.62/0.86 (opp 6%/1.05/3.66) | -18 | -40 (`-0.12`) | -62 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v40` | rejected | 1665.2 (1691.7/1638.6) | 1793.4 | 1611.7 | 1228.8 | 53.6% |
