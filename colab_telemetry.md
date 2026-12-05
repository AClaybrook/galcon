# Colab Telemetry — `gen6_v26` (noop_skipped)

- **Updated:** `2026-12-05 16:56:38 UTC` | **Workers:** `12` | **Elapsed:** `1.60h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1708.5 ± 74.4** | #3/14 | 95-0-65 (59.4%) | 11.6 ms/t | wafflenn:3-17 waffleopt:10-10 waffle:15-5 counter:20-0 |
| `pure_26r_50k` | **1629.3 ± 73.3** | #4/14 | 85-0-75 (53.1%) | 11.3 ms/t | wafflenn:0-20 waffleopt:9-11 waffle:14-6 counter:17-3 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.1 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1168.4 ± 42.9** | #6/26 | 54-0-74 (42.2%) | 9.6 ms/t | wafflenn:1-15 waffleopt:7-9 waffle:11-5 hivemind:6-10 counter:10-6 |
| `search_26r_40k` | **1754.5 ± 75.3** | #3/14 | 100-0-60 (62.5%) | 38.3 ms/t | wafflenn:1-19 waffleopt:12-8 waffle:14-6 counter:19-1 |
| `search_26r_50k` | **1731.0 ± 74.8** | #3/14 | 98-0-62 (61.3%) | 38.2 ms/t | wafflenn:0-20 waffleopt:10-10 waffle:15-5 counter:18-2 |

### Wave `gen6_v26` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-88`, `wo t30=+26`), `midgame_passive=True` (`wn mid rdr/t=0.09`), `eval_overfit=False`, `s16_dip=True`, `seed_gap(pure/search)=79.2/23.5`, `stagnation=3`
- **Auto-steer decisions:** s16_dip (1168.4 < 1180): raised ppo.s16_frac=0.24 ; stagnation (3 flat waves): nudged temperature=0.68 + ensured EI active

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 3-0-13 (121t) | 21%/0.70/0.75 (opp 22%/1.07/0.96) | 50%/0.63/0.09 (opp 40%/1.04/0.46) | -66 | -88 (`-0.30`) | -42 |
| `arena:waffleopt` | 7-0-9 (171t) | 14%/0.82/1.57 (opp 9%/0.80/1.22) | 27%/0.69/1.14 (opp 7%/1.03/2.15) | -37 | -5 (`-0.08`) | +6 |

**Active dials used this wave:** `lr=2.5e-05`, `open_lr_scale=0.35`, `kl_coef=0.1`, `temp=0.63`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=2.5e-05`, `open_lr_scale=0.35`, `kl_coef=0.1`, `temp=0.68`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v22` | rejected | 1647.7 (1661.1/1634.3) | 1770.8 | 1634.0 | 1177.1 | 40.6% |
| `v23` | PR_OPEN | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
| `v24` | noop_skip | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
| `v25` | noop_skip | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
| `v26` | noop_skip | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
