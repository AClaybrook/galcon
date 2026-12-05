# Colab Telemetry — `gen6_v31` (noop_skipped)

- **Updated:** `2026-12-05 18:26:25 UTC` | **Workers:** `12` | **Elapsed:** `3.10h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1661.1 ± 73.7** | #4/14 | 89-0-71 (55.6%) | 11.5 ms/t | wafflenn:2-18 waffleopt:4-16 waffle:16-4 counter:19-1 |
| `pure_26r_50k` | **1673.0 ± 73.8** | #3/14 | 91-0-69 (56.9%) | 11.2 ms/t | wafflenn:0-20 waffleopt:10-10 waffle:13-7 counter:17-3 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.0 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1168.6 ± 42.9** | #6/26 | 54-0-74 (42.2%) | 9.5 ms/t | wafflenn:2-14 waffleopt:6-10 waffle:11-5 hivemind:6-10 counter:10-6 |
| `search_26r_40k` | **1760.4 ± 75.4** | #3/14 | 101-0-59 (63.1%) | 39.4 ms/t | wafflenn:3-17 waffleopt:13-7 waffle:14-6 counter:20-0 |
| `search_26r_50k` | **1822.6 ± 77.1** | #3/14 | 107-0-53 (66.9%) | 38.2 ms/t | wafflenn:0-20 waffleopt:14-6 waffle:18-2 counter:19-1 |

### Wave `gen6_v31` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-85`, `wo t30=-1`), `midgame_passive=True` (`wn mid rdr/t=0.11`), `eval_overfit=False`, `s16_dip=True`, `seed_gap(pure/search)=11.9/62.2`, `stagnation=2`
- **Auto-steer decisions:** s16_dip (1168.6 < 1180): raised ppo.s16_frac=0.24 ; stagnation (2 flat waves): nudged temperature=0.68 + ensured EI active

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (124t) | 18%/0.79/0.68 (opp 18%/1.16/1.13) | 57%/0.56/0.11 (opp 44%/1.01/0.43) | -62 | -85 (`-0.43`) | -128 |
| `arena:waffleopt` | 3-0-13 (142t) | 16%/0.80/1.49 (opp 10%/0.82/1.41) | 35%/0.58/1.10 (opp 4%/1.08/2.40) | -28 | -95 (`-0.37`) | -120 |

**Active dials used this wave:** `lr=2.5e-05`, `open_lr_scale=0.35`, `kl_coef=0.1`, `temp=0.68`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v22` | rejected | 1647.7 (1661.1/1634.3) | 1770.8 | 1634.0 | 1177.1 | 40.6% |
| `v23` | PR_OPEN | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
| `v24` | noop_skip | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
| `v25` | noop_skip | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
| `v26` | noop_skip | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
| `v27` | noop_skip | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
| `v28` | noop_skip | 1668.9 (1708.5/1629.3) | 1742.8 | 1634.0 | 1168.4 | 42.7% |
| `v29` | PR_OPEN | 1667.0 (1661.1/1673.0) | 1791.5 | 1634.0 | 1168.6 | 49.0% |
| `v30` | noop_skip | 1667.0 (1661.1/1673.0) | 1791.5 | 1634.0 | 1168.6 | 49.0% |
| `v31` | noop_skip | 1667.0 (1661.1/1673.0) | 1791.5 | 1634.0 | 1168.6 | 49.0% |
