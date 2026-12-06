# Colab Telemetry — `gen6_v46` (rejected)

- **Updated:** `2026-12-06 03:20:31 UTC` | **Workers:** `12` | **Elapsed:** `2.37h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1652.4 ± 73.5** | #4/14 | 88-0-72 (55.0%) | 12.0 ms/t | wafflenn:2-18 waffleopt:7-13 waffle:14-6 counter:16-4 |
| `pure_26r_50k` | **1625.6 ± 73.2** | #4/14 | 85-0-75 (53.1%) | 11.5 ms/t | wafflenn:2-18 waffleopt:9-11 waffle:11-9 counter:16-4 |
| `pure_26nr_40k` | **1636.3 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.4 ms/t | wafflenn:0-20 waffleopt:13-7 waffle:12-8 counter:18-2 |
| `pure_16r_40k` | **1214.1 ± 43.1** | #6/26 | 60-0-68 (46.9%) | 9.8 ms/t | wafflenn:3-13 waffleopt:11-5 waffle:12-4 hivemind:5-11 counter:8-8 |
| `search_26r_40k` | **1807.3 ± 76.3** | #3/14 | 106-0-54 (66.2%) | 41.8 ms/t | wafflenn:5-15 waffleopt:12-8 waffle:14-6 counter:20-0 |
| `search_26r_50k` | **1813.7 ± 76.8** | #3/14 | 106-0-54 (66.2%) | 41.8 ms/t | wafflenn:0-20 waffleopt:14-6 waffle:14-6 counter:20-0 |

### Wave `gen6_v46` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-28`, `wo t30=-0`), `midgame_passive=True` (`wn mid rdr/t=0.14`), `eval_overfit=True`, `s16_dip=False`, `seed_gap(pure/search)=26.8/6.4`, `stagnation=2`
- **Auto-steer decisions:** eval_overfit (greedy 55.2%->64.6% while pure 1679.1->1639.0): kl_coef=0.3, lr=1.22e-05 ; dynamic_opponents (wn=10%, wopt=40%, waf=62%): waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind ; stagnation (2 flat waves): nudged temperature=0.61

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (122t) | 18%/0.76/0.56 (opp 16%/1.21/1.11) | 52%/0.58/0.14 (opp 41%/1.03/0.44) | -70 | -28 (`-0.44`) | -45 |
| `arena:waffleopt` | 5-0-11 (164t) | 18%/0.78/1.08 (opp 10%/0.84/1.59) | 26%/0.66/0.81 (opp 9%/1.04/2.93) | -28 | -65 (`-0.23`) | -34 |

**Active dials used this wave:** `lr=1.44e-05`, `open_lr_scale=0.35`, `kl_coef=0.25`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=1.22e-05`, `open_lr_scale=0.35`, `kl_coef=0.3`, `temp=0.61`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v40` | rejected | 1665.2 (1691.7/1638.6) | 1793.4 | 1611.7 | 1228.8 | 53.6% |
| `v41` | PR_OPEN | 1688.6 (1708.4/1668.8) | 1806.5 | 1634.0 | 1183.7 | 56.8% |
| `v42` | rejected | 1688.7 (1692.4/1685.0) | 1801.6 | 1634.0 | 1228.8 | 58.3% |
| `v43` | WORK_UP | 1696.8 (1708.7/1685.0) | 1779.8 | 1634.0 | 1207.1 | 53.1% |
| `v44` | PR_OPEN | 1679.1 (1683.2/1674.9) | 1822.0 | 1636.3 | 1214.0 | 55.2% |
| `v45` | rejected | 1648.2 (1653.5/1643.0) | 1784.2 | 1636.3 | 1214.0 | 59.4% |
| `v46` | rejected | 1639.0 (1652.4/1625.6) | 1810.5 | 1636.3 | 1214.1 | 64.6% |
