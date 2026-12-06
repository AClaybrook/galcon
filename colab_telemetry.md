# Colab Telemetry — `gen6_v48` (rejected)

- **Updated:** `2026-12-06 04:02:56 UTC` | **Workers:** `12` | **Elapsed:** `3.08h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1676.9 ± 73.9** | #3/14 | 91-0-69 (56.9%) | 11.7 ms/t | wafflenn:1-19 waffleopt:9-11 waffle:13-7 counter:18-2 |
| `pure_26r_50k` | **1612.3 ± 73.1** | #4/14 | 83-0-77 (51.9%) | 11.4 ms/t | wafflenn:1-19 waffleopt:6-14 waffle:11-9 counter:16-4 |
| `pure_26nr_40k` | **1616.8 ± 72.7** | #5/14 | 69-0-71 (49.3%) | 7.1 ms/t | wafflenn:0-20 waffleopt:14-6 waffle:10-10 counter:15-5 |
| `pure_16r_40k` | **1190.6 ± 42.9** | #6/26 | 57-0-71 (44.5%) | 9.8 ms/t | wafflenn:2-14 waffleopt:8-8 waffle:13-3 hivemind:6-10 counter:7-9 |
| `search_26r_40k` | **1754.7 ± 75.3** | #3/14 | 100-0-60 (62.5%) | 40.7 ms/t | wafflenn:2-18 waffleopt:11-9 waffle:15-5 counter:20-0 |
| `search_26r_50k` | **1825.8 ± 77.2** | #3/14 | 107-0-53 (66.9%) | 40.4 ms/t | wafflenn:0-20 waffleopt:14-6 waffle:15-5 counter:20-0 |

### Wave `gen6_v48` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-81`, `wo t30=+16`), `midgame_passive=True` (`wn mid rdr/t=0.14`), `eval_overfit=True`, `s16_dip=False`, `seed_gap(pure/search)=64.6/71.1`, `stagnation=4`
- **Auto-steer decisions:** eval_overfit (greedy 45.8%->51.0% while pure 1679.1->1644.6): kl_coef=0.35, lr=1.04e-05 ; dynamic_opponents (wn=5%, wopt=38%, waf=60%): waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind ; stagnation (4 flat waves): temperature already at cap 0.64

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (139t) | 18%/0.73/0.63 (opp 18%/1.05/1.05) | 50%/0.60/0.14 (opp 43%/0.94/0.52) | -63 | -81 (`-0.52`) | -121 |
| `arena:waffleopt` | 7-0-9 (172t) | 17%/0.76/1.02 (opp 11%/0.81/1.60) | 41%/0.52/0.55 (opp 10%/1.03/2.07) | -25 | -48 (`-0.04`) | +12 |

**Active dials used this wave:** `lr=1.22e-05`, `open_lr_scale=0.35`, `kl_coef=0.3`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind,wafflenn,wafflenn`
**Steered dials for next wave:** `lr=1.04e-05`, `open_lr_scale=0.35`, `kl_coef=0.35`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind`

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
| `v47` | rejected | 1662.6 (1674.3/1650.9) | 1789.3 | 1636.3 | 1161.5 | 57.3% |
| `v48` | rejected | 1644.6 (1676.9/1612.3) | 1790.2 | 1616.8 | 1190.6 | 51.0% |
