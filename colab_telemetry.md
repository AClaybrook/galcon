# Colab Telemetry — `gen6_v47` (rejected)

- **Updated:** `2026-12-06 03:36:57 UTC` | **Workers:** `12` | **Elapsed:** `2.65h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1674.3 ± 73.7** | #3/14 | 91-0-69 (56.9%) | 12.0 ms/t | wafflenn:5-15 waffleopt:9-11 waffle:13-7 counter:16-4 |
| `pure_26r_50k` | **1650.9 ± 73.5** | #4/14 | 88-0-72 (55.0%) | 11.9 ms/t | wafflenn:0-20 waffleopt:8-12 waffle:12-8 counter:18-2 |
| `pure_26nr_40k` | **1636.3 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.4 ms/t | wafflenn:0-20 waffleopt:13-7 waffle:12-8 counter:18-2 |
| `pure_16r_40k` | **1161.5 ± 42.9** | #6/26 | 53-0-75 (41.4%) | 9.9 ms/t | wafflenn:1-15 waffleopt:8-8 waffle:10-6 hivemind:5-11 counter:9-7 |
| `search_26r_40k` | **1798.3 ± 76.2** | #3/14 | 105-0-55 (65.6%) | 40.9 ms/t | wafflenn:3-17 waffleopt:11-9 waffle:16-4 counter:19-1 |
| `search_26r_50k` | **1780.3 ± 76.0** | #3/14 | 103-0-57 (64.4%) | 39.9 ms/t | wafflenn:0-20 waffleopt:14-6 waffle:14-6 counter:19-1 |

### Wave `gen6_v47` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-49`, `wo t30=-26`), `midgame_passive=True` (`wn mid rdr/t=0.12`), `eval_overfit=False`, `s16_dip=True`, `seed_gap(pure/search)=23.4/18.0`, `stagnation=3`
- **Auto-steer decisions:** s16_dip (1161.5 < 1180): raised ppo.s16_frac=0.28, ei.s16_frac=0.25 ; dynamic_opponents (wn=12%, wopt=42%, waf=62%): waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind,wafflenn,wafflenn ; stagnation (3 flat waves): nudged temperature=0.64

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 5-0-11 (142t) | 19%/0.72/0.65 (opp 16%/1.16/1.33) | 60%/0.46/0.12 (opp 49%/0.74/0.69) | -85 | -49 (`-0.31`) | -2 |
| `arena:waffleopt` | 7-0-9 (171t) | 17%/0.78/1.15 (opp 11%/0.81/1.75) | 29%/0.70/0.92 (opp 8%/1.07/2.78) | -25 | -26 (`-0.10`) | -12 |

**Active dials used this wave:** `lr=1.22e-05`, `open_lr_scale=0.35`, `kl_coef=0.3`, `temp=0.61`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind`
**Steered dials for next wave:** `lr=1.22e-05`, `open_lr_scale=0.35`, `kl_coef=0.3`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind,wafflenn,wafflenn`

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
