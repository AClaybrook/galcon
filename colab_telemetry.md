# Colab Telemetry — `gen6_v44` (PR_OPEN)

- **Updated:** `2026-12-06 02:43:12 UTC` | **Workers:** `12` | **Elapsed:** `1.75h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1683.2 ± 73.9** | #3/14 | 92-0-68 (57.5%) | 11.6 ms/t | wafflenn:3-17 waffleopt:9-11 waffle:15-5 counter:16-4 |
| `pure_26r_50k` | **1674.9 ± 73.8** | #3/14 | 91-0-69 (56.9%) | 11.4 ms/t | wafflenn:0-20 waffleopt:7-13 waffle:14-6 counter:19-1 |
| `pure_26nr_40k` | **1636.3 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.1 ms/t | wafflenn:0-20 waffleopt:13-7 waffle:12-8 counter:18-2 |
| `pure_16r_40k` | **1214.0 ± 43.1** | #6/26 | 60-0-68 (46.9%) | 9.7 ms/t | wafflenn:1-15 waffleopt:8-8 waffle:13-3 hivemind:6-10 counter:11-5 |
| `search_26r_40k` | **1830.1 ± 77.1** | #3/14 | 108-0-52 (67.5%) | 40.3 ms/t | wafflenn:3-17 waffleopt:12-8 waffle:17-3 counter:19-1 |
| `search_26r_50k` | **1814.0 ± 76.9** | #3/14 | 106-0-54 (66.2%) | 40.2 ms/t | wafflenn:0-20 waffleopt:15-5 waffle:17-3 counter:19-1 |

### Wave `gen6_v44` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-65`, `wo t30=-14`), `midgame_passive=True` (`wn mid rdr/t=0.14`), `eval_overfit=True`, `s16_dip=False`, `seed_gap(pure/search)=8.3/16.1`, `stagnation=0`
- **Auto-steer decisions:** eval_overfit (greedy 46.9%->55.2% while pure 1696.8->1679.1): kl_coef=0.2, lr=1.70e-05

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 3-0-13 (153t) | 18%/0.73/0.64 (opp 17%/1.16/1.25) | 55%/0.54/0.14 (opp 45%/0.93/0.57) | -83 | -65 (`-0.37`) | -60 |
| `arena:waffleopt` | 7-0-9 (162t) | 17%/0.77/1.09 (opp 12%/0.81/1.72) | 38%/0.63/1.01 (opp 9%/1.07/2.86) | -25 | -24 (`-0.14`) | -52 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=1.7e-05`, `open_lr_scale=0.35`, `kl_coef=0.2`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v40` | rejected | 1665.2 (1691.7/1638.6) | 1793.4 | 1611.7 | 1228.8 | 53.6% |
| `v41` | PR_OPEN | 1688.6 (1708.4/1668.8) | 1806.5 | 1634.0 | 1183.7 | 56.8% |
| `v42` | rejected | 1688.7 (1692.4/1685.0) | 1801.6 | 1634.0 | 1228.8 | 58.3% |
| `v43` | WORK_UP | 1696.8 (1708.7/1685.0) | 1779.8 | 1634.0 | 1207.1 | 53.1% |
| `v44` | PR_OPEN | 1679.1 (1683.2/1674.9) | 1822.0 | 1636.3 | 1214.0 | 55.2% |
