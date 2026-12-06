# Colab Telemetry — `gen6_v45` (rejected)

- **Updated:** `2026-12-06 02:57:53 UTC` | **Workers:** `12` | **Elapsed:** `2.00h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1653.5 ± 73.6** | #4/14 | 88-0-72 (55.0%) | 11.8 ms/t | wafflenn:2-18 waffleopt:8-12 waffle:12-8 counter:16-4 |
| `pure_26r_50k` | **1643.0 ± 73.4** | #4/14 | 87-0-73 (54.4%) | 11.6 ms/t | wafflenn:0-20 waffleopt:6-14 waffle:13-7 counter:18-2 |
| `pure_26nr_40k` | **1636.3 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.2 ms/t | wafflenn:0-20 waffleopt:13-7 waffle:12-8 counter:18-2 |
| `pure_16r_40k` | **1214.0 ± 43.1** | #6/26 | 60-0-68 (46.9%) | 9.5 ms/t | wafflenn:1-15 waffleopt:8-8 waffle:13-3 hivemind:6-10 counter:10-6 |
| `search_26r_40k` | **1779.8 ± 75.8** | #3/14 | 103-0-57 (64.4%) | 41.0 ms/t | wafflenn:3-17 waffleopt:12-8 waffle:15-5 counter:19-1 |
| `search_26r_50k` | **1788.6 ± 76.2** | #3/14 | 104-0-56 (65.0%) | 41.6 ms/t | wafflenn:0-20 waffleopt:14-6 waffle:16-4 counter:19-1 |

### Wave `gen6_v45` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-102`, `wo t30=-14`), `midgame_passive=True` (`wn mid rdr/t=0.15`), `eval_overfit=True`, `s16_dip=False`, `seed_gap(pure/search)=10.5/8.8`, `stagnation=1`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-102, wo t30=-14): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0 ; eval_overfit (greedy 53.6%->59.4% while pure 1679.1->1648.2): kl_coef=0.25, lr=1.44e-05 ; dynamic_opponents (wn=5%, wopt=35%, waf=62%): waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind,wafflenn

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (134t) | 21%/0.73/0.59 (opp 18%/1.11/1.23) | 50%/0.59/0.15 (opp 41%/1.00/0.45) | -74 | -102 (`-0.41`) | -57 |
| `arena:waffleopt` | 6-0-10 (173t) | 17%/0.78/1.15 (opp 12%/0.80/1.55) | 39%/0.57/0.52 (opp 5%/1.05/2.28) | -28 | -33 (`-0.11`) | +6 |

**Active dials used this wave:** `lr=1.7e-05`, `open_lr_scale=0.35`, `kl_coef=0.2`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=1.44e-05`, `open_lr_scale=0.35`, `kl_coef=0.25`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v40` | rejected | 1665.2 (1691.7/1638.6) | 1793.4 | 1611.7 | 1228.8 | 53.6% |
| `v41` | PR_OPEN | 1688.6 (1708.4/1668.8) | 1806.5 | 1634.0 | 1183.7 | 56.8% |
| `v42` | rejected | 1688.7 (1692.4/1685.0) | 1801.6 | 1634.0 | 1228.8 | 58.3% |
| `v43` | WORK_UP | 1696.8 (1708.7/1685.0) | 1779.8 | 1634.0 | 1207.1 | 53.1% |
| `v44` | PR_OPEN | 1679.1 (1683.2/1674.9) | 1822.0 | 1636.3 | 1214.0 | 55.2% |
| `v45` | rejected | 1648.2 (1653.5/1643.0) | 1784.2 | 1636.3 | 1214.0 | 59.4% |
