# Colab Telemetry — `gen6_v37` (rejected)

- **Updated:** `2026-12-05 23:31:04 UTC` | **Workers:** `32` | **Elapsed:** `0.56h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1701.4 ± 74.3** | #3/14 | 94-0-66 (58.8%) | 4.5 ms/t | wafflenn:2-18 waffleopt:5-15 waffle:17-3 counter:20-0 |
| `pure_26r_50k` | **1666.9 ± 73.7** | #4/14 | 90-0-70 (56.2%) | 4.5 ms/t | wafflenn:1-19 waffleopt:9-11 waffle:12-8 counter:17-3 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 2.1 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1154.7 ± 42.9** | #7/26 | 52-0-76 (40.6%) | 3.5 ms/t | wafflenn:2-14 waffleopt:5-11 waffle:9-7 hivemind:4-12 counter:10-6 |
| `search_26r_40k` | **1770.9 ± 75.6** | #3/14 | 102-0-58 (63.7%) | 16.9 ms/t | wafflenn:4-16 waffleopt:10-10 waffle:16-4 counter:19-1 |
| `search_26r_50k` | **1763.2 ± 75.6** | #3/14 | 101-0-59 (63.1%) | 16.2 ms/t | wafflenn:0-20 waffleopt:13-7 waffle:16-4 counter:18-2 |

### Wave `gen6_v37` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-77`, `wo t30=+16`), `midgame_passive=True` (`wn mid rdr/t=0.12`), `eval_overfit=False`, `s16_dip=True`, `seed_gap(pure/search)=34.5/7.7`, `stagnation=2`
- **Auto-steer decisions:** s16_dip (1154.7 < 1180): raised ppo.s16_frac=0.28, ei.s16_frac=0.25 ; dynamic_opponents (wn=8%, wopt=35%, waf=72%): waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn ; stagnation (2 flat waves): nudged temperature=0.64

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (135t) | 20%/0.73/0.56 (opp 20%/1.18/1.00) | 52%/0.55/0.12 (opp 43%/0.93/0.54) | -69 | -77 (`-0.50`) | -74 |
| `arena:waffleopt` | 4-0-12 (178t) | 17%/0.77/1.37 (opp 10%/0.80/1.45) | 33%/0.56/0.94 (opp 5%/1.02/1.61) | -28 | -39 (`-0.10`) | -44 |

**Active dials used this wave:** `lr=1.54e-05`, `open_lr_scale=0.35`, `kl_coef=0.25`, `temp=0.61`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=1.54e-05`, `open_lr_scale=0.35`, `kl_coef=0.25`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v30` | PR_OPEN | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 58.3% |
| `v31` | rejected | 1641.7 (1668.4/1615.0) | 1744.8 | 1634.0 | 1190.8 | 49.0% |
| `v32` | rejected | 1673.8 (1701.3/1646.4) | 1788.0 | 1623.3 | 1183.8 | 54.2% |
| `v33` | noop_skip | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 54.2% |
| `v34` | rejected | 1655.4 (1699.6/1611.3) | 1777.7 | 1634.0 | 1244.5 | 51.0% |
| `v35` | WORK_UP | 1684.2 (1692.9/1675.6) | 1750.2 | 1634.0 | 1205.5 | 45.8% |
| `v36` | rejected | 1678.7 (1690.7/1666.7) | 1792.2 | 1623.2 | 1214.8 | 54.2% |
| `v37` | rejected | 1684.2 (1701.4/1666.9) | 1767.1 | 1634.0 | 1154.7 | 65.6% |
