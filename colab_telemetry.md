# Colab Telemetry — `gen6_v36` (rejected)

- **Updated:** `2026-12-05 23:28:04 UTC` | **Workers:** `32` | **Elapsed:** `0.51h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1690.7 ± 74.0** | #3/14 | 93-0-67 (58.1%) | 4.6 ms/t | wafflenn:3-17 waffleopt:7-13 waffle:15-5 counter:18-2 |
| `pure_26r_50k` | **1666.7 ± 73.7** | #4/14 | 90-0-70 (56.2%) | 4.4 ms/t | wafflenn:0-20 waffleopt:8-12 waffle:10-10 counter:15-5 |
| `pure_26nr_40k` | **1623.2 ± 72.7** | #5/14 | 70-0-70 (50.0%) | 2.2 ms/t | wafflenn:2-18 waffleopt:13-7 waffle:10-10 counter:16-4 |
| `pure_16r_40k` | **1214.8 ± 43.2** | #6/26 | 60-0-68 (46.9%) | 3.4 ms/t | wafflenn:2-14 waffleopt:7-9 waffle:13-3 hivemind:5-11 counter:13-3 |
| `search_26r_40k` | **1790.5 ± 76.0** | #3/14 | 104-0-56 (65.0%) | 16.5 ms/t | wafflenn:4-16 waffleopt:10-10 waffle:16-4 counter:20-0 |
| `search_26r_50k` | **1793.8 ± 76.4** | #3/14 | 104-0-56 (65.0%) | 15.9 ms/t | wafflenn:0-20 waffleopt:12-8 waffle:18-2 counter:18-2 |

### Wave `gen6_v36` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-170`, `wo t30=-6`), `midgame_passive=True` (`wn mid rdr/t=0.16`), `eval_overfit=True`, `s16_dip=False`, `seed_gap(pure/search)=24.0/3.3`, `stagnation=1`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-170, wo t30=-6): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0 ; eval_overfit (greedy 46.9%->54.2% while pure 1684.2->1678.7): kl_coef=0.25, lr=1.54e-05 ; dynamic_opponents (wn=8%, wopt=38%, waf=62%): waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind,wafflenn

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 3-0-13 (134t) | 23%/0.72/0.61 (opp 23%/1.08/0.92) | 40%/0.69/0.16 (opp 38%/1.05/0.84) | -57 | -170 (`-0.44`) | +1 |
| `arena:waffleopt` | 5-0-11 (160t) | 18%/0.78/1.57 (opp 12%/0.78/1.40) | 36%/0.58/0.53 (opp 7%/1.07/2.58) | -28 | -17 (`-0.04`) | -38 |

**Active dials used this wave:** `lr=1.81e-05`, `open_lr_scale=0.35`, `kl_coef=0.2`, `temp=0.61`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=1.54e-05`, `open_lr_scale=0.35`, `kl_coef=0.25`, `temp=0.61`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,waffle,sparkyn,counter,hivemind,wafflenn`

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
