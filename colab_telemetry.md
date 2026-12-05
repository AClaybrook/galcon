# Colab Telemetry — `gen6_v38` (rejected)

- **Updated:** `2026-12-05 23:36:11 UTC` | **Workers:** `32` | **Elapsed:** `0.64h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1709.7 ± 74.4** | #3/14 | 95-0-65 (59.4%) | 4.5 ms/t | wafflenn:1-19 waffleopt:9-11 waffle:15-5 counter:20-0 |
| `pure_26r_50k` | **1623.2 ± 73.1** | #4/14 | 85-0-75 (53.1%) | 4.5 ms/t | wafflenn:0-20 waffleopt:9-11 waffle:13-7 counter:14-6 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 2.2 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1200.5 ± 43.1** | #6/26 | 58-0-70 (45.3%) | 3.5 ms/t | wafflenn:2-14 waffleopt:8-8 waffle:11-5 hivemind:3-13 counter:11-5 |
| `search_26r_40k` | **1798.3 ± 76.2** | #3/14 | 105-0-55 (65.6%) | 16.6 ms/t | wafflenn:4-16 waffleopt:11-9 waffle:16-4 counter:19-1 |
| `search_26r_50k` | **1792.6 ± 76.2** | #3/14 | 104-0-56 (65.0%) | 16.2 ms/t | wafflenn:2-18 waffleopt:10-10 waffle:16-4 counter:19-1 |

### Wave `gen6_v38` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-87`, `wo t30=+11`), `midgame_passive=True` (`wn mid rdr/t=0.13`), `eval_overfit=True`, `s16_dip=False`, `seed_gap(pure/search)=86.5/5.7`, `stagnation=3`
- **Auto-steer decisions:** eval_overfit (greedy 49.0%->53.1% while pure 1684.2->1666.5): kl_coef=0.3, lr=1.31e-05 ; stagnation (3 flat waves): temperature already at cap 0.64

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (123t) | 19%/0.72/0.59 (opp 22%/1.07/1.09) | 53%/0.57/0.13 (opp 41%/1.06/0.35) | -72 | -87 (`-0.46`) | -147 |
| `arena:waffleopt` | 7-0-9 (155t) | 16%/0.76/1.06 (opp 11%/0.83/1.60) | 35%/0.54/0.80 (opp 8%/1.02/2.87) | -28 | -7 (`-0.27`) | -50 |

**Active dials used this wave:** `lr=1.54e-05`, `open_lr_scale=0.35`, `kl_coef=0.25`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=1.31e-05`, `open_lr_scale=0.35`, `kl_coef=0.3`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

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
| `v38` | rejected | 1666.5 (1709.7/1623.2) | 1795.4 | 1634.0 | 1200.5 | 53.1% |
