# Colab Telemetry — `gen6_v33` (noop_skipped)

- **Updated:** `2026-12-05 23:15:26 UTC` | **Workers:** `32` | **Elapsed:** `0.30h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1718.4 ± 74.6** | #3/14 | 96-0-64 (60.0%) | 4.6 ms/t | wafflenn:0-20 waffleopt:10-10 waffle:16-4 counter:20-0 |
| `pure_26r_50k` | **1645.3 ± 73.4** | #4/14 | 87-0-73 (54.4%) | 4.4 ms/t | wafflenn:1-19 waffleopt:6-14 waffle:10-10 counter:17-3 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 2.3 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1175.6 ± 42.9** | #6/26 | 55-0-73 (43.0%) | 3.5 ms/t | wafflenn:1-15 waffleopt:7-9 waffle:10-6 hivemind:7-9 counter:10-6 |
| `search_26r_40k` | **1818.4 ± 76.7** | #3/14 | 107-0-53 (66.9%) | 16.5 ms/t | wafflenn:4-16 waffleopt:13-7 waffle:15-5 counter:20-0 |
| `search_26r_50k` | **1755.5 ± 75.4** | #3/14 | 100-0-60 (62.5%) | 16.2 ms/t | wafflenn:0-20 waffleopt:12-8 waffle:14-6 counter:19-1 |

### Wave `gen6_v33` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-110`, `wo t30=-4`), `midgame_passive=True` (`wn mid rdr/t=0.24`), `eval_overfit=False`, `s16_dip=True`, `seed_gap(pure/search)=73.1/62.9`, `stagnation=3`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-110, wo t30=-4): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0 ; s16_dip (1175.6 < 1180): raised ppo.s16_frac=0.28, ei.s16_frac=0.25 ; stagnation (3 flat waves): nudged temperature=0.64

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 0-0-16 (130t) | 19%/0.78/0.53 (opp 23%/1.10/0.96) | 44%/0.68/0.24 (opp 39%/1.08/1.23) | -61 | -110 (`-0.69`) | -92 |
| `arena:waffleopt` | 7-0-9 (165t) | 18%/0.78/1.37 (opp 12%/0.78/1.29) | 27%/0.65/1.36 (opp 9%/0.93/1.90) | -18 | -11 (`-0.04`) | -16 |

**Active dials used this wave:** `lr=1.81e-05`, `open_lr_scale=0.35`, `kl_coef=0.2`, `temp=0.61`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=1.81e-05`, `open_lr_scale=0.35`, `kl_coef=0.2`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v30` | PR_OPEN | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 58.3% |
| `v31` | rejected | 1641.7 (1668.4/1615.0) | 1744.8 | 1634.0 | 1190.8 | 49.0% |
| `v32` | rejected | 1673.8 (1701.3/1646.4) | 1788.0 | 1623.3 | 1183.8 | 54.2% |
| `v33` | noop_skip | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 54.2% |
