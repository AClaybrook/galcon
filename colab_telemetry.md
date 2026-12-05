# Colab Telemetry — `gen6_v31` (rejected)

- **Updated:** `2026-12-05 23:06:24 UTC` | **Workers:** `32` | **Elapsed:** `0.15h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1668.4 ± 73.8** | #3/14 | 90-0-70 (56.2%) | 4.6 ms/t | wafflenn:2-18 waffleopt:5-15 waffle:16-4 counter:18-2 |
| `pure_26r_50k` | **1615.0 ± 73.2** | #4/14 | 83-0-77 (51.9%) | 4.4 ms/t | wafflenn:0-20 waffleopt:9-11 waffle:10-10 counter:16-4 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 2.2 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1190.8 ± 42.9** | #6/26 | 57-0-71 (44.5%) | 3.5 ms/t | wafflenn:2-14 waffleopt:9-7 waffle:10-6 hivemind:6-10 counter:10-6 |
| `search_26r_40k` | **1763.3 ± 75.5** | #3/14 | 101-0-59 (63.1%) | 16.7 ms/t | wafflenn:2-18 waffleopt:12-8 waffle:14-6 counter:19-1 |
| `search_26r_50k` | **1726.4 ± 74.8** | #3/14 | 97-0-63 (60.6%) | 16.2 ms/t | wafflenn:0-20 waffleopt:12-8 waffle:16-4 counter:16-4 |

### Wave `gen6_v31` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-162`, `wo t30=-3`), `midgame_passive=True` (`wn mid rdr/t=0.13`), `eval_overfit=True`, `s16_dip=False`, `seed_gap(pure/search)=53.4/36.9`, `stagnation=1`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-162, wo t30=-3): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0 ; eval_overfit (greedy 44.8%->49.0% while pure 1681.8->1641.7): kl_coef=0.15, lr=2.13e-05

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (111t) | 24%/0.73/0.46 (opp 23%/1.07/0.69) | 58%/0.48/0.13 (opp 55%/0.79/0.41) | -56 | -162 (`-0.60`) | -50 |
| `arena:waffleopt` | 4-0-12 (158t) | 16%/0.80/1.25 (opp 12%/0.80/1.55) | 31%/0.61/0.40 (opp 2%/1.12/3.71) | -37 | -9 (`-0.26`) | -64 |

**Active dials used this wave:** `lr=2.5e-05`, `open_lr_scale=0.35`, `kl_coef=0.1`, `temp=0.58`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=2.13e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v30` | PR_OPEN | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 58.3% |
| `v31` | rejected | 1641.7 (1668.4/1615.0) | 1744.8 | 1634.0 | 1190.8 | 49.0% |
