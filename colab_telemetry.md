# Colab Telemetry — `gen6_v32` (rejected)

- **Updated:** `2026-12-05 23:13:55 UTC` | **Workers:** `32` | **Elapsed:** `0.27h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1701.3 ± 74.3** | #3/14 | 94-0-66 (58.8%) | 4.6 ms/t | wafflenn:1-19 waffleopt:9-11 waffle:16-4 counter:19-1 |
| `pure_26r_50k` | **1646.4 ± 73.4** | #4/14 | 88-0-72 (55.0%) | 4.5 ms/t | wafflenn:0-20 waffleopt:9-11 waffle:11-9 counter:18-2 |
| `pure_26nr_40k` | **1623.3 ± 72.7** | #5/14 | 70-0-70 (50.0%) | 2.2 ms/t | wafflenn:1-19 waffleopt:15-5 waffle:11-9 counter:16-4 |
| `pure_16r_40k` | **1183.8 ± 42.9** | #6/26 | 56-0-72 (43.8%) | 3.6 ms/t | wafflenn:2-14 waffleopt:8-8 waffle:11-5 hivemind:5-11 counter:11-5 |
| `search_26r_40k` | **1850.2 ± 77.6** | #3/14 | 110-0-50 (68.8%) | 16.8 ms/t | wafflenn:4-16 waffleopt:16-4 waffle:17-3 counter:20-0 |
| `search_26r_50k` | **1725.8 ± 74.7** | #3/14 | 97-0-63 (60.6%) | 16.1 ms/t | wafflenn:1-19 waffleopt:11-9 waffle:16-4 counter:19-1 |

### Wave `gen6_v32` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-79`, `wo t30=+14`), `midgame_passive=True` (`wn mid rdr/t=0.19`), `eval_overfit=True`, `s16_dip=False`, `seed_gap(pure/search)=54.9/124.4`, `stagnation=2`
- **Auto-steer decisions:** eval_overfit (greedy 49.0%->54.2% while pure 1681.8->1673.8): kl_coef=0.2, lr=1.81e-05 ; stagnation (2 flat waves): nudged temperature=0.61

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (130t) | 20%/0.75/0.70 (opp 21%/1.15/0.98) | 49%/0.58/0.19 (opp 48%/0.82/0.44) | -65 | -79 (`-0.37`) | -76 |
| `arena:waffleopt` | 6-0-10 (191t) | 16%/0.80/1.22 (opp 10%/0.81/1.59) | 30%/0.59/0.60 (opp 6%/1.04/2.04) | -37 | -28 (`-0.12`) | -20 |

**Active dials used this wave:** `lr=2.13e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=1.81e-05`, `open_lr_scale=0.35`, `kl_coef=0.2`, `temp=0.61`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v30` | PR_OPEN | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 58.3% |
| `v31` | rejected | 1641.7 (1668.4/1615.0) | 1744.8 | 1634.0 | 1190.8 | 49.0% |
| `v32` | rejected | 1673.8 (1701.3/1646.4) | 1788.0 | 1623.3 | 1183.8 | 54.2% |
