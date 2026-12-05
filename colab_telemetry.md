# Colab Telemetry — `gen6_v35` (WORK_UP)

- **Updated:** `2026-12-05 23:22:38 UTC` | **Workers:** `32` | **Elapsed:** `0.42h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1692.9 ± 74.2** | #3/14 | 93-0-67 (58.1%) | 4.6 ms/t | wafflenn:1-19 waffleopt:7-13 waffle:17-3 counter:19-1 |
| `pure_26r_50k` | **1675.6 ± 73.8** | #3/14 | 91-0-69 (56.9%) | 4.5 ms/t | wafflenn:1-19 waffleopt:9-11 waffle:10-10 counter:17-3 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 2.2 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1205.5 ± 43.0** | #6/26 | 59-0-69 (46.1%) | 3.5 ms/t | wafflenn:2-14 waffleopt:7-9 waffle:11-5 hivemind:8-8 counter:12-4 |
| `search_26r_40k` | **1736.5 ± 74.9** | #3/14 | 98-0-62 (61.3%) | 16.7 ms/t | wafflenn:3-17 waffleopt:9-11 waffle:14-6 counter:20-0 |
| `search_26r_50k` | **1764.0 ± 75.6** | #3/14 | 101-0-59 (63.1%) | 16.4 ms/t | wafflenn:0-20 waffleopt:12-8 waffle:16-4 counter:19-1 |

### Wave `gen6_v35` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-93`, `wo t30=-4`), `midgame_passive=True` (`wn mid rdr/t=0.15`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=17.3/27.5`, `stagnation=0`
- **Auto-steer decisions:** post_promotion_cooldown: decayed temperature 0.64->0.61

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (134t) | 19%/0.73/0.57 (opp 22%/1.10/1.12) | 51%/0.57/0.15 (opp 43%/1.01/0.44) | -69 | -93 (`-0.60`) | -113 |
| `arena:waffleopt` | 5-0-11 (164t) | 18%/0.78/1.43 (opp 12%/0.78/1.39) | 28%/0.55/0.87 (opp 4%/1.02/1.98) | -37 | -20 (`-0.10`) | -83 |

**Active dials used this wave:** `lr=1.81e-05`, `open_lr_scale=0.35`, `kl_coef=0.2`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`
**Steered dials for next wave:** `lr=1.81e-05`, `open_lr_scale=0.35`, `kl_coef=0.2`, `temp=0.61`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v30` | PR_OPEN | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 58.3% |
| `v31` | rejected | 1641.7 (1668.4/1615.0) | 1744.8 | 1634.0 | 1190.8 | 49.0% |
| `v32` | rejected | 1673.8 (1701.3/1646.4) | 1788.0 | 1623.3 | 1183.8 | 54.2% |
| `v33` | noop_skip | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 54.2% |
| `v34` | rejected | 1655.4 (1699.6/1611.3) | 1777.7 | 1634.0 | 1244.5 | 51.0% |
| `v35` | WORK_UP | 1684.2 (1692.9/1675.6) | 1750.2 | 1634.0 | 1205.5 | 45.8% |
