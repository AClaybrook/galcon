# Colab Telemetry — `gen6_v41` (PR_OPEN)

- **Updated:** `2026-12-06 01:41:22 UTC` | **Workers:** `12` | **Elapsed:** `0.72h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1708.4 ± 74.4** | #3/14 | 95-0-65 (59.4%) | 11.8 ms/t | wafflenn:3-17 waffleopt:8-12 waffle:17-3 counter:19-1 |
| `pure_26r_50k` | **1668.8 ± 73.8** | #3/14 | 90-0-70 (56.2%) | 11.9 ms/t | wafflenn:0-20 waffleopt:9-11 waffle:14-6 counter:18-2 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.0 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1183.7 ± 42.9** | #6/26 | 56-0-72 (43.8%) | 9.7 ms/t | wafflenn:1-15 waffleopt:5-11 waffle:11-5 hivemind:6-10 counter:12-4 |
| `search_26r_40k` | **1799.7 ± 76.3** | #3/14 | 105-0-55 (65.6%) | 41.1 ms/t | wafflenn:3-17 waffleopt:12-8 waffle:16-4 counter:20-0 |
| `search_26r_50k` | **1813.2 ± 76.8** | #3/14 | 106-0-54 (66.2%) | 40.4 ms/t | wafflenn:0-20 waffleopt:13-7 waffle:17-3 counter:19-1 |

### Wave `gen6_v41` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-38`, `wo t30=+23`), `midgame_passive=True` (`wn mid rdr/t=0.15`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=39.6/13.5`, `stagnation=0`
- **Auto-steer decisions:** healthy progression — keeping remote base dials unchanged

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 3-0-13 (137t) | 18%/0.74/0.61 (opp 21%/1.05/1.03) | 53%/0.56/0.15 (opp 46%/0.82/0.46) | -69 | -38 (`-0.33`) | -41 |
| `arena:waffleopt` | 7-0-9 (160t) | 16%/0.81/1.46 (opp 11%/0.82/1.66) | 23%/0.77/1.78 (opp 7%/1.03/2.72) | -37 | -6 (`-0.07`) | -68 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v40` | rejected | 1665.2 (1691.7/1638.6) | 1793.4 | 1611.7 | 1228.8 | 53.6% |
| `v41` | PR_OPEN | 1688.6 (1708.4/1668.8) | 1806.5 | 1634.0 | 1183.7 | 56.8% |
