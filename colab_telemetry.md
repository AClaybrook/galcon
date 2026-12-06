# Colab Telemetry — `gen6_v42` (rejected)

- **Updated:** `2026-12-06 02:00:05 UTC` | **Workers:** `12` | **Elapsed:** `1.03h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1692.4 ± 74.1** | #3/14 | 93-0-67 (58.1%) | 11.5 ms/t | wafflenn:2-18 waffleopt:7-13 waffle:17-3 counter:18-2 |
| `pure_26r_50k` | **1685.0 ± 74.0** | #3/14 | 92-0-68 (57.5%) | 11.5 ms/t | wafflenn:0-20 waffleopt:11-9 waffle:13-7 counter:18-2 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.2 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1228.8 ± 43.2** | #5/26 | 62-0-66 (48.4%) | 9.7 ms/t | wafflenn:2-14 waffleopt:6-10 waffle:12-4 hivemind:7-9 counter:11-5 |
| `search_26r_40k` | **1817.7 ± 76.6** | #3/14 | 107-0-53 (66.9%) | 42.2 ms/t | wafflenn:2-18 waffleopt:11-9 waffle:15-5 counter:20-0 |
| `search_26r_50k` | **1785.5 ± 76.1** | #3/14 | 103-0-57 (64.4%) | 40.1 ms/t | wafflenn:0-20 waffleopt:11-9 waffle:15-5 counter:20-0 |

### Wave `gen6_v42` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-162`, `wo t30=-12`), `midgame_passive=True` (`wn mid rdr/t=0.13`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=7.4/32.2`, `stagnation=1`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-162, wo t30=-12): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (124t) | 19%/0.72/0.58 (opp 22%/1.05/1.06) | 57%/0.51/0.13 (opp 51%/0.85/0.29) | -82 | -162 (`-0.57`) | -72 |
| `arena:waffleopt` | 5-0-11 (156t) | 16%/0.78/1.21 (opp 12%/0.82/1.69) | 29%/0.73/1.06 (opp 6%/1.12/4.24) | -28 | -11 (`-0.13`) | -77 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v40` | rejected | 1665.2 (1691.7/1638.6) | 1793.4 | 1611.7 | 1228.8 | 53.6% |
| `v41` | PR_OPEN | 1688.6 (1708.4/1668.8) | 1806.5 | 1634.0 | 1183.7 | 56.8% |
| `v42` | rejected | 1688.7 (1692.4/1685.0) | 1801.6 | 1634.0 | 1228.8 | 58.3% |
