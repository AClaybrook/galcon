# Colab Telemetry — `gen6_v43` (WORK_UP)

- **Updated:** `2026-12-06 02:18:52 UTC` | **Workers:** `12` | **Elapsed:** `1.35h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1708.7 ± 74.4** | #3/14 | 95-0-65 (59.4%) | 12.0 ms/t | wafflenn:2-18 waffleopt:10-10 waffle:16-4 counter:19-1 |
| `pure_26r_50k` | **1685.0 ± 74.0** | #3/14 | 92-0-68 (57.5%) | 11.4 ms/t | wafflenn:0-20 waffleopt:8-12 waffle:12-8 counter:19-1 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 7.0 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1207.1 ± 43.1** | #6/26 | 59-0-69 (46.1%) | 9.8 ms/t | wafflenn:1-15 waffleopt:7-9 waffle:12-4 hivemind:5-11 counter:12-4 |
| `search_26r_40k` | **1752.6 ± 75.3** | #3/14 | 100-0-60 (62.5%) | 41.3 ms/t | wafflenn:2-18 waffleopt:12-8 waffle:16-4 counter:16-4 |
| `search_26r_50k` | **1806.9 ± 76.6** | #3/14 | 106-0-54 (66.2%) | 39.9 ms/t | wafflenn:0-20 waffleopt:15-5 waffle:17-3 counter:20-0 |

### Wave `gen6_v43` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-102`, `wo t30=+2`), `midgame_passive=True` (`wn mid rdr/t=0.18`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=23.7/54.3`, `stagnation=0`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-102, wo t30=+2): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (138t) | 17%/0.73/0.61 (opp 18%/1.14/1.14) | 54%/0.52/0.18 (opp 51%/0.76/0.50) | -72 | -102 (`-0.51`) | -87 |
| `arena:waffleopt` | 8-0-8 (172t) | 17%/0.78/1.16 (opp 13%/0.81/1.70) | 39%/0.56/0.45 (opp 11%/0.95/1.70) | -18 | -17 (`-0.19`) | -16 |

**Active dials used this wave:** `lr=2e-05`, `open_lr_scale=0.35`, `kl_coef=0.15`, `temp=0.58`, `s16_frac=0.24`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v40` | rejected | 1665.2 (1691.7/1638.6) | 1793.4 | 1611.7 | 1228.8 | 53.6% |
| `v41` | PR_OPEN | 1688.6 (1708.4/1668.8) | 1806.5 | 1634.0 | 1183.7 | 56.8% |
| `v42` | rejected | 1688.7 (1692.4/1685.0) | 1801.6 | 1634.0 | 1228.8 | 58.3% |
| `v43` | WORK_UP | 1696.8 (1708.7/1685.0) | 1779.8 | 1634.0 | 1207.1 | 53.1% |
