# Colab Telemetry — `gen6_v34` (rejected)

- **Updated:** `2026-12-05 23:19:47 UTC` | **Workers:** `32` | **Elapsed:** `0.37h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1699.6 ± 74.2** | #3/14 | 94-0-66 (58.8%) | 4.6 ms/t | wafflenn:2-18 waffleopt:8-12 waffle:17-3 counter:19-1 |
| `pure_26r_50k` | **1611.3 ± 73.0** | #4/14 | 83-0-77 (51.9%) | 4.5 ms/t | wafflenn:0-20 waffleopt:9-11 waffle:11-9 counter:15-5 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 2.2 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1244.5 ± 43.4** | #5/26 | 64-0-64 (50.0%) | 3.5 ms/t | wafflenn:2-14 waffleopt:8-8 waffle:10-6 hivemind:7-9 counter:13-3 |
| `search_26r_40k` | **1819.6 ± 76.8** | #3/14 | 107-0-53 (66.9%) | 16.8 ms/t | wafflenn:3-17 waffleopt:11-9 waffle:17-3 counter:20-0 |
| `search_26r_50k` | **1735.8 ± 74.9** | #3/14 | 98-0-62 (61.3%) | 16.1 ms/t | wafflenn:1-19 waffleopt:11-9 waffle:15-5 counter:17-3 |

### Wave `gen6_v34` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=True` (`wn t40 prod_d=-113`, `wo t30=+0`), `midgame_passive=True` (`wn mid rdr/t=0.09`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=88.3/83.8`, `stagnation=4`
- **Auto-steer decisions:** opening_hole (wn t40 prod_d=-113, wo t30=+0): set open_lr_scale=0.35, ei.open_epochs=1, ei.search_t=2.0 ; stagnation (4 flat waves): temperature already at cap 0.64

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 2-0-14 (124t) | 22%/0.72/0.58 (opp 22%/1.13/0.97) | 47%/0.66/0.09 (opp 41%/1.03/0.62) | -65 | -113 (`-0.52`) | -144 |
| `arena:waffleopt` | 6-0-10 (187t) | 18%/0.77/1.08 (opp 11%/0.80/1.50) | 34%/0.61/1.11 (opp 7%/0.92/1.82) | -28 | -10 (`-0.16`) | -56 |

**Active dials used this wave:** `lr=1.81e-05`, `open_lr_scale=0.35`, `kl_coef=0.2`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

## Session Wave History

| Wave | Status | Pure 26 Avg (40k / 50k) | Search 26 Avg | Redir-OFF | 16p | Greedy |
|---|---|---:|---:|---:|---:|---:|
| `v30` | PR_OPEN | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 58.3% |
| `v31` | rejected | 1641.7 (1668.4/1615.0) | 1744.8 | 1634.0 | 1190.8 | 49.0% |
| `v32` | rejected | 1673.8 (1701.3/1646.4) | 1788.0 | 1623.3 | 1183.8 | 54.2% |
| `v33` | noop_skip | 1681.8 (1718.4/1645.3) | 1787.0 | 1634.0 | 1175.6 | 54.2% |
| `v34` | rejected | 1655.4 (1699.6/1611.3) | 1777.7 | 1634.0 | 1244.5 | 51.0% |
