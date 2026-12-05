# Colab Telemetry — `gen6_v39` (rejected)

- **Updated:** `2026-12-05 23:40:02 UTC` | **Workers:** `32` | **Elapsed:** `0.71h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **1684.5 ± 74.0** | #3/14 | 92-0-68 (57.5%) | 4.6 ms/t | wafflenn:1-19 waffleopt:7-13 waffle:17-3 counter:20-0 |
| `pure_26r_50k` | **1653.2 ± 73.6** | #4/14 | 88-0-72 (55.0%) | 4.4 ms/t | wafflenn:0-20 waffleopt:7-13 waffle:12-8 counter:16-4 |
| `pure_26nr_40k` | **1634.0 ± 72.7** | #3/14 | 72-0-68 (51.4%) | 2.2 ms/t | wafflenn:2-18 waffleopt:14-6 waffle:8-12 counter:16-4 |
| `pure_16r_40k` | **1221.1 ± 43.2** | #6/26 | 61-0-67 (47.7%) | 3.5 ms/t | wafflenn:3-13 waffleopt:6-10 waffle:12-4 hivemind:7-9 counter:13-3 |
| `search_26r_40k` | **1805.0 ± 76.2** | #3/14 | 106-0-54 (66.2%) | 16.7 ms/t | wafflenn:6-14 waffleopt:13-7 waffle:15-5 counter:19-1 |
| `search_26r_50k` | **1793.2 ± 76.3** | #3/14 | 104-0-56 (65.0%) | 16.4 ms/t | wafflenn:1-19 waffleopt:11-9 waffle:17-3 counter:20-0 |

### Wave `gen6_v39` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=-74`, `wo t30=+14`), `midgame_passive=True` (`wn mid rdr/t=0.16`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=31.3/11.8`, `stagnation=4`
- **Auto-steer decisions:** stagnation (4 flat waves): temperature already at cap 0.64

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 1-0-15 (138t) | 19%/0.79/0.64 (opp 21%/1.08/0.98) | 52%/0.58/0.16 (opp 48%/0.86/0.80) | -56 | -74 (`-0.58`) | -111 |
| `arena:waffleopt` | 6-0-10 (146t) | 16%/0.75/1.20 (opp 11%/0.80/1.58) | 33%/0.59/0.70 (opp 6%/1.12/3.06) | -37 | -14 (`-0.18`) | -59 |

**Active dials used this wave:** `lr=1.31e-05`, `open_lr_scale=0.35`, `kl_coef=0.3`, `temp=0.64`, `s16_frac=0.28`, `eval_seed=35000`, `ei_open_ep=1`, `ei_search_t=2.0`, `opps=waffleopt,waffleopt,waffleopt,waffle,sparkyn,counter,hivemind,wafflenn`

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
| `v39` | rejected | 1668.8 (1684.5/1653.2) | 1799.1 | 1634.0 | 1221.1 | 56.2% |
