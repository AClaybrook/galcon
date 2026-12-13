# Gen 8.6 (`6L/D=128`) Telemetry - `g87d_b1` (H2H_BLOCKED)

- **Updated:** `2026-12-13 10:58:29 UTC` | **Elapsed:** `1.60h`

## Latest Held-Out Benchmark

| Suite | Elo | Rank | W-D-L (Score) | Latency | Key H2H |
|---|---:|---:|---:|---:|---|
| `pure_26r_40k` | **2403.0 +/- 77.5** | #9/31 | 129-0-31 (80.6%) | 26.8 ms/t | wafflenn_im5:15-5 wafflenn:17-3 waffleopt:20-0 waffle:19-1 |
| `pure_26r_50k` | **2415.7 +/- 77.8** | #8/31 | 130-0-30 (81.2%) | 28.0 ms/t | wafflenn_im5:16-4 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |
| `pure_16r_40k` | **1829.4 +/- 48.4** | #10/43 | 89-13-26 (74.6%) | 13.7 ms/t | wafflenn_im5:8-6 wafflenn:12-4 waffleopt:15-0 waffle:14-0 hivemind:13-1 |
| `search_26r_40k` | **2450.0 +/- 78.7** | #5/31 | 134-0-26 (83.8%) | 113.6 ms/t | wafflenn_im5:17-3 wafflenn:18-2 waffleopt:20-0 waffle:20-0 |
| `search_26r_50k` | **2487.4 +/- 80.0** | #3/31 | 138-0-22 (86.2%) | 115.2 ms/t | wafflenn_im5:16-4 wafflenn:19-1 waffleopt:20-0 waffle:20-0 |

### Wave `g87d_b1` Automated Diagnostics & Self-Steering

- **Health flags:** `opening_hole=False` (`wn t40 prod_d=+56`, `wo t30=+126`), `midgame_passive=False` (`wn mid rdr/t=1.01`), `eval_overfit=False`, `s16_dip=False`, `seed_gap(pure/search)=0.0/0.0`, `stagnation=0`

| Probe Opp | Record (Len) | Open Tempo (`hold` / `snd/t` / `rdr/t`) | Mid Tempo (`hold` / `snd/t` / `rdr/t`) | `t=20` prod | `t=40` prod (`val`) | `t=80` prod |
|---|---:|---|---|---:|---:|---:|
| `arena:wafflenn` | 15-0-1 (229t) | 10%/1.06/0.70 (opp 14%/1.09/1.94) | 2%/1.28/1.01 (opp 24%/0.69/3.30) | +8 | +56 (`+0.49`) | +34 |
| `arena:waffleopt` | 16-0-0 (204t) | 8%/1.09/0.77 (opp 12%/0.86/1.37) | 2%/1.51/0.66 (opp 10%/1.00/1.33) | +20 | +105 (`+0.79`) | +83 |

### Gen 8.5 Flight Recorder (`HEALTHY`)
- **Opening:** deadlocks=`0/20` | t0_send=`100%` | t0_multi=`95%`
- **Gate & Redir:** `P(HOLD)` open=`2.2%` / mid=`14.8%` | `fl_redir_p`=`4.8%`
- **Value:** `val_mse`=`0.4697` | `sign_acc`=`84.1%` | `bias`=`-0.041`

## Progression

| Block | Stage | Games | Pure 26 Avg (40k/50k) | Search 26 Avg | 16p | Status |
|---|---|---:|---:|---:|---:|---|
| `g87d_b1` | selfplay | 23,240 | 2409.3 (2403.0/2415.7) | 2468.7 | 1829.4 | H2H_BLOCKED |
