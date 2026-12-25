# Why galconzero's search beats ours, Dec 25 2026

Goal: find the gap to galconzero 1.0 and raise Elo on CPU only. **No confirmed gain.** `soup3` with `hydra_beam` is
still the best bot. All results are Preliminary.

Games are seat-paired in esparano's arena sim (upstream 80e503b) against `gz_1.0.0_pure` and `wafflenn_ce1b`. Elo is
relative to the named baseline, with a 95% CI paired over seeds. Outside bots were used for evaluation only. Every
game is in `docs/data/search_gap_2026-12-25.csv`; the prototype search
is `docs/prototypes/sampled_tree_search.py`. The match and hybrid-bot scripts were not kept.

## 1. The gap is in policy plus search, not the value head

20p, seeds 60000+ and 61000+. Scores rest on 14–24 games per opponent, so they are rough.

| Search | Policy | Value | vs gz pure | vs ce1b |
|---|---|---|---|---|
| none | ours | – | 0.33 | 0.56 |
| `hydra_beam` | ours | ours | 0.56 | 0.63 |
| galconzero 14-sim | theirs | ours | 0.91 | 0.88 |
| galconzero 14-sim | ours, joint log-prob as prior | ours | 0.29 | 0.50 |
| galconzero 14-sim | ours, equal prior on samples | ours | 0.44 | 0.75 |

- The two plain policies are close: ours scored −36 [−77, +4] Elo against `gz_1.0.0_pure` over 360 games (section 2 seeds).
- **Don't use our joint log-prob as a search prior.** Our move is a product of many choices, so the log-probs of eight
  sampled moves span 4.0 on average, against 1.1 for galconzero. That pins the search to the first choice.
- The gz-policy row against `gz_1.0.0_pure` is flattered: its search models the opponent with that exact policy.

## 2. Policy settings: no gain

| Change to the plain policy | Elo vs unchanged | Games | Maps |
|---|---|---|---|
| 1 target per tick | −324 [−413, −235] | 148 | 20p, 62000+ |
| 2 targets per tick | −92 [−161, −22] | 148 | 20p, 62000+ |
| 5 targets per tick | −28 [−71, +15] | 180 | 20p, 62000+ |
| Act cut-off 0.6 (best of 7 settings) | +50 [+6, +94] | 180 | 20p, 62000+ |
| **Act cut-off 0.6, confirmation** | **−11 [−38, +16]** | 720 | 16/20/26p, 83000+ |

The policy uses all 3 targets on 13–17% of ticks and depends on them.

## 3. Search: small, unconfirmed edge for a much larger tree

The sampled tree search draws moves from our policy, gives them equal priors and picks by sequential halving.

| Search | Elo vs `hydra_beam` | Games | ms/tick |
|---|---|---|---|
| 14 sims, 4 candidates | +23 [−96, +141] | 64 | 128 |
| 50 sims, 8 candidates | +69 [−50, +189] | 64 | 533 |
| **50 sims, confirmation, 16/20/26p, 85000+** | **+27 [−47, +101]** | 144 | 637 |

- Longer tree steps did nothing over 1 tick: 2 ticks −28 [−102, +47], 3 ticks +11 [−56, +78] (128 games each).
- Averaging up to 14 policy rollouts per move looked better than the plain policy (+202 [−57, +462] against ce1b,
  +181 [+63, +298] against gz pure, 16–18 games each) but not clearly better than the beam, at about 1.5 s per move.

## 4. Next step

More search on the current network is not worth more time. galconzero's search works well with our value head and its
own policy, so the likely missing piece is a policy trained together with the search (an inference, not tested here).

Proposed experiment, pure self-play: replace the one-step ExIt lookahead with the 14-sim sampled tree search, and train
the policy towards the search's visit counts. At about 125 ms per search, 4 CPU cores label about 115k positions an
hour. Two cautions: 960 games of beam distillation gave no gain, and the target must be the search distribution, not
only its chosen move.
