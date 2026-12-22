# No-training Elo experiments, Dec 22 2026

Goal: raise Gen 8 Elo without a GPU run. **Nothing here gave a confirmed gain.** `soup3` with the current
`hydra_beam` settings is still the best bot. All results are Preliminary.

Unless noted, games are seat-paired against esparano's arena bots (upstream 80e503b, production-first timeout
rule), and Elo is relative to the first row of each table with a 95% CI paired over seeds. The outside bots were
used for evaluation only, never for training.

## 1. Averaging late Gen 8.7d checkpoints: no gain

No search, 16p/20p/26p, seeds 92000+, 600 games each against `gz_1.0.0_pure`, `gz_0.8.0_waffle_pure`,
`wafflenn_ce1b`, `wafflenn_av1_s5` and `wafflenn_im7`.

| Checkpoint | Score | Elo vs soup3 |
|---|---|---|
| soup3 (champion) | 52.8% | – |
| 50% soup3 + 10% each of i540/600/660/720/780 main-line snapshots | 55.2% | +16 [−16, +49] |
| 60% soup3 + 25% b11 + 15% b12 | 54.7% | +13 [−20, +46] |
| b12 alone | 56.6% | +26 [−10, +62] |

- **Don't promote on head-to-heads with our own champion alone.** An earlier blend scored +62 [+6, +118] over soup3
  in 300 games, then +1 [−39, +40] against outside bots (412 games, stopped early). It had also accidentally
  included snapshot 0031.
- Snapshots 0021, 0026 and 0031 are exploiters, not main-line. Leave them out of any blend.
- Blocks b10–b12 look like a plateau against outside bots, not a decline.

## 2. Deeper tree search: not clearly better than the beam

20p, seeds 94000+, 60 games each against `gz_1.0.0_pure`, `gz_0.8.0_waffle_pure` and `wafflenn_ce1b`.

| Search | Score | Elo vs no search | ms/tick (4 games at once) |
|---|---|---|---|
| None | 50.0% | – | 9 |
| Current beam | 61.7% | +81 [−21, +183] | 88 |
| MCTS, 50 sims, 2-tick steps, depth 8 | 60.0% | +69 [−19, +158] | 201 |
| MCTS, 50 sims, 1-tick steps, depth 12 | 65.0% | +104 [0, +208] | 218 |

## 3. Considering more moves: first result did not hold up

The beam looks at about 5 moves per tick. The wider version looked at about 10, adding random variants of the
network's own orders (dropped sources, send size shifted by 3, 6 or 10 buckets), with `beam_k=8, prune_k=4`.
Same three opponents as above.

| Test | Current beam | Wider beam | Elo vs current beam |
|---|---|---|---|
| First test, 20p, seeds 97000+, 120 games each | 50.4% | 60.4% | +69 [−6, +145] |
| **Confirmation, all boards, seeds 98000+, 360 games each** | **66.0%** | **62.2%** | **−29 [−67, +9]** |
| – 16p | 77.1% | 71.3% | −57 [−146, +32] |
| – 20p | 66.7% | 63.7% | −23 [−89, +43] |
| – 26p | 54.2% | 51.7% | −17 [−73, +38] |

It also costs about 50% more time (107 vs 69 ms/tick). The same idea in a 60-sim MCTS scored +0 [−67, +67] in the
first test at 179 ms/tick. Random variants didn't help; a learned source of moves is untested.

## 4. Smaller checks

- **Timeout rule (#114):** rescoring no-search self-play games under production-first instead of ships + 12 s of production changed the
  winner in 3 of 90. The rule change alone is not a lever.
- **Last-second neutral grab:** the best version scored 54% over 120 games against our own unmodified bot, within noise.
- **Value head vs galconzero 1.0.0:** on the same 20p positions from 111 games, ours picked the winner 69/75/82/88% of
  the time at ticks 40/80/120/200, theirs 75/78/82/86%. Too close to explain the gap in strength.

## What is left

Untested hypothesis: galconzero is stronger because its network trained on the results of a real search on every move.
Ours used PPO with a one-step lookahead in about a sixth of environments. Testing that needs a GPU run: warm-start from
soup3, keep the 6L/128d network, train on stronger search targets, judge only against outside bots and stop early if it
is flat. It is a gamble, since the earlier local beam distillation showed no clear gain.

The test scripts were throwaway and are not in the repo; the settings above are what is needed to rebuild them.
