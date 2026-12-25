# AGENTS.md

Galcon 2 self-play RL. C++ sim (`galcon/sim_core.cpp`), Gen 8 autoregressive transformer
(`galcon/gen8_model.py`), PPO/PFSP/ExIt trainer (`galcon/gen8_train.py`), Colab notebooks in
`notebooks/`, run dials in `configs/`. Elo comes from `scripts/eval_arena_elo.py` against
esparano's frozen `galcon-bot-arena` ladders (clone into `external/galcon-bot-arena`).

## Current Handoff

Snapshot, Dec 25 2026. Overwrite it, don't append.

- **Champion:** soup3, the average of Gen 8.7d b5+b6+b7 (6L/128d), in `checkpoints/galcon_gen8_pure.pt`
  (sha256 dbe1d05a30bd…, #109). Play it with `hydra_beam` (#111).
  - The file has **no aux heads**, so a run warm-started from it retrains them from scratch. A CPU exploiter from
    soup4, which also had none, collapsed at lr 4e-5 with aux on. Resume the trainer state, or use a lower lr.
- **No-training ideas tried on Dec 22:** checkpoint averaging, deeper search and wider search gave no confirmed gain. Read
  `docs/no_training_experiments_2026-12-22.md` before retrying any of them.
- **Search gap, Dec 25 (CPU only):** no confirmed gain. Our plain policy is close to galconzero's; its lead comes from
  search with a policy that suits it. Next idea: use the sampled tree search as the ExIt teacher, trained towards visit
  counts. Read `docs/search_gap_experiments_2026-12-25.md` before more search or cut-off tuning.
- **Judge candidates against outside bots,** not only our own champion. Late 8.7d blends beat soup3 head-to-head but
  not the outside bots.
- **soup4 (previous champion) vs wafflenn_av1_s5** (arena sim, 200 games per board, seeds 90000+, not seat-paired):
  - Search: +56/+63/+51 Elo on 26/20/16p, every CI above 0.
  - Pure: +31/−16/+33, all within noise.
- **Findings, all preliminary:**
  - The value-head "drop" at b51 was a probe artifact. On a fixed 24-seed tape, every checkpoint scores about 0.69 MSE,
    flat but not falling. `margin_reward_coef` (#102, merged) is the attempt to improve it.
  - Taking "safe" far-side neutrals costs soup4 108–147 Elo, with the planet flipped at full cost and the bot's
    orders untouched (`scripts/expand_probe.py`). A free flip wins +255. The army is only 10–15 s of production, so
    spending 20–40% of it loses the front. Don't add expansion heuristics.
  - CPU exploiter vs frozen soup4 (32 envs/iter, lr 1.5e-5, aux off): +108 on selection seeds shrank to +31 [−16, +80]
    on 80000. No hole is confirmed. It is far too small a run to clear soup4, so use the Colab `exploiter_every` instead.
- **Next Colab runs, one change each (guideline 1; list from Dec 13, not started as far as this snapshot knows):**
  1. Add `margin_reward_coef: 0.1` (scale 50) to the `colab/dials-gen86` self-play dials. Run the
     20-iteration sanity check, a Lean proxy and a head-to-head of at least 400 games against soup3. Compare
     `val_mse`/`val_wdl` on a fixed tape.
  2. `exploiter_every` (e.g. 50, iters 4, envs 64) to measure exploitability. If an exploiter wins clearly, record
     replays with `scripts/record_replays_gen8.py --opponent gen8 --opp-checkpoint ...`.
  3. Wave 2 already gates promotion with `promo_h2h_games: 24`. 40, the maximum, tightens the check from about ±140 to ±110 Elo.
- **Known gaps:**
  - The Colab notebook clones galcon-bot-arena unpinned (`--depth 1`). Pin it to 223202b before comparing new
    ladder numbers.
  - Search v4 is not yet confirmed over v3 (+17 [−9, +44], 600 games on b47).
- **Tools:** `scripts/h2h_gen8.py` (`--ckpt-a`/`--ckpt-b`), `scripts/record_replays_gen8.py` (Galcon 2 style
  replays, #101), `scripts/expand_probe.py`, `scripts/soup_gen8_checkpoints.py`.

## Experiment guidelines

Goal: don't spend a full Colab run learning something a cheap check could have told us. The GPU
budget is shared, so match the rigor to the risk. Routine architecture and dial waves can go
straight to a run once tests and preflight pass. The full ladder in item 4 is for risky loss, PPO
or value-target changes.

1. **Prefer one change per run.** Mixing architecture, opponent-mix and loss changes makes a result
   hard to attribute or partly revert. When bundling is cheaper, say so in the run notes.
2. **Compare against a baseline from the same warm start** (checkpoint, seed and tier) when
   attribution matters. A recent run on the same settings is usually enough; a dedicated arm is only
   needed for risky changes.
3. **Note the hypothesis and the expected effect before launch,** even in one line in the run notes.
4. **Gates, scaled to risk:**
   - *Always:* `pytest -q` and `scripts/preflight_gen8_cpu.py`, covering the dials file you'll actually use.
   - *Risky loss/PPO/value changes:* also a 20-iteration sanity run against the kill signals below,
     then a Lean proxy (2L/D=96, about 50k games) and a head-to-head of at least 400 games before a full run.
     Capacity changes win late, so judge them on a longer horizon, not a shorter proxy.
5. **Kill signals.** Look for sustained trends against a recent healthy run, not single blips:
   - more than 1% of minibatches with non-finite loss (`train/nonfinite_frac`) over several iterations;
   - `policy/redirs_per_tick` climbing, or `policy/hold_pct` drifting toward 0% or 100%;
   - `train/approx_kl` hitting `target_kl` in epoch 1 on most iterations;
   - `train/val_wdl` flat;
   - win rate against `gen7_search` (`anchors/wr`) flat or falling over 20 iterations;
   - `exit/override_pct` sustained above 50%, or near 0% (ExIt inert). 25–35% early and mid
     training is normal.
6. **Decide with head-to-heads, report with the ladder.**
   - Treat a delta as real when the paired head-to-head 95% CI excludes 0, or an SPRT (H0 = 0, H1 = +20 Elo) passes.
   - The CI half-width is about 680/√N Elo near 50%, so ±50 Elo needs about 190 games and ±20 needs about 1,200.
   - Ladder Elo from 320 games has an SE of 30 Elo or more, and more above the top anchor, so a +10 Elo move is noise.
7. **Keep selection and report seeds separate.** Pick checkpoints on one seed base and report on
   another, rotated per generation.
8. **Eval opponents never appear in training** (PFSP pool, anchors or sparring bots).
9. **When the eval roster or ladder changes,** re-measure the last 2–3 champions before comparing anything new to them.
10. **Report search and ExIt lift with a CI** at fixed latency. Search is the primary competition
    metric, so keep search eval every 1–2 blocks.
11. **Log runs, including failures and mid-run dial edits,** with:
    - git SHA and dials digest;
    - seed and games played;
    - per-opponent W-D-L with CI.

## Tests worth keeping green

- `tests/test_gen8_logprob_parity.py`: rollout log-probs equal replayed log-probs (PPO ratio of 1
  before the update). Run it after touching the AR heads, masks, deduction or temperature.
- `tests/test_gen8.py::test_s20_train_maps_match_standard20_eval_preset`: training maps use the
  eval presets' generator params. Upstream ships no 20-planet no-redirect ladder, so `--no-redirect` on
  `standard20` fails loudly by design.
- `tests/test_gen8_mcts.py::test_tree_transition_matches_galcon_sim`: a Search v4 tree edge (slot-form
  joint action stepped in C++) equals `GalconSim.step` on the same orders. Run it after touching
  `orders_to_gen8_suborders` or `sim_batch_step_gen8`.
- Known failures on main: two Gen 7.5 tests in `tests/test_galcon.py` (`test_gen75_phantom_hold_*`,
  `test_gen75_bucketed_ppo_parity_*`).

## Search head-to-heads

`scripts/h2h_gen8.py` plays two Gen 8 agents (`pure`, `search` = v3, `mcts` = v4, with overrides as
`mcts:sims=32`) on the 16p/20p/26p eval boards in the local C++ sim. Each seed is played in both
seats, and it reports W-D-L, an Elo CI paired over seeds, timeouts and ms/tick. Use it for search
A/Bs at zero GPU cost; tune on seed base 60000 and report on 80000 (guideline 7).

## Replays

`scripts/record_replays_gen8.py` records full games into a self-contained Galcon 2 style viewer
(`galcon/replay_viewer.py`: glowing planets, triangle ship sprites, smoothed per-ship motion). It defaults
to `gen8_search` on the champion checkpoint against `wafflenn_av1_s5` in the arena sim on standard26, both
seats, writing to `outputs/replays/`. `--opponent gen8 --opp-checkpoint X --sim local` watches two of ours.
The older `galcon/record_replays.py` / `docs/galcon_viewer.html` pipeline is kept for the Gen 2-5 showcases.

## Opt-in upgrades

These are off by default, so a run with unchanged dials reproduces the previous behaviour exactly
(checked by seeded CPU runs of both trainers). Turn them on through the `self_play` dials in the
Lean notebook or with the CLI flags, one per run (guideline 1).

| Dial / flag | What it does | Risk |
|---|---|---|
| `ppo_ratio_mode: "joint_scalar"` / `--ppo-ratio-mode` | One clipped ratio over the summed log-prob change of gate, target, primary and pct. `sec` stays per-head and mean-normalised. | Risky (PPO). The joint KL runs larger than the per-head average, so watch early-stops against `target_kl`. |
| `exit_soft_tau` (e.g. 0.03) / `--exit-soft-tau` | Samples the ExIt override from `softmax(Q / tau)` and uses the softmax-weighted value as `exit_val`, removing the max-over-noise bias. | Risky (value target). |
| `exit_opp_replies` (e.g. 2–3) / `--exit-opp-replies` | Averages each candidate's Q over several opponent replies. Costs that many times the ExIt lookahead. | Low. |
| `exploiter_every`, `exploiter_iters`, `exploiter_envs` (self-play only) | Every N iterations, forks main, trains it against the frozen main only, and pins it in the PFSP pool as `exploiter_i*`. | Medium. Costs about `exploiter_iters` × `exploiter_envs` games per phase. |
| `margin_reward_coef` (start at 0.1), `margin_reward_scale` (50) / `--margin-reward-coef`, `--margin-reward-scale` (self-play only) | Adds `coef * tanh(score_margin / scale)` to the terminal reward and therefore to the value target. Score is the arena tiebreak (ships + 12 s of production). The win/loss reward stays ±1, so at 0.1 the bonus can only separate close games, never outweigh a win. Meant to give the value head a graded signal; it has been flat at about 0.69 MSE on a fixed tape. The Lean notebook prints the setting in each block banner. | Risky (value target). Run the full gate ladder (guideline 4) and compare `val_mse`/`val_wdl` on a fixed tape. |
| `torch_compile` / `--torch-compile` | Compiles the relational blocks and pair MLP in place on CUDA, falling back to eager on error. Checkpoints are unchanged. | Low. Measure it/s before and after. |
| `eval.promo_h2h_games` (Lean notebook, max 40; also `promo_h2h_champion`, `promo_h2h_board`, `promo_h2h_seed_base`, `promo_h2h_min_score`) | Before a ladder-qualified block becomes `NEW_BEST` or opens a PR, plays its Pure against the champion's Pure (default `checkpoints/galcon_gen8_pure.pt`, 26p, seeds 70000+). It blocks promotion (`H2H_BLOCKED`) below `promo_h2h_min_score` (0.5). | Low. 40 games is about ±110 Elo, so it only catches clear regressions. |
