| file | original path | stage | iter | games | sha256 |
|---|---|---|---|---|---|
| blocks__g87d_b10__9a5111f1.pt | ef238a1:galcon_gen8_pure.pt | gen8_selfplay_exit_ppo | 700 | 232400 | 9a5111f1fc7b |
| blocks__g87d_b11__469cd288.pt | 4ce35aa:galcon_gen8_pure.pt | gen8_selfplay_exit_ppo | 750 | 240000 | 469cd288cc76 |
| blocks__g87d_b12__ab5109fc.pt | 32e5495:galcon_gen8_pure.pt | gen8_selfplay_exit_ppo | 800 | 247600 | ab5109fc13b1 |
| blocks__g87d_b5__7cc54e33.pt | b61acc8:checkpoints/galcon_gen8_pure.pt | gen8_selfplay_exit_ppo | 350 | 116200 | 7cc54e33b076 |
| blocks__g87d_b6__2d8a2c55.pt | 8113f67:checkpoints/galcon_gen8_pure.pt | gen8_selfplay_exit_ppo | 420 | 139440 | 2d8a2c55cfa7 |
| blocks__g87d_b7__a4d44637.pt | 32e5495:galcon_gen8_best_main.pt | gen8_selfplay_exit_ppo | 490 | 162680 | a4d446377878 |
| snaps__gen8_snap_0001_s00000__5fe67510.pt | 32e5495:snaps/gen8_snap_0001_s00000.pt | None | None | None | 5fe67510804c |
| snaps__gen8_snap_0005_s00120__d7da04d0.pt | ef238a1:snaps/gen8_snap_0005_s00120.pt | None | None | None | d7da04d0b21e |
| snaps__gen8_snap_0012_s00270__b28ae743.pt | 32e5495:snaps/gen8_snap_0012_s00270.pt | None | None | None | b28ae74377a3 |
| snaps__gen8_snap_0014_s00330__3cf9bcbf.pt | 4ce35aa:snaps/gen8_snap_0014_s00330.pt | None | None | None | 3cf9bcbfd3fd |
| snaps__gen8_snap_0018_s00420__f71b1c23.pt | 32e5495:snaps/gen8_snap_0018_s00420.pt | None | None | None | f71b1c239a18 |
| snaps__gen8_snap_0019_s00450__8daff01d.pt | 32e5495:snaps/gen8_snap_0019_s00450.pt | None | None | None | 8daff01db2b3 |
| snaps__gen8_snap_0020_s00480__286d1d6c.pt | 4ce35aa:snaps/gen8_snap_0020_s00480.pt | None | None | None | 286d1d6cc588 |
| snaps__gen8_snap_0021_s00480__22c28bf6.pt | 32e5495:snaps/gen8_snap_0021_s00480.pt | None | None | None | 22c28bf62ae9 |
| snaps__gen8_snap_0022_s00510__3f787c22.pt | 4ce35aa:snaps/gen8_snap_0022_s00510.pt | None | None | None | 3f787c22801b |
| snaps__gen8_snap_0023_s00540__78da94b6.pt | 32e5495:snaps/gen8_snap_0023_s00540.pt | None | None | None | 78da94b60030 |
| snaps__gen8_snap_0024_s00570__3b5f285a.pt | 32e5495:snaps/gen8_snap_0024_s00570.pt | None | None | None | 3b5f285ac55f |
| snaps__gen8_snap_0025_s00600__ef987321.pt | 32e5495:snaps/gen8_snap_0025_s00600.pt | None | None | None | ef9873218c65 |
| snaps__gen8_snap_0026_s00600__e7b4989a.pt | 32e5495:snaps/gen8_snap_0026_s00600.pt | None | None | None | e7b4989aac99 |
| snaps__gen8_snap_0027_s00630__c5966cff.pt | 32e5495:snaps/gen8_snap_0027_s00630.pt | None | None | None | c5966cff3a14 |
| snaps__gen8_snap_0028_s00660__3fe3361a.pt | 32e5495:snaps/gen8_snap_0028_s00660.pt | None | None | None | 3fe3361af7d7 |
| snaps__gen8_snap_0029_s00690__80151f51.pt | 32e5495:snaps/gen8_snap_0029_s00690.pt | None | None | None | 80151f519e21 |
| snaps__gen8_snap_0030_s00720__6814e830.pt | 32e5495:snaps/gen8_snap_0030_s00720.pt | None | None | None | 6814e830946b |
| snaps__gen8_snap_0031_s00720__8358b02a.pt | 32e5495:snaps/gen8_snap_0031_s00720.pt | None | None | None | 8358b02ace0c |
| snaps__gen8_snap_0032_s00750__b5cea167.pt | 32e5495:snaps/gen8_snap_0032_s00750.pt | None | None | None | b5cea1671c49 |
| snaps__gen8_snap_0033_s00780__aba0cbab.pt | 32e5495:snaps/gen8_snap_0033_s00780.pt | None | None | None | aba0cbab1123 |
| checkpoints__galcon_gen8_pure__dbe1d05a.pt | checkpoints/galcon_gen8_pure.pt | gen8_soup | 490 | 162680 | dbe1d05a30bd |

## Notes on the files

- No loose Gen 8.7d checkpoint files were found on the Linux side. Except for the champion copy, every file was read from git objects in the local clone. "original path" is `commit:path`; each file's git hash was checked against that commit. Commits `a938a20`, `ef238a1`, `4ce35aa` and `1f264a0` are older, force-pushed versions of `colab/gen87d-state` and may exist only in that clone.
- Blocks are float32. **Snapshots are float16**, so convert to float32 before averaging.
- Snapshots carry no stage/iter/games in their metadata. The iteration is the `s00NNN` part of the name. `0001_s00000` is the seed. `0021_s00480`, `0026_s00600` and `0031_s00720` are tagged **exploiter** in their metadata, not main-line self-play.
- `checkpoints__galcon_gen8_pure` is the current champion, soup3 = the equal average of b5+b6+b7. It already contains those three blocks.
- **Not found: b8 and b9.**

## Beam-distillation runs

**No beam-distillation weights were found, so none are included.** All runs wrote to `/tmp/phase2_exit`. A logged cleanup on 2026-12-16 deleted every run folder except `r1_val_ckpts`, and that folder was gone too when checked on 2026-12-21. Details below come from the local session's commands and task logs.

Parent for every run: `checkpoints/galcon_gen8_pure.pt` (soup3, sha256 `dbe1d05a30bd`).

### Training data

| set | games | positions | seed base | opponents |
|---|---|---|---|---|
| R1 | 960 | 367,912 | 500000 | the parent itself, cycled as beam x3, search x1, pure x1 |
| R2 league | 720 | 194,058 | 700000 | 21-game cycle: g86_soup4 beam x4, g86_b44 search x3, g85_b29 search x3, val_ep1 beam x3, parent beam with randomised opening x3, parent pure x2, tactical/rusher/macro heuristics x1 each |
| R2 mix | R2 league + 8 of 16 R1 shards | 524,518 | - | both of the above |

Override weight was 2.5 for R1 and R2. Labels come from the collection command: g86_soup4 = `92bbc26`, g86_b44 = `8f50e72`, g85_b29 = `a718399`. val_ep1 is `r1_val_ckpts` epoch 1. No external bots are in the opponent lists.

### Settings

All used DirectML, gpu-duty 0.50. "-" means the flag was not passed; the default at that time is unknown.

| run | data | epochs | batch | lr start -> end | anchor-l2 | kl | val-kl | ovr-nll | trunk tether | val blend | other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r1_ckpts | R1 | 2 requested; ep1 logged, ep2 unknown | 192 | 2.5e-5 -> 3.0e-6 | 0.25 | - | - | - | - | 0.45 | ent-scale 1.0 |
| r1_kl_ckpts | R1 | 2 requested; ep1 evaluated, ep2 unknown | 192 | 2.5e-5 -> 4.0e-6 | 0.25 | 1.0 | - | - | - | 0.45 | conf-nll-weight 0.20 |
| r1_surg_ckpts | R1 | 2 | 192 | 2.5e-5 -> 3.0e-6 | 0.25 | 1.2 | - | 0.50 | 0.10 | 0.45 | |
| r1_val_ckpts | R1 | 1 | 192 | 2.5e-5 -> 4.0e-6 | 0.25 | 1.5 | - | 0.0 | 0.15 | 0.45 | |
| r2_val_ckpts | R2 mix | 1 | 192 | 2.5e-5 -> 3.0e-6 | 0.25 | 1.5 | 0.20 | 0.0 | 0.15 | 0.40 | |
| vh_mix | R2 mix | 2 | 256 | 1.5e-4 -> 1.5e-5 | 0.15 | - | 0.15 | - | - | 0.40 | value-head-only |
| vh_r1 | R1 | 2 | 256 | 1.5e-4 -> 1.5e-5 | 0.15 | - | 0.15 | - | - | 0.45 | value-head-only |

Short smoke tests (`smoke_out`, `smoke2_out`, `kl_smoke`, `surg_smoke`, `lg_smoke_out`) are left out.

Averages built from these runs: `super_soup` = 50% r1_surg ep2 + 50% r1_val ep1. `soup_50_50` and `soup_30_70` = parent/r1_val at those weights. `soup_40_40_20` = parent/r1_val/r2_val. `vh_both` = parent with its value head replaced by the vh_mix/vh_r1 average.

### Head-to-head against the parent

Elo is relative to the parent, 95% CI in brackets, boards 16p+20p+26p combined. "Pure" and "beam" mean both sides used that mode. **Every interval includes 0.** Seed base 72000 was used while choosing between variants.

| checkpoint | mode | seed base | games | W-D-L | Elo |
|---|---|---|---|---|---|
| r1_ckpts ep1 | pure | 72000 | 36 | 13-0-23 | -99 [-260, +62] |
| r1_kl ep1 | pure | 72000 | 36 | 13-0-23 | -99 [-260, +62] |
| r1_kl ep1 | beam | 72000 | 18 | 8-0-10 | -39 [-253, +176] |
| r1_surg ep1 | pure | 72000 | 60 | 25-2-33 | -47 [-169, +76] |
| r1_surg ep1 | beam | 72000 | 30 | 19-0-11 | +95 [-80, +270] |
| r1_surg ep2 | pure | 72000 | 60 | 36-1-23 | +76 [-48, +201] |
| r1_surg ep2 | beam | 72000 | 30 | 16-0-14 | +23 [-146, +193] |
| r1_surg soup_eps | pure | 72000 | 60 | 33-0-27 | +35 [-88, +157] |
| r1_surg soup_eps | beam | 72000 | 30 | 15-0-15 | 0 [-169, +169] |
| r1_surg soup_with_parent | pure | 72000 | 60 | 34-0-26 | +47 [-76, +169] |
| r1_surg soup_with_parent | beam | 72000 | 30 | 20-0-10 | +120 [-58, +299] |
| r1_surg ep2 | pure | 82000 | 120 | 46-13-61 | -44 [-131, +44] |
| r1_surg ep2 | beam | 82000 | 60 | 28-8-24 | +23 [-99, +145] |
| r1_surg soup_with_parent | pure | 82000 | 120 | 50-13-57 | -20 [-107, +67] |
| r1_surg soup_with_parent | beam | 82000 | 60 | 30-8-22 | +47 [-76, +169] |
| r1_val ep1 | pure | 82000 | 120 | 55-15-50 | +14 [-73, +102] |
| r1_val ep1 | beam | 82000 | 60 | 34-6-20 | +83 [-43, +208] |
| r1_val ep1 | beam | 82010 | 60 | 27-5-28 | -6 [-128, +116] |
| super_soup | pure | 82000 | 120 | 46-16-58 | -35 [-122, +53] |
| super_soup | beam | 82000 | 60 | 34-6-20 | +83 [-43, +208] |
| r2_val ep1 | pure | 86000 | 120 | 70-6-44 | +76 [-13, +166] |
| r2_val ep1 | beam | 86000 | 60 | 30-2-28 | +12 [-110, +133] |
| r2_val soup_with_parent | pure | 86000 | 120 | 61-6-53 | +23 [-64, +110] |
| r2_val soup_with_parent | beam | 86000 | 60 | 31-2-27 | +23 [-99, +145] |
| soup_50_50 | pure | 88000 | 120 | 49-16-55 | -17 [-104, +70] |
| soup_50_50 | beam | 88000 | 60 | 23-2-35 | -70 [-195, +54] |
| soup_30_70 | pure | 88000 | 120 | 45-15-60 | -44 [-131, +44] |
| soup_30_70 | beam | 88000 | 60 | 29-2-29 | 0 [-122, +122] |
| soup_40_40_20 | pure | 88000 | 120 | 41-16-63 | -64 [-153, +24] |
| soup_40_40_20 | beam | 88000 | 60 | 30-2-28 | +12 [-110, +133] |
| vh_mix soup_eps | beam | 90000 | 60 | 28-7-25 | +17 [-105, +139] |
| vh_r1 soup_eps | beam | 90000 | 60 | 24-6-30 | -35 [-157, +88] |
| vh_both | beam | 90000 | 60 | 26-7-27 | -6 [-128, +116] |
