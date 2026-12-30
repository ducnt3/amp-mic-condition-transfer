# Basis note: confirmatory runs 2026-12-29 (amp-mic-condition-transfer)

Promoted 2026-12-29 19:23 (+07, system clock).

## Registration and gate

- Preregistration v1 frozen 2026-12-29 19:08 +07: `research/timestamps/preregistration-v1-frozen.md`, SHA-256 `4ad71e7ab677ab843c91d4ac9a40bf31182def5bec9ec499ce796b6d4e439d57`; freeze commit `ed52c59478821869aefa9f542d31f85e7ff72e0a`.
- Public record (PUBLICATION ONLY): `https://github.com/ducnt3/amp-mic-condition-transfer-prereg`, commit `85efc9e601f183abfa95a0434c890f9f1e1fca34`; remote raw file hash verified equal.
- `check_confirmatory_ready.py` wrote `READY` (SHA-256 `5013baf03d781fb7560b61f3fb1af50d03a0c61869561547add060fe9565422a`) at 2026-12-29T12:12:42Z; committed in `ef6f08a` before any confirmatory run. Runs record `ready_sha256 = 5013baf0…` and `snapshot_manifest_sha256 = eed694dde53f32050cff55dfe767b000d8828de3186b0884603d6511b778b37d`.
- Confirmatory pool opened only after READY: 77,278 exact-point rows, 68,884 peptide–strain groups, 14,880 peptides, 692 species; dev partition (19,326 rows, 17,221 groups; seed 20261230) excluded.

## Runs

| Run | Directory (local, git-ignored) | Split | Runtime | Commit | Predictions / file SHA-256 |
|---|---|---|---:|---|---|
| Primary confirmatory | `results/runs/confirmatory-primary` | 5-fold peptide–strain (`group_key`) | 103.8 s | `ef6f08a` | predictions `a0cfcbbadd0e589c8d507302a4679ff6ec384f2c056a894fd1f9fff0dd922700` |
| Secondary split | `results/runs/confirmatory-secondary-split` | 5-fold peptide (`peptide_key`) | 196.2 s | `ef6f08a` | predictions `d09cfc41d2c4136a446c48ea404069ec909d07423e721ada113bba385f88b768` |
| Secondary analyses | `results/runs/confirmatory-secondary/secondary.json` | primary predictions | 128.9 s | `c73984c` (after H1 ratio fix) | JSON `0852d98987ef30768590fa54e18135c8ec34a12f3986d65e4636bd0a5d153b51` |
| Determinism rerun | `results/runs/confirmatory-primary-repro` | primary | 100.2 s | `c73984c` | predictions identical `a0cfcbbadd0e…922700`; bootstrap and alphas identical |

- `scripts/verify_confirmatory.py` on the primary and secondary-split runs: **17/17 checks passed** each (row order and y match against the rebuilt pool, predictions SHA-256, MAE, ΔMAE, concordance, all bootstrap entries, finite predictions). It rebuilds the pool rows from `load_rows()` because CSV round-trips turn empty condition strings into NaN.
- Environment: Python 3.12.10, macOS-27.2.1-arm64-arm-64bit, CPU-only; `uv.lock` SHA-256 `0ffc35d4734c0cf8d5a20a019ca08a161194f6a17a15ba66e1b21c779c2f90d4`; cache parquet SHA-256 `d58073d13f8dc52f9a441dafd99bdc05e7b434ce093ce5b7c674a0ac51ed5c66`.

## Decisions (frozen rule; `evaluate.h2_decision`)

Primary split, Ridge (H2 model pair M1_ridge / M2_ridge):

| Metric | Value | 95% CI | Holm p | Threshold | Pass |
|---|---|---|---:|---|---|
| H2a ΔMAE (log2 µM) | **0.00852** | [0.00694, 0.01012] | 0.0010 | ≥ 0.10 and CI > 0 | **false** |
| H2b concordance (M2_ridge) | **0.5393** | [0.5196, 0.5587] | 0.0010 | ≥ 0.60 and CI > 0.50 | **false** |

- 4,618 evaluable pairs of 5,321 contrast pairs (703 observed ties excluded); 331 predicted ties among evaluable (scored 0.5).
- **H2 not confirmed** (`H2a_pass = false`, `H2b_pass = false`, `H2_pass = false`, status COMPLETE): statistically detectable (p_holm 0.0010) but below both prespecified practical margins. M0 MAE 1.9246; M1_ridge 1.6664; M2_ridge 1.6579.
- Secondary HistGBM (not in the H2 family): M1 1.4603, M2 1.4300, ΔMAE 0.03027 [0.02780, 0.03269]; concordance 0.6295 [0.6104, 0.6491]; 568 predicted ties.
- Secondary split (peptide key, descriptive): Ridge ΔMAE 0.00720 [0.00545, 0.00888], concordance 0.5380 [0.5183, 0.5573]; HistGBM ΔMAE 0.03247 [0.02979, 0.03515], concordance 0.6209 [0.6015, 0.6397].

Prespecified secondary analyses (`secondary-analyses.json`): contrast-bearing-row ΔMAE 0.0300 [0.0240, 0.0363]; tie-excluded concordance 0.5423 (4,287 scored); within-group R² M2 0.0341; additive within-group condition reference (ACR) ΔMAE 0.00723 all / 0.0410 multi-row, concordance 0.6344, OOB within R² 0.0825; study-ID boundary ΔMAE 0.2249 (study-only MAE 1.5151; concordance 0.5377); naive TE bias −0.0584; 200-permutation null ΔMAE mean 0.00624 (q95 0.00664, p 0.0050), concordance mean 0.5004 (q95 0.5142, p 0.0050). H1: full snapshot 76.43% ≥2-fold, 40.65% ≥4-fold, 324 band moves; confirmatory pool 76.73% [75.08, 78.39], 41.18% [39.29, 42.98], 243 band moves.

## Deviation

`secondary.h1_descriptive` used |log2 y_j − log2 y_i| (floating-point loss of 122 exactly-2-fold pairs, giving 74.6% vs 76.4%); fixed to |log2(mic_j/mic_i)| at commit `c73984c`, unit test added, secondary script rerun; kill-test numbers reproduced exactly. No change to any H2 rule, threshold, model or primary metric. Logged in `research/decision_log.md` 19:20 +07.

## Reproducibility checklist equivalents (publication/checklists/reproducibility.md)

- [x] Working tree clean (`git status` empty) at both run commits `ef6f08a` and `c73984c`; project repo has no remote yet (local git only; private remote planned before H2/release).
- [x] Deterministic rerun: `scripts/run_confirmatory.py --split primary` repeated at `c73984c` reproduced predictions SHA-256 `a0cfcbbadd0e…922700`, all bootstrap outputs and fold alphas exactly.
- [x] Dataset manifest SHA-256 matches the frozen snapshot; row counts asserted against the kill test in `tests/test_harness.py` and reconciled by `scripts/g3_artifacts.py`.
- [x] `uv.lock` unchanged since run (SHA-256 above); Python/platform recorded in metrics.
- [x] Metrics recomputed independently from `predictions.csv` by `scripts/verify_confirmatory.py`: 17/17 checks match stored `metrics.json`.
- [x] All 12 harness tests pass at the current commit (`uv run pytest -q`).

## Files in this directory

- `BASIS.md` — this note
- `primary-metrics.json` — copy of `results/runs/confirmatory-primary/metrics.json`
- `secondary-split-metrics.json` — copy of `results/runs/confirmatory-secondary-split/metrics.json`
- `secondary-analyses.json` — copy of `results/runs/confirmatory-secondary/secondary.json`
- `esm-models-metrics.json` — post-H2 ESM-2 (8M) embedding Ridge models (M1_esm/M2_esm) on primary and secondary splits (same folds, preprocessing, alpha grid).
- `study-id-null.json` — post-H2 capacity-matched permutation null for the study-ID boundary (50 permutations of study labels across groups; null mean −0.191, q95 −0.189, empirical p 0.020 vs observed 0.225).
- `within-group-fe.json` — post-H2 two-way within-group/study fixed-effects additive condition estimator (multi-row ΔMAE 0.0209 [0.0127, 0.0288], concordance 0.624).
- `noise-ceiling-concordance.json` — post-H2 same-condition-spread concordance ceiling (sigma 1.54 log2; ceiling 0.774; M2 Ridge 70%, HistGBM 81%, ACR 82%).
- `qmap-rescore.json` — post-H2 external QMAP E. coli benchmark rescore (5 homology-aware splits, ESM-2 8M Ridge; matched split-0 condition-resolved comparison).
- `esm650m-metrics.json` — post-H2 ESM-2 650M embedding Ridge models on primary split (fixed alpha=10; primary split only).
- `study-disjoint-split.json` — post-H2 O4 study-disjoint 5-fold split by study_id: descriptor and ESM-2 Ridge, 4,094 studies, 4,377 same-fold pairs (3,772 evaluable), cluster bootstrap.
- `acr-bootstrap.json` — post-H2 bootstrap CIs for the prespecified secondary S4 (ACR): multi-row ΔMAE CI [0.0351, 0.0472], concordance CI [0.614, 0.654].
- `benchmark-rescore.json` — post-H2 benchmark rescore: condition-resolved rows (R1), peptide–strain group-mean aggregated labels (R2), standard-condition filtered benchmark (R3).
- `posthoc-review-analyses.json` — post-H2 exploratory robustness analyses (medium+cfu-only model, medium+cfu-recorded subset, study-ID boundary bootstrap CI), added during G5.5 review; not preregistered.
- `logs/` — run logs
- `inputs.sha256` — SHA-256 of the files above plus the frozen inputs (preregistration, READY, vocabulary, uv.lock)
