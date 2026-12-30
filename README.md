# amp-mic-condition-transfer — reproducibility archive

Measurement study: *Publication provenance and assay-condition metadata in antimicrobial peptide MIC prediction on DBAASP v4* (Duc Nguyen Tien, independent researcher).

- Preregistration v1 (frozen 2026-12-29 19:08 +07; SHA-256 `4ad71e7ab677ab843c91d4ac9a40bf31182def5bec9ec499ce796b6d4e439d57`): `research/timestamps/preregistration-v1-frozen.md`; public deposit https://github.com/ducnt3/amp-mic-condition-transfer-prereg (commit `85efc9e6`).
- Frozen DBAASP v4 snapshot (REST API v4.0.1, 2026-12-28; 25,542 records): raw records are not redistributed; manifest hash `eed694dde53f32050cff55dfe767b000d8828de3186b0884603d6511b778b37d`.
- Code: `src/amp_mic_condition_transfer/` (data parsing, features, models, evaluation, pipeline, secondary analyses), `scripts/` (runners for dev pilot, confirmatory splits, secondary analyses, post-freeze experiments), `tests/` (test harness), `configs/feature_vocab.json`.
- Reusable benchmark package: `benchmark/` (frozen group and publication-component folds, baseline out-of-fold predictions, benchmark card, protocol and metadata; raw DBAASP records and sequences not redistributed).
- Verified summaries: `results/verified/confirmatory-2026-12-29/` (primary/secondary split metrics, prespecified secondary analyses, ESM-2 8M/650M experiments, benchmark rescore, study-disjoint split, ACR bootstrap, post-hoc robustness, QMAP rescore, study-ID null, noise reference, within-group FE, mixed-effects model, BATTLE-AMP rescore, DRAMP audit, dedup sensitivity, benchmark package metadata, BASIS.md and inputs.sha256) and `results/verified/design-2026-12-29/` (kill test, dev diagnostics, factor reconciliation, same-condition control, ESM embedding metadata, BASIS.md and inputs.sha256).
- Derived out-of-fold predictions (gzip CSV): `data/derived/oof-predictions/` for the primary split, secondary peptide split, ESM-2 models and study-disjoint split.
- Decision history: `research/decision_log.md`.
- Environment: Python 3.12, dependencies pinned in `uv.lock` (`uv sync`).

## Reproduce main outputs

```bash
uv sync
uv run pytest -q
uv run python scripts/g3_artifacts.py
uv run python scripts/build_paper_assets.py
uv run python scripts/check_paper_numbers.py
```

Requires the frozen DBAASP v4 snapshot cache/manifest at `data/cache/parsed_mic_rows.parquet` and the fetch manifest; raw records are obtainable from DBAASP under attribution terms. Post-freeze experiments additionally need `torch`, `transformers`, `statsmodels` and the local ESM-2 embedding cache (`scripts/build_esm_embeddings.py`).

## Licences and attribution

Code: MIT. Derived results and tables: CC BY 4.0. DBAASP records remain under DBAASP attribution terms; cite Pirtskhalava et al. (NAR 2021) and DBAASP v4 (doi:10.1093/nar/gkag1050). See `LICENSE`.
