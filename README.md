# amp-mic-condition-transfer — reproducibility archive

Measurement study: *Assay-condition metadata and antimicrobial peptide MIC variation: a preregistered DBAASP v4 study* (Duc Nguyen Tien, independent researcher).

- Preregistration v1 (frozen 2026-12-29 19:08 +07; SHA-256 `4ad71e7ab677ab843c91d4ac9a40bf31182def5bec9ec499ce796b6d4e439d57`): `research/timestamps/preregistration-v1-frozen.md`; public deposit https://github.com/ducnt3/amp-mic-condition-transfer-prereg (commit `85efc9e6`).
- Frozen DBAASP v4 snapshot (REST API v4.0.1, 2026-12-28; 25,542 records): raw records are not redistributed; manifest hash `eed694dde53f32050cff55dfe767b000d8828de3186b0884603d6511b778b37d`.
- Code: `src/amp_mic_condition_transfer/` (data parsing, features, models, evaluation, pipeline, secondary analyses), `scripts/` (runners for dev pilot, confirmatory splits, secondary analyses, post-H2 experiments), `tests/` (test harness), `configs/feature_vocab.json`.
- Verified summaries: `results/verified/confirmatory-2026-12-29/` (primary/secondary split metrics, prespecified secondary analyses, ESM-2 embedding experiment, benchmark rescore, study-disjoint split, ACR bootstrap, post-hoc robustness, BASIS.md and inputs.sha256) and `results/verified/design-2026-12-29/` (kill test, dev diagnostics, factor reconciliation, same-condition control, ESM embedding metadata, BASIS.md and inputs.sha256).
- Derived out-of-fold predictions (gzip CSV): `data/derived/oof-predictions/` for the primary split, secondary peptide split, ESM-2 models and study-disjoint split.
- Environment: Python 3.12, dependencies pinned in `uv.lock` (`uv sync`).

## Reproduce main outputs

```bash
uv sync
uv run pytest -q
uv run python scripts/g3_artifacts.py
uv run python scripts/build_paper_assets.py
```

Requires the frozen DBAASP v4 snapshot cache/manifest at `data/cache/parsed_mic_rows.parquet` and the fetch manifest; raw records are obtainable from DBAASP under attribution terms. Post-H2 experiments additionally need `torch`, `transformers` and the local ESM-2 embedding cache (`scripts/build_esm_embeddings.py`).

## Licences and attribution

Code: MIT. Derived results and tables: CC BY 4.0. DBAASP records remain under DBAASP attribution terms; cite Pirtskhalava et al. (NAR 2021) and DBAASP v4 (doi:10.1093/nar/gkag1050). See `LICENSE`.
