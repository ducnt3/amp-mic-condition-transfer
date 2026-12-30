# Basis note: design evidence 2026-12-29 (amp-mic-condition-transfer)

Promoted 2026-12-29 19:26 (+07, system clock). These are frozen pre-confirmatory evidence files used to generate paper numbers that are not in the confirmatory result files.

- `kill-test-results.json` — frozen kill test on the full DBAASP v4 snapshot (protocol SHA-256 `60e82d84ee97fc6719bde463cd2dc13d7029862ff24951f4955fed3cad4a06dd`, commit `4d88149`; result SHA-256 `9ddff1dca5ca0cdff19fb9091d239ce931be1edd37e19cebb4d004e7afcc30e9`, identical to `../invention-engine/pilots/inv-0080-amp-mic-condition-transfer/kill_test_results.json`).
- `dev-pilot-metrics.json` — dev-partition pilot v3a (`results/runs/pilot-dev-v3a/dev_metrics.json`; predictions SHA-256 `ea3f5c4a…6973d`; exploratory, disjoint from the confirmatory pool). Disjoint from the confirmatory pool; exploratory only.
- `dev-diagnostics.json` — dev-partition variance, additive reference, study-ID boundary, permutation-null and target-encoding diagnostics (`results/runs/dev-ceiling/ceiling.json`; exploratory, 60 permutations).
- `same-condition-control.json` — post-H2 same-condition control computed from the frozen snapshot (condition-contrast vs identical-condition within-group pairs; cluster bootstrap 2,000 draws, seed 20261229). Added during G5.5 review; exploratory/post-H2, not preregistered.
- `esm2-8m-embeddings-meta.json` — post-H2 metadata for the frozen ESM-2 (8M) mean-pooled embeddings of all 15,459 exact-point peptides (model `facebook/esm2_t6_8M_UR50D`; embedding parquet cached locally and hashed in the meta file).
- `esm2-650m-embeddings-meta.json` — post-H2 metadata for frozen ESM-2 650M mean-pooled embeddings (1280-dim; `facebook/esm2_t33_650M_UR50D`; embedding file SHA-256 `70dd4414…db1a`).
- `g3-artifacts.json` — row reconciliation against the kill test, feature/vocabulary counts and split sizes (`results/runs/g3-artifacts/artifacts.json`).

The confirmatory results are in `../confirmatory-2026-12-29/`.
