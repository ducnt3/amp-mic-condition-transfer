# DBAASP v4 condition-transfer benchmark

Frozen benchmark release for the paper *Publication provenance and assay-condition metadata in antimicrobial peptide MIC prediction on DBAASP v4*.

## What this is

The benchmark asks two questions on a frozen DBAASP v4 snapshot (API v4.0.1, fetched 2026-12-28):

1. How large are within-peptide--strain MIC differences among exact-point records, and are they specific to recorded condition contrasts?
2. Does adding recorded assay-condition metadata (medium, inoculum/CFU, salt/serum, ionic strength, pH) improve out-of-fold MIC prediction over an otherwise identical condition-blind model?

The release contains frozen split assignments, baseline out-of-fold predictions, benchmark metadata and provenance hashes. It does **not** redistribute raw DBAASP records or peptide sequences; obtain the snapshot from DBAASP and follow its attribution terms.

## Files

- `metadata.json` - population counts, model list, ranking summaries, Kendall tau, file SHA-256 hashes.
- `folds/primary-group-folds.csv` - confirmatory-pool peptide--strain groups (`group_key`, `peptide_key`, `species`, `fold`); folds are balanced 5-fold group splits (seed 20261229). The 20% development partition is excluded from every confirmatory result.
- `folds/dev-groups.csv` - peptide--strain group keys in the development partition (seed 20261230).
- `folds/study-disjoint-folds.csv` - composite study IDs mapped to publication components (`study_id`, `publication_component`, `fold`) for the 5-fold study-disjoint stress test (seed 20261229); components merge identifiers that share any PubMed token.
- `baselines/primary-predictions.csv.gz` - out-of-fold predictions for M0, M1/M2 Ridge, M1/M2 HistGBM and M1/M2 ESM-2 Ridge on the confirmatory pool, with group, peptide key, species, target `y` (log2 uM MIC), condition fields, primary fold and study fold.
- `baselines/study-disjoint-predictions.csv.gz` - out-of-fold Ridge and ESM-2 predictions on the study-disjoint split.
- `protocol.md` - metric definitions, model specifications and evaluation rules.

## Population

| Quantity | Count |
|---|---:|
| Exact-point rows, full snapshot | 96,604 |
| Exact-point peptide--strain groups, full snapshot | 30,159 |
| Confirmatory-pool rows | 77,278 |
| Confirmatory-pool peptide--strain groups | 68,884 |
| Confirmatory-pool peptides | 14,880 |
| Confirmatory-pool species | 692 |
| Composite study IDs in study-disjoint split | 4,094 |
| Publication components in study-disjoint split | 3,791 |
| Components merging composite identifiers | 122 (8,740 rows) |

## Baseline summarization

- Primary condition-resolved benchmark: 77,278 rows, 68,884 groups, 5,321 condition-contrast pairs (4,618 observed non-tied/evaluable pairs).
- Group-mean-label rescore (R2): 68,884 group labels; 5,208 groups have at least two rows.
- Standard-condition subset (R3): 32,530 rows, 30,863 groups, 337 contrast pairs (297 evaluable).
- Model MAE ranking: R1 and R2 agree exactly (Kendall tau = 1.00); R1 and R2 versus R3 give tau = -0.07.

## How to use

1. Read `metadata.json` and `protocol.md`.
2. Obtain the frozen DBAASP v4 snapshot through the project's data provenance documentation; join on `group_key` as defined in the paper.
3. Use `folds/primary-group-folds.csv` for evaluation; never fit target encodings, scalers or categorical vocabularies on held-out rows.
4. Compare condition-blind and condition-aware predictions on the same folds with Delta-MAE and within-group sign concordance.
5. Report the same-condition control and condition-field coverage alongside any condition contrast result.

## Licence and citation

Code is MIT licensed; derived benchmark tables and predictions are CC BY 4.0; DBAASP data remain subject to DBAASP attribution terms and are not redistributed here. Cite the accompanying paper and DBAASP v4 (Pirtskhalava et al., Nucleic Acids Research 2021, 2024 update).

## Caveats

- `y` is log2 MIC in uM for exact-point rows only; inequality- and range-valued MICs are excluded.
- Condition fields are sparse and partly missing; the same-condition control includes pairs with jointly or one-sided missing fields.
- The benchmark is a single literature-curated database snapshot. QMAP is DBAASP-derived and is not an independent biological replication; DRAMP 4.0 lacks structured condition metadata.
- Baseline predictions are exploratory/post-freeze models, not a claim of state-of-the-art performance.
