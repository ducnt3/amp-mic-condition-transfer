# Evaluation protocol

## Units and target

Each row is an exact-point MIC record converted to uM; target `y = log2(MIC_uM)`. Rows with range or inequality concentrations are excluded from the primary benchmark. A peptide--strain group is defined by the peptide key (sequence, N-terminus, C-terminus) and normalised strain name.

## Primary split (R1)

Balanced 5-fold group cross-validation on `group_key` (seed 20261229): all rows of a peptide--strain group are in one fold. The development partition (20% of groups, seed 20261230) is excluded from every confirmatory metric. Out-of-fold predictions are scored as:

- **MAE** in log2 uM.
- **Delta-MAE** = MAE(condition-blind M1) - MAE(condition-aware M2).
- **Within-group sign concordance**: for every unordered condition-contrast pair in the same group, exclude pairs with equal observed MIC; pairs whose predicted difference is <= 1e-9 log2 uM score 0.5 (half credit); otherwise score 1 if signs agree and 0 if not. Condition-contrast pairs: medium, salt, CFU or ionic strength both present and unequal, or both pH values present and differ by at least 0.5.

## Condition-blind and condition-aware models

- **M0**: training-fold mean.
- **M1**: seven peptide descriptors (length, molecular weight, charge at pH 7, GRAVY, aromatic fraction, hydrophobic fraction, isoelectric point), 51-level species one-hot, and train-only smoothed strain target encoding (k=10, nested species/global fallback).
- **M2**: M1 plus medium one-hot, salt/serum one-hot, CFU and missing indicator, ionic strength and missing indicator, pH and missing indicator.
- Categorical vocabularies are built without labels. Numeric missing values use training-fold medians. Ridge uses the fixed alpha grid (0.1, 1, 10, 100, 1,000, 10,000) selected by inner 5-fold grouped CV; HistGBM uses fixed hyperparameters (300 iterations, learning rate 0.05, 31 leaves, min 20 per leaf, L2 1.0, seed 20261229). ESM-2 baselines use frozen mean-pooled embeddings (8M: 320-d; 650M: 1280-d; 650M fixed alpha=10 on the primary split).

## Alternative benchmark regimes

- **R2 group-mean labels**: average target and predictions within each peptide--strain group. Values are on the group-mean population and are not directly comparable to row-level R1 values.
- **R3 standard-condition filter**: medium in {MHB, CAMHB}, CFU in [1e5, 1e6], salt empty, pH missing. Evaluate full-trained and retrained models.
- **Study-disjoint split**: 5 folds grouped by publication component (`study_id` strings merged when they share any PubMed/identifier token); all rows of a component stay in one fold; concordance uses only contrast pairs whose rows fall in the same held-out fold and uncertainty resamples publication components.
- **Published predictors**: BATTLE-AMP frozen supplementary predictions are sequence-only; rescoring requires matching sequence order from BATTLE-AMP's filtered strain tables and is a protocol audit, not independent validation.

## Uncertainty and reporting

Cluster-bootstrap 95% CIs resample peptide--strain groups with replacement (2,000 draws, seed 20261229). Report sample sizes (rows, groups, evaluable pairs) with every estimate. No threshold or hypothesis decision is attached to this benchmark release; the confirmatory H2 thresholds are defined in the paper's preregistration.
