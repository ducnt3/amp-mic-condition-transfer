#!/usr/bin/env python3
"""Prespecified confirmatory secondary analyses on primary-split OOF predictions.

Refuses to run without READY. Writes one JSON file; never changes the H2 decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.data import load_rows
from amp_mic_condition_transfer.evaluate import (BOOTSTRAP_SEED, PRED_TIE_TOL, concordance, contrast_pairs,
                                                 mae)
from amp_mic_condition_transfer.features import load_vocab
from amp_mic_condition_transfer.models import BaseFeatures
from amp_mic_condition_transfer.pipeline import _check_ready
from amp_mic_condition_transfer.secondary import (N_FOLDS, PERM_SEED, PERMUTATIONS, additive_condition_reference,
                                                   bootstrap_subset_delta, concordance_excl_pred_ties,
                                                   h1_descriptive, naive_te_diagnostic, permutation_null,
                                                   study_boundary, within_group_r2)
from amp_mic_condition_transfer.splits import SEED, assign_group_folds, dev_partition


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary-dir", required=True, help="directory of the primary confirmatory run")
    ap.add_argument("--out", default="results/runs/confirmatory-secondary/secondary.json")
    ap.add_argument("--permutations", type=int, default=PERMUTATIONS)
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()

    ready_sha = _check_ready()
    t0 = time.time()
    prim = Path(args.primary_dir)
    pred = pd.read_csv(prim / "predictions.csv")
    metrics = json.loads((prim / "metrics.json").read_text())
    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, vocab)
    if len(pred) != base.n or not np.allclose(pred["y"].to_numpy(dtype=float), base.y):
        raise ValueError("predictions.csv does not match the confirmatory pool rows")
    fold = assign_group_folds(base.group, seed=SEED, n_folds=N_FOLDS)
    y = base.y
    p1 = pred["pred_M1_ridge"].to_numpy(dtype=float)
    p2 = pred["pred_M2_ridge"].to_numpy(dtype=float)
    if not (np.isfinite(p1).all() and np.isfinite(p2).all()):
        raise ValueError("non-finite primary predictions")
    folds_info = sorted(metrics["folds"], key=lambda x: x["fold"])
    m1_alphas = [float(x["M1_ridge"]["alpha"]) for x in folds_info]
    m2_alphas = [float(x["M2_ridge"]["alpha"]) for x in folds_info]
    pairs = contrast_pairs(base.rows)
    groups = base.group
    vc = pd.Series(groups).value_counts()
    multi = np.isin(groups, vc[vc >= 2].index)

    out = {
        "mode": "confirmatory_secondary_primary_split",
        "primary_dir": str(prim),
        "primary_metrics_sha256": hashlib.sha256((prim / "metrics.json").read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256((prim / "predictions.csv").read_bytes()).hexdigest(),
        "ready_sha256": ready_sha,
        "n_rows": int(base.n), "n_groups": int(pd.Series(groups).nunique()),
        "n_multi_row_groups": int((vc >= 2).sum()), "n_rows_multi_row_groups": int(multi.sum()),
        "n_pairs": int(len(pairs)),
        "observed": {
            "M1_mae": mae(y, p1), "M2_mae": mae(y, p2), "delta_mae": mae(y, p1) - mae(y, p2),
            "M2_concordance": concordance(y, p2, pairs)[0],
            "M2_n_evaluable": concordance(y, p2, pairs)[1],
        },
        "H1_descriptive_full_exact_point": h1_descriptive(ex, draws=args.draws, seed=BOOTSTRAP_SEED),
        "H1_descriptive_confirmatory_pool": h1_descriptive(base.rows, draws=args.draws, seed=BOOTSTRAP_SEED),
        "S1_contrast_rows_delta_mae": bootstrap_subset_delta(groups, y, p1, p2, multi, draws=args.draws, seed=BOOTSTRAP_SEED),
        "S2_tie_excluded_concordance": {
            **concordance_excl_pred_ties(y, p2, pairs),
            "n_observed_ties": int((y[pairs[:, 1]] - y[pairs[:, 0]] == 0).sum()) if len(pairs) else 0,
            "n_pred_ties_among_evaluable": int(np.sum((y[pairs[:, 1]] - y[pairs[:, 0]] != 0) &
                                                      (np.abs(p2[pairs[:, 1]] - p2[pairs[:, 0]]) <= PRED_TIE_TOL))) if len(pairs) else 0,
            "pred_tie_tol_log2": PRED_TIE_TOL,
        },
        "S3_within_group_r2_multi_row": {
            "n_rows": int(multi.sum()),
            "R2_within_M1": within_group_r2(y, p1, groups, multi),
            "R2_within_M2": within_group_r2(y, p2, groups, multi),
        },
        "S4_additive_condition_reference": additive_condition_reference(base, y, fold, p1),
        "S5_study_id_boundary": study_boundary(base, y, fold, p1, m1_alphas),
        "S6_naive_te_diagnostic": naive_te_diagnostic(base, y, fold, p1, m1_alphas),
    }
    if args.permutations > 0:
        out["S8_permutation_null"] = permutation_null(
            base, y, fold, p1, m2_alphas, out["observed"]["delta_mae"], out["observed"]["M2_concordance"],
            permutations=args.permutations, seed=PERM_SEED,
        )
    out["runtime_seconds"] = round(time.time() - t0, 1)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: out[k] for k in ("n_rows", "n_groups", "n_pairs", "observed", "runtime_seconds")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
