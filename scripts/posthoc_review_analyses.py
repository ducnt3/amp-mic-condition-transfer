#!/usr/bin/env python3
"""Post-H2 robustness analyses requested during G5.5 review (exploratory, not preregistered).

A. Medium+inoculum-only condition model (high-coverage fields) vs M1 on the primary folds, and the
   subset of rows where medium and cfu are recorded (M1, M2 full, M2 medium+cfu; concordance).
B. Cluster-bootstrap 95% CI for the study-ID boundary delta-MAE (S5), group resampling, seed 20261229.
Outputs results/verified/confirmatory-2026-12-29/posthoc-review-analyses.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.data import load_rows
from amp_mic_condition_transfer.evaluate import BOOTSTRAP_SEED, concordance, contrast_pairs, mae
from amp_mic_condition_transfer.features import load_vocab
from amp_mic_condition_transfer.models import BaseFeatures, strain_target_encoding
from amp_mic_condition_transfer.secondary import bootstrap_subset_delta
from amp_mic_condition_transfer.splits import SEED, assign_group_folds, dev_partition

OUT = Path(__file__).resolve().parents[1] / "results" / "verified" / "confirmatory-2026-12-29" / "posthoc-review-analyses.json"


def fit_ridge_cols(base, fold, cols):
    p = np.full(base.n, np.nan)
    alphas = []
    for f in range(5):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        te_tr = strain_target_encoding(base.strain[tr], base.species[tr], base.y[tr], base.strain[tr], base.species[tr], k=10.0)
        te_va = strain_target_encoding(base.strain[tr], base.species[tr], base.y[tr], base.strain[va], base.species[va], k=10.0)

        def mat(idx, te, med=None):
            X = base.X.iloc[idx][cols].to_numpy(float)
            m = np.nanmedian(X, axis=0) if med is None else med
            m = np.where(np.isnan(m), 0.0, m)
            ind = np.where(np.isnan(X))
            X[ind] = m[ind[1]]
            return np.hstack([te.reshape(-1, 1), X]), m

        Xtr, med = mat(tr, te_tr)
        Xva, _ = mat(va, te_va, med)
        inner = assign_group_folds(base.group[tr], seed=SEED, n_folds=5)
        best, bm = None, 1e18
        for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
            errs = []
            for k in range(5):
                itr, iva = np.where(inner != k)[0], np.where(inner == k)[0]
                te_i = strain_target_encoding(base.strain[tr[itr]], base.species[tr[itr]], base.y[tr[itr]], base.strain[tr[itr]], base.species[tr[itr]], k=10.0)
                te_iv = strain_target_encoding(base.strain[tr[itr]], base.species[tr[itr]], base.y[tr[itr]], base.strain[tr[iva]], base.species[tr[iva]], k=10.0)
                A, mm = mat(tr[itr], te_i)
                B, _ = mat(tr[iva], te_iv, mm)
                s2 = StandardScaler().fit(A)
                A, B = s2.transform(A), s2.transform(B)
                m = Ridge(alpha=alpha, solver="cholesky").fit(A, base.y[tr[itr]])
                errs.append(float(np.mean((base.y[tr[iva]] - m.predict(B)) ** 2)))
            mse = float(np.mean(errs))
            if mse < bm:
                bm, best = mse, alpha
        sc = StandardScaler().fit(Xtr)
        m = Ridge(alpha=best, solver="cholesky").fit(sc.transform(Xtr), base.y[tr])
        p[va] = m.predict(sc.transform(Xva))
        alphas.append(best)
    return p, alphas


def main() -> int:
    t0 = time.time()
    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, vocab)
    fold = assign_group_folds(base.group, seed=SEED, n_folds=5)
    pred = pd.read_csv("results/runs/confirmatory-primary/predictions.csv")
    p1 = pred["pred_M1_ridge"].to_numpy(float)
    p2 = pred["pred_M2_ridge"].to_numpy(float)
    pairs = contrast_pairs(base.rows)

    # A. medium + cfu only (high coverage)
    cols_min = [c for c in base.cols["cond"] if (c in base.blind_cols) or c.startswith("medium_") or c.startswith("cfu_")]
    pmin, alphas_min = fit_ridge_cols(base, fold, cols_min)
    med_p = base.rows["medium"].fillna("").str.strip().ne("").to_numpy()
    cfu_p = base.rows["cfu"].fillna("").str.strip().ne("").to_numpy()
    mask = med_p & cfu_p
    pairs_sub = pairs[mask[pairs[:, 0]] & mask[pairs[:, 1]]]
    cov = {
        "description": "post-H2 exploratory: high-coverage fields (medium+cfu) model, and rows where medium and cfu are recorded",
        "medium_cfu_only_model": {"n_features": len(cols_min), "alphas_by_fold": alphas_min,
                                  "mae": mae(base.y, pmin), "delta_mae_vs_M1": mae(base.y, p1) - mae(base.y, pmin),
                                  "concordance": concordance(base.y, pmin, pairs)[0],
                                  "n_pairs_evaluable": concordance(base.y, pmin, pairs)[1]},
        "subset_medium_cfu_recorded": {
            "n_rows": int(mask.sum()), "n_pairs": int(len(pairs_sub)),
            "M1_mae": mae(base.y[mask], p1[mask]), "M2_full_mae": mae(base.y[mask], p2[mask]),
            "M2_medium_cfu_mae": mae(base.y[mask], pmin[mask]),
            "delta_mae_full_vs_M1": mae(base.y[mask], p1[mask]) - mae(base.y[mask], p2[mask]),
            "delta_mae_medium_cfu_vs_M1": mae(base.y[mask], p1[mask]) - mae(base.y[mask], pmin[mask]),
            "M2_full_concordance": concordance(base.y, p2, pairs_sub)[0],
            "M2_full_n_evaluable": concordance(base.y, p2, pairs_sub)[1],
            "M2_medium_cfu_concordance": concordance(base.y, pmin, pairs_sub)[0],
            "M2_medium_cfu_n_evaluable": concordance(base.y, pmin, pairs_sub)[1],
        },
    }

    # B. study-ID boundary bootstrap CI
    metrics = json.loads(Path("results/verified/confirmatory-2026-12-29/primary-metrics.json").read_text())
    m1_alphas = [float(x["M1_ridge"]["alpha"]) for x in sorted(metrics["folds"], key=lambda x: x["fold"])]
    study_pred = np.full(base.n, np.nan)
    for f in range(5):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        ones_tr = np.array(["all"] * len(tr))
        ones_va = np.array(["all"] * len(va))
        te_tr = strain_target_encoding(base.study[tr], ones_tr, base.y[tr], base.study[tr], ones_tr, k=10.0)
        te_va = strain_target_encoding(base.study[tr], ones_tr, base.y[tr], base.study[va], ones_va, k=10.0)
        Xtr = base.X.iloc[tr][base.blind_cols].to_numpy(float)
        Xva = base.X.iloc[va][base.blind_cols].to_numpy(float)
        A = np.hstack([te_tr.reshape(-1, 1), Xtr])
        B = np.hstack([te_va.reshape(-1, 1), Xva])
        med = np.nanmedian(A, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        for X in (A, B):
            ind = np.where(np.isnan(X))
            X[ind] = med[ind[1]]
        sc = StandardScaler().fit(A)
        m = Ridge(alpha=m1_alphas[f], solver="cholesky").fit(sc.transform(A), base.y[tr])
        study_pred[va] = m.predict(sc.transform(B))
    boot = bootstrap_subset_delta(base.group, base.y, p1, study_pred, np.ones(base.n, dtype=bool),
                                  draws=2000, seed=BOOTSTRAP_SEED)
    sb = {
        "description": "post-H2 exploratory: study-ID boundary (M1 + train-only study TE, k=10, M1 fold alpha) with cluster bootstrap CI",
        "M1_plus_study_mae": mae(base.y, study_pred),
        "M1_mae": mae(base.y, p1),
        "delta_mae_M1_minus_M1study": mae(base.y, p1) - mae(base.y, study_pred),
        "bootstrap": {"observed": boot["observed"], "ci_lo": boot["ci_lo"], "ci_hi": boot["ci_hi"],
                      "p_one_sided_vs_0": boot["p_one_sided"], "n_rows": boot["n_rows"], "n_groups": boot["n_groups"],
                      "draws": boot["draws"], "seed": boot["seed"]},
    }
    out = {"coverage_model": cov, "study_boundary_bootstrap": sb, "runtime_seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1)[:2500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
