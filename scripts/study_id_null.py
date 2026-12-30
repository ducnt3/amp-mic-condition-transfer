#!/usr/bin/env python3
"""Post-H2 capacity-matched null for the study-ID boundary: permute study labels across peptide-strain
groups (preserving study sizes), refit M1 + permuted study-ID target encoding with M1 fold alpha and
the primary 5-fold group split; report null delta-MAE distribution. Output: results/verified/confirmatory-2026-12-29/study-id-null.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.evaluate import mae  # noqa: E402
from amp_mic_condition_transfer.features import load_vocab  # noqa: E402
from amp_mic_condition_transfer.models import BaseFeatures, strain_target_encoding  # noqa: E402
from amp_mic_condition_transfer.splits import SEED, assign_group_folds, dev_partition  # noqa: E402

OUT = PROJECT / "results" / "verified" / "confirmatory-2026-12-29" / "study-id-null.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutations", type=int, default=50)
    args = ap.parse_args()
    t0 = time.time()
    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, vocab)
    fold = assign_group_folds(base.group, seed=SEED, n_folds=5)
    pred = pd.read_csv(PROJECT / "results" / "runs" / "confirmatory-primary" / "predictions.csv")
    p1 = pred["pred_M1_ridge"].to_numpy(float)
    obs_study_mae = 1.4415412293818017  # verified S5 M1+study MAE
    obs_delta = mae(base.y, p1) - obs_study_mae
    metrics = json.loads((PROJECT / "results" / "verified" / "confirmatory-2026-12-29" / "primary-metrics.json").read_text())
    m1_alphas = [float(x["M1_ridge"]["alpha"]) for x in sorted(metrics["folds"], key=lambda x: x["fold"])]
    # group -> study mapping (groups are pure within study? take first)
    gdf = pd.DataFrame({"group_key": base.group, "study_id": base.study})
    group_study = gdf.groupby("group_key")["study_id"].first()
    groups = group_study.index.to_numpy()
    studies = group_study.to_numpy()
    rng = np.random.default_rng(20261231)
    n_perm = args.permutations
    null = []
    Xblind = base.X[base.blind_cols].to_numpy(float)
    for it in range(n_perm):
        perm_studies = rng.permutation(studies)
        g2s = dict(zip(groups, perm_studies))
        pseudo = np.array([g2s[g] for g in base.group])
        preds = np.full(base.n, np.nan)
        for f in range(5):
            tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
            ones_tr = np.array(["all"] * len(tr)); ones_va = np.array(["all"] * len(va))
            te_tr = strain_target_encoding(pseudo[tr], ones_tr, base.y[tr], pseudo[tr], ones_tr, k=10.0)
            te_va = strain_target_encoding(pseudo[tr], ones_tr, base.y[tr], pseudo[va], ones_va, k=10.0)
            A = np.hstack([te_tr.reshape(-1, 1), Xblind[tr]])
            B = np.hstack([te_va.reshape(-1, 1), Xblind[va]])
            med = np.nanmedian(A, axis=0); med = np.where(np.isnan(med), 0.0, med)
            for M in (A, B):
                ind = np.where(np.isnan(M)); M[ind] = med[ind[1]]
            sc = StandardScaler().fit(A)
            model = Ridge(alpha=m1_alphas[f], solver="cholesky").fit(sc.transform(A), base.y[tr])
            preds[va] = model.predict(sc.transform(B))
        null.append(float(mae(base.y, p1) - mae(base.y, preds)))
    arr = np.array(null)
    out = {"description": f"post-H2 capacity-matched null: study labels permuted across peptide-strain groups ({n_perm} permutations, seed 20261231), M1 + pseudo-study target encoding with M1 fold alpha",
           "observed_study_id_delta_mae": obs_delta, "null_mean": float(arr.mean()), "null_sd": float(arr.std()),
           "null_q95": float(np.quantile(arr, 0.95)), "n_permutations": n_perm,
           "p_empirical": float((1 + np.sum(arr >= obs_delta)) / (n_perm + 1)),
           "runtime_seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
