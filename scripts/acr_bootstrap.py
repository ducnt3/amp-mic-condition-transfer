#!/usr/bin/env python3
"""Post-H2 uncertainty for the additive within-group condition reference (ACR, S4).

Recomputes the prespecified ACR predictions on the primary split and reports cluster-bootstrap
95% CIs for multi-row delta-MAE (M1 - ACR) and ACR concordance. Output:
results/verified/confirmatory-2026-12-29/acr-bootstrap.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.evaluate import (BOOTSTRAP_SEED, cluster_bootstrap, concordance, contrast_pairs, mae)  # noqa: E402
from amp_mic_condition_transfer.features import load_vocab  # noqa: E402
from amp_mic_condition_transfer.models import BaseFeatures  # noqa: E402
from amp_mic_condition_transfer.secondary import (ACR_ALPHA_GRID, INNER_FOLDS, N_FOLDS, _impute_scale)  # noqa: E402
from amp_mic_condition_transfer.splits import SEED, assign_group_folds, dev_partition  # noqa: E402

OUT = PROJECT / "results" / "verified" / "confirmatory-2026-12-29" / "acr-bootstrap.json"


def main() -> int:
    t0 = time.time()
    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, vocab)
    fold = assign_group_folds(base.group, seed=SEED, n_folds=N_FOLDS)
    pred = pd.read_csv(PROJECT / "results" / "runs" / "confirmatory-primary" / "predictions.csv")
    p1 = pred["pred_M1_ridge"].to_numpy(float)
    ccols = [c for c in base.cond_cols if c not in base.blind_cols]
    Xc = base.X[ccols].to_numpy(dtype=np.float64)
    n = len(base.y)
    c_hat = np.full(n, np.nan)
    for f in range(N_FOLDS):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        tr_df = pd.DataFrame({"y": base.y[tr], "g": base.group[tr]})
        gy = tr_df.groupby("g")["y"].transform("mean").to_numpy()
        Xtr_raw = pd.DataFrame(Xc[tr], columns=ccols)
        Xtr_raw["g"] = base.group[tr]
        Xtr_dem = Xc[tr] - Xtr_raw.groupby("g").transform("mean").to_numpy()
        ytr_dem = base.y[tr] - gy
        inner = assign_group_folds(base.group[tr], seed=SEED, n_folds=INNER_FOLDS)
        best, bm = None, 1e18
        for alpha in ACR_ALPHA_GRID:
            errs = []
            for k in range(INNER_FOLDS):
                itr, iva = inner != k, inner == k
                A, B = _impute_scale(Xtr_dem[itr].copy(), Xtr_dem[iva].copy())
                m = Ridge(alpha=alpha, solver="cholesky", fit_intercept=True).fit(A, ytr_dem[itr])
                errs.append(float(np.mean((ytr_dem[iva] - m.predict(B)) ** 2)))
            mse = float(np.mean(errs))
            if mse < bm:
                bm, best = mse, alpha
        A, B = _impute_scale(Xtr_dem.copy(), Xc[va].copy())
        m = Ridge(alpha=best, solver="cholesky", fit_intercept=True).fit(A, ytr_dem)
        pv = m.predict(B)
        vdf = pd.DataFrame({"p": pv, "g": base.group[va]})
        c_hat[va] = pv - vdf.groupby("g")["p"].transform("mean").to_numpy()
    acr = p1 + c_hat
    pairs = contrast_pairs(base.rows)
    vc = pd.Series(base.group).value_counts()
    multi = np.isin(base.group, vc[vc >= 2].index)
    # bootstrap subset delta on multi-row rows
    g = base.group[multi]; yy = base.y[multi]; a = p1[multi]; b = acr[multi]
    uniq, inv = np.unique(g, return_inverse=True)
    ng = len(uniq)
    cnt = np.bincount(inv, minlength=ng).astype(float)
    a1 = np.bincount(inv, weights=np.abs(yy - a), minlength=ng)
    a2 = np.bincount(inv, weights=np.abs(yy - b), minlength=ng)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    d = []
    done = 0
    while done < 2000:
        k = min(250, 2000 - done)
        c = rng.multinomial(ng, np.full(ng, 1.0 / ng), size=k).astype(float)
        nr = c @ cnt
        d.append((c @ a1) / nr - (c @ a2) / nr)
        done += k
    d = np.concatenate(d)
    obs = float(np.mean(np.abs(yy - a)) - np.mean(np.abs(yy - b)))
    # concordance bootstrap for ACR
    boot = cluster_bootstrap(base.group, base.y, {"M1": p1, "M2": acr}, pairs, draws=2000, seed=BOOTSTRAP_SEED)
    out = {
        "description": "post-H2 uncertainty for prespecified secondary S4 (ACR) on primary split",
        "acr_all_mae": mae(base.y, acr), "acr_multi_mae": mae(yy, b), "m1_multi_mae": mae(yy, a),
        "multi_row_delta_mae": {"observed": obs, "ci_lo": float(np.quantile(d, 0.025)), "ci_hi": float(np.quantile(d, 0.975)),
                                "p_one_sided": float((1 + float(np.sum(d <= 0))) / (len(d) + 1)), "n_rows": int(multi.sum()), "n_groups": int(ng)},
        "acr_concordance": {"observed": concordance(base.y, acr, pairs)[0], "n_evaluable": concordance(base.y, acr, pairs)[1],
                            **{k: boot["models"]["M2"]["concordance"][k] for k in ("ci_lo", "ci_hi", "p_one_sided", "n_pred_tied_among_evaluable", "n_obs_tied")}},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
