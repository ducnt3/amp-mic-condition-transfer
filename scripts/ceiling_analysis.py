#!/usr/bin/env python3
"""Dev-partition ceiling, null and boundary diagnostics (exploratory; never touches the
confirmatory pool)."""
import argparse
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
from amp_mic_condition_transfer.evaluate import concordance, contrast_pairs, mae
from amp_mic_condition_transfer.features import load_vocab
from amp_mic_condition_transfer.models import BaseFeatures, FoldRunner, strain_target_encoding
from amp_mic_condition_transfer.splits import assign_group_folds, dev_partition

PILOT_FOLDS = 4
SEED = 20261229
ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


def dev_rows():
    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    dev = ex[dev_partition(ex["group_key"])].reset_index(drop=True)
    return dev, vocab


def cond_extra_cols(base):
    return [c for c in base.cond_cols if c not in base.blind_cols]


def impute_scale(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    ind = np.where(np.isnan(Xtr)); Xtr[ind] = med[ind[1]]
    ind = np.where(np.isnan(Xte)); Xte[ind] = med[ind[1]]
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def ridge_cv_alpha(X, y, groups):
    folds = assign_group_folds(groups, seed=SEED, n_folds=5)
    best, best_mse = None, None
    for alpha in ALPHA_GRID:
        errs = []
        for f in range(5):
            tr, va = folds != f, folds == f
            Xtr, Xva = impute_scale(X[tr], X[va])
            m = Ridge(alpha=alpha, solver="cholesky").fit(Xtr, y[tr])
            errs.append(np.mean((y[va] - m.predict(Xva)) ** 2))
        mse = float(np.mean(errs))
        if best_mse is None or mse < best_mse:
            best, best_mse = alpha, mse
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/runs/dev-ceiling/ceiling.json")
    ap.add_argument("--permutations", type=int, default=20)
    args = ap.parse_args()
    t0 = time.time()
    dev, vocab = dev_rows()
    base = BaseFeatures(dev, vocab)
    y = base.y
    n = base.n
    out = {"n_dev_rows": int(n), "n_dev_groups": int(pd.Series(base.group).nunique())}

    # ---- A. variance decomposition (exact-point rows, dev partition)
    dfv = pd.DataFrame({"y": y, "g": base.group})
    gm = dfv.groupby("g")["y"].transform("mean")
    grand = float(y.mean())
    ss_tot = float(((y - grand) ** 2).sum())
    ss_between = float(((gm - grand) ** 2).sum())
    ss_within = float(((y - gm) ** 2).sum())
    sizes = dfv.groupby("g")["y"].size()
    multi = sizes[sizes >= 2].index
    dfm = dfv[dfv["g"].isin(multi)]
    gmm = dfm.groupby("g")["y"].transform("mean")
    out["variance"] = {
        "sd_total": float(np.sqrt(ss_tot / n)),
        "sd_between": float(np.sqrt(ss_between / n)),
        "sd_within": float(np.sqrt(ss_within / n)),
        "share_between": ss_between / ss_tot,
        "share_within": ss_within / ss_tot,
        "n_multi_groups": int(len(multi)),
        "n_rows_in_multi_groups": int(len(dfm)),
        "within_share_multi_groups": float(((dfm["y"] - gmm) ** 2).sum() / ((dfm["y"] - dfm["y"].mean()) ** 2).sum()),
    }

    # ---- B. condition model on within-group demeaned rows (OOF, 4 group folds)
    ccols = cond_extra_cols(base)
    Xcond = base.X[ccols].to_numpy(dtype=np.float64)
    dev_fold = assign_group_folds(base.group, seed=SEED, n_folds=PILOT_FOLDS)
    c_hat_centered = np.full(n, np.nan)
    y_dem = np.full(n, np.nan)
    alpha_by_fold = []
    for f in range(PILOT_FOLDS):
        tr = np.where(dev_fold != f)[0]
        va = np.where(dev_fold == f)[0]
        # group means inside train
        tr_df = pd.DataFrame({"y": y[tr], "g": base.group[tr]})
        gy = tr_df.groupby("g")["y"].transform("mean").to_numpy()
        Xtr_raw = pd.DataFrame(Xcond[tr], columns=ccols)
        Xtr_raw["g"] = base.group[tr]
        gX = Xtr_raw.groupby("g").transform("mean").to_numpy()
        Xtr_dem = Xcond[tr] - gX
        ytr_dem = y[tr] - gy
        # alpha via inner grouped CV on demeaned rows
        inner = assign_group_folds(base.group[tr], seed=SEED, n_folds=5)
        best, best_mse = None, None
        for alpha in ALPHA_GRID:
            errs = []
            for k in range(5):
                itr, iva = inner != k, inner == k
                A, B = impute_scale(Xtr_dem[itr], Xtr_dem[iva])
                m = Ridge(alpha=alpha, solver="cholesky", fit_intercept=True).fit(A, ytr_dem[itr])
                errs.append(np.mean((ytr_dem[iva] - m.predict(B)) ** 2))
            mse = float(np.mean(errs))
            if best_mse is None or mse < best_mse:
                best, best_mse = alpha, mse
        alpha_by_fold.append(best)
        A, B = impute_scale(Xtr_dem, Xcond[va])
        m = Ridge(alpha=best, solver="cholesky", fit_intercept=True).fit(A, ytr_dem)
        pred = m.predict(B)
        # center predictions within each validation group; demean observed y within group
        vdf = pd.DataFrame({"p": pred, "y": y[va], "g": base.group[va]})
        pm = vdf.groupby("g")["p"].transform("mean").to_numpy()
        c_hat_centered[va] = pred - pm
        y_dem[va] = vdf["y"].to_numpy() - vdf.groupby("g")["y"].transform("mean").to_numpy()
    ss_res = float(((y_dem - c_hat_centered) ** 2).sum())
    ss_tot_w = float((y_dem ** 2).sum())
    out["condition_within_model"] = {
        "oob_r2_within": 1.0 - ss_res / ss_tot_w,
        "alphas": alpha_by_fold,
        "n_condition_features": len(ccols),
    }

    # ---- C. between-group condition model: group means explained by condition means (OOF by group fold)
    gdf = pd.DataFrame({"y": y, "g": base.group})
    gmean_y = gdf.groupby("g")["y"].mean()
    gidx = {g: i for i, g in enumerate(gmean_y.index)}
    C = pd.DataFrame(Xcond, columns=ccols)
    C["g"] = base.group
    gmean_C = C.groupby("g").mean().to_numpy()
    y_g = gmean_y.to_numpy()
    gfold = assign_group_folds(np.array(list(gmean_y.index)), seed=SEED, n_folds=PILOT_FOLDS)
    pred_g = np.empty(len(y_g))
    for f in range(PILOT_FOLDS):
        tr, va = gfold != f, gfold == f
        A, B = impute_scale(gmean_C[tr], gmean_C[va])
        m = Ridge(alpha=100.0, solver="cholesky").fit(A, y_g[tr])
        pred_g[va] = m.predict(B)
    out["condition_between_model"] = {
        "oob_r2_between": float(1.0 - ((y_g - pred_g) ** 2).sum() / ((y_g - y_g.mean()) ** 2).sum()),
        "n_groups": int(len(y_g)),
    }

    # ---- D. M0/M1/M2 on dev + additive condition ceiling
    runner = FoldRunner(base)
    preds = {m: np.full(n, np.nan) for m in ("M0", "M1", "M2")}
    infos = []
    for f in range(PILOT_FOLDS):
        va = np.where(dev_fold == f)[0]
        tr = np.where(dev_fold != f)[0]
        preds["M0"][va] = float(np.mean(y[tr]))
        p1, i1 = runner.fit_predict_ridge(tr, va, "blind")
        p2, i2 = runner.fit_predict_ridge(tr, va, "cond")
        preds["M1"][va], preds["M2"][va] = p1, p2
        infos.append({"fold": f, "n_train": int(len(tr)), "n_test": int(len(va)), "M1_alpha": i1["alpha"], "M2_alpha": i2["alpha"]})
    pairs = contrast_pairs(base.rows)
    rows_eval = pd.concat([base.rows[["medium", "salt", "cfu", "ph", "ionic"]].reset_index(drop=True),
                           pd.DataFrame({"group_key": base.group})], axis=1)
    pairs = contrast_pairs(rows_eval)
    out["dev_pipeline"] = {
        "M0_mae": mae(y, preds["M0"]),
        "M1_mae": mae(y, preds["M1"]),
        "M2_mae": mae(y, preds["M2"]),
        "delta_mae_M1_M2": mae(y, preds["M1"]) - mae(y, preds["M2"]),
        "M2_concordance": concordance(y, preds["M2"], pairs)[0],
        "n_pairs_evaluable": concordance(y, preds["M2"], pairs)[1],
        "folds": infos,
    }
    ceiling_pred = preds["M1"] + c_hat_centered
    vc = pd.Series(base.group).value_counts()
    multi = np.isin(base.group, vc[vc >= 2].index)
    def sub_metrics(mask):
        return {
            "n_rows": int(mask.sum()),
            "M1_mae": mae(y[mask], preds["M1"][mask]),
            "M2_mae": mae(y[mask], preds["M2"][mask]),
            "delta_mae_M1_M2": mae(y[mask], preds["M1"][mask]) - mae(y[mask], preds["M2"][mask]),
            "ceiling_mae": mae(y[mask], ceiling_pred[mask]),
            "ceiling_delta_mae": mae(y[mask], preds["M1"][mask]) - mae(y[mask], ceiling_pred[mask]),
        }
    out["additive_condition_ceiling"] = {
        "M1_mae": mae(y, preds["M1"]),
        "ceiling_mae": mae(y, ceiling_pred),
        "ceiling_delta_mae": mae(y, preds["M1"]) - mae(y, ceiling_pred),
        "ceiling_concordance": concordance(y, ceiling_pred, pairs)[0],
        "all_rows": sub_metrics(np.ones(n, dtype=bool)),
        "multi_row_groups": sub_metrics(multi),
    }
    # residual variance of M1 explained by conditions out-of-sample (on M1 residual demeaned)
    e1 = y - preds["M1"]
    e1_dem = pd.DataFrame({"e": e1, "g": base.group}).groupby("g")["e"].transform(lambda s: s - s.mean()).to_numpy()
    out["additive_condition_ceiling"]["m1_within_residual_oob_r2"] = float(1.0 - ((e1_dem - c_hat_centered) ** 2).sum() / (e1_dem ** 2).sum())

    # ---- E. study-ID boundary benchmark (train-only smoothed study encoding)
    study_pred = np.full(n, np.nan)
    study_only_pred = np.full(n, np.nan)
    for f in range(PILOT_FOLDS):
        va = np.where(dev_fold == f)[0]
        tr = np.where(dev_fold != f)[0]
        te_tr = strain_target_encoding(base.study[tr], np.array(["all"] * len(tr)), y[tr], base.study[tr], np.array(["all"] * len(tr)), k=10.0)
        te_va = strain_target_encoding(base.study[tr], np.array(["all"] * len(tr)), y[tr], base.study[va], np.array(["all"] * len(va)), k=10.0)
        Xtr = base.X.iloc[tr][base.blind_cols].to_numpy(dtype=np.float64)
        Xva = base.X.iloc[va][base.blind_cols].to_numpy(dtype=np.float64)
        Xtr = np.hstack([te_tr.reshape(-1, 1), Xtr])
        Xva = np.hstack([te_va.reshape(-1, 1), Xva])
        A, B = impute_scale(Xtr, Xva)
        m = Ridge(alpha=info_m1_alpha(infos, f), solver="cholesky").fit(A, y[tr])
        study_pred[va] = m.predict(B)
        study_only_pred[va] = te_va
    out["study_boundary"] = {
        "M1_mae": mae(y, preds["M1"]),
        "M1_plus_study_te_mae": mae(y, study_pred),
        "delta_mae_M1_minus_M1study": mae(y, preds["M1"]) - mae(y, study_pred),
        "study_only_mae": mae(y, study_only_pred),
        "M1_plus_study_concordance": concordance(y, study_pred, pairs)[0],
        "note": "study_id = PubMed id(s) of the record articles indexed by the activity's reference field; train-only smoothed target encoding (k=10) added to M1 features; alpha inherited from M1 fold.",
    }

    # ---- F. permutation null: shuffle condition rows within peptide-strain group jointly
    rng = np.random.default_rng(20261231)
    null_dmae, null_conc = [], []
    cond_raw_cols = ["medium", "salt", "cfu", "ph", "ionic"]
    for it in range(args.permutations):
        dperm = dev.copy()
        order = rng.permutation(len(dperm))
        # shuffle condition values within group using row-level permutation applied per group via groupby index shuffle
        idx = np.arange(len(dperm))
        perm_idx = idx.copy()
        for _g, gi in dperm.groupby("group_key", sort=False).groups.items():
            gpos = dperm.index.get_indexer(gi)
            perm_idx[gpos] = rng.permutation(gpos)
        for c in cond_raw_cols:
            dperm[c] = dperm[c].to_numpy()[perm_idx]
        bperm = BaseFeatures(dperm, vocab)
        rperm = FoldRunner(bperm)
        p_perm = np.full(bperm.n, np.nan)
        for f in range(PILOT_FOLDS):
            va = np.where(dev_fold == f)[0]
            tr = np.where(dev_fold != f)[0]
            pp, _ = rperm.fit_predict_ridge(tr, va, "cond")
            p_perm[va] = pp
        y_p = bperm.y
        null_dmae.append(mae(y_p, preds["M1"]) - mae(y_p, p_perm))
        null_conc.append(concordance(y_p, p_perm, contrast_pairs(bperm.rows))[0])
    obs_d = out["dev_pipeline"]["delta_mae_M1_M2"]
    obs_c = out["dev_pipeline"]["M2_concordance"]
    nd = np.array(null_dmae)
    nc = np.array([v for v in null_conc if np.isfinite(v)])
    out["permutation_null"] = {
        "n_permutations": args.permutations,
        "delta_mae": {"mean": float(nd.mean()), "sd": float(nd.std()), "q95": float(np.quantile(nd, 0.95)),
                      "p_empirical": float((1 + np.sum(nd >= obs_d)) / (len(nd) + 1))},
        "concordance": {"mean": float(nc.mean()) if len(nc) else None, "sd": float(nc.std()) if len(nc) else None,
                        "q95": float(np.quantile(nc, 0.95)) if len(nc) else None,
                        "p_empirical": float((1 + np.sum(nc >= obs_c)) / (len(nc) + 1)) if len(nc) else None},
        "observed": {"delta_mae": obs_d, "concordance": obs_c},
    }

    # ---- G. naive vs nested target encoding diagnostic
    # naive: encode strain using ALL dev rows, then run same 4-fold CV with frozen TE column
    naive_te = strain_target_encoding(base.strain, base.species, y, base.strain, base.species, k=10.0)
    naive_pred = np.full(n, np.nan)
    for f in range(PILOT_FOLDS):
        va = np.where(dev_fold == f)[0]
        tr = np.where(dev_fold != f)[0]
        Xtr = base.X.iloc[tr][base.blind_cols].to_numpy(dtype=np.float64)
        Xva = base.X.iloc[va][base.blind_cols].to_numpy(dtype=np.float64)
        Xtr = np.hstack([naive_te[tr].reshape(-1, 1), Xtr])
        Xva = np.hstack([naive_te[va].reshape(-1, 1), Xva])
        A, B = impute_scale(Xtr, Xva)
        m = Ridge(alpha=info_m1_alpha(infos, f), solver="cholesky").fit(A, y[tr])
        naive_pred[va] = m.predict(B)
    out["target_encoding_diagnostic"] = {
        "nested_M1_mae": mae(y, preds["M1"]),
        "naive_M1_mae": mae(y, naive_pred),
        "naive_minus_nested": mae(y, naive_pred) - mae(y, preds["M1"]),
    }

    out["runtime_seconds"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1)[:4000])


def info_m1_alpha(infos, f):
    for x in infos:
        if x["fold"] == f:
            return x["M1_alpha"]
    return 1000.0


if __name__ == "__main__":
    main()
