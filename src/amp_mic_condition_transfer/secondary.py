"""Prespecified confirmatory secondary analyses (descriptive; never decision-changing).

All definitions are frozen in research/preregistration.md. These functions operate on the
confirmatory pool and out-of-fold predictions of the primary split only; none of them
changes the H2 pass/fail rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .evaluate import BOOTSTRAP_SEED, PRED_TIE_TOL, concordance, contrast_pairs, mae
from .models import strain_target_encoding
from .splits import SEED, assign_group_folds

N_FOLDS = 5
ACR_ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
INNER_FOLDS = 5
PERM_SEED = 20261231
PERMUTATIONS = 200
TE_SMOOTHING = 10.0
BAND_LOW, BAND_HIGH = 25.0, 100.0


def _impute_scale(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    for X in (Xtr, Xte):
        ind = np.where(np.isnan(X))
        X[ind] = med[ind[1]]
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def bootstrap_subset_delta(groups: np.ndarray, y: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                           mask: np.ndarray, draws: int = 2000, seed: int = BOOTSTRAP_SEED) -> dict:
    """Cluster bootstrap (groups resampled with replacement) of MAE(p1)-MAE(p2) on a row subset."""
    g = np.asarray(groups)[mask]
    yy, a, b = np.asarray(y)[mask], np.asarray(p1)[mask], np.asarray(p2)[mask]
    uniq, inv = np.unique(g, return_inverse=True)
    n = len(uniq)
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    a1 = np.bincount(inv, weights=np.abs(yy - a), minlength=n)
    a2 = np.bincount(inv, weights=np.abs(yy - b), minlength=n)
    rng = np.random.default_rng(seed)
    pvals = np.full(n, 1.0 / n)
    deltas = []
    done = 0
    while done < draws:
        k = min(250, draws - done)
        counts = rng.multinomial(n, pvals, size=k).astype(np.float64)
        nr = counts @ cnt
        deltas.append((counts @ a1) / nr - (counts @ a2) / nr)
        done += k
    d = np.concatenate(deltas)
    obs = float(np.mean(np.abs(yy - a)) - np.mean(np.abs(yy - b)))
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"observed": obs, "ci_lo": float(lo), "ci_hi": float(hi),
            "p_one_sided": float((1.0 + float(np.sum(d <= 0.0))) / (len(d) + 1.0)),
            "n_rows": int(mask.sum()), "n_groups": int(n), "draws": int(draws), "seed": int(seed)}


def concordance_excl_pred_ties(y: np.ndarray, p: np.ndarray, pairs: np.ndarray,
                               tol: float = PRED_TIE_TOL) -> dict:
    dt = y[pairs[:, 1]] - y[pairs[:, 0]]
    dp = p[pairs[:, 1]] - p[pairs[:, 0]]
    keep = (dt != 0) & (np.abs(dp) > tol)
    score = (np.sign(dt[keep]) == np.sign(dp[keep])).astype(np.float64)
    return {"concordance": float(score.mean()) if len(score) else None,
            "n_evaluable_observed_nontied": int((dt != 0).sum()), "n_scored": int(keep.sum())}


def within_group_r2(y: np.ndarray, p: np.ndarray, groups: np.ndarray, mask: np.ndarray) -> float:
    df = pd.DataFrame({"y": y[mask], "p": p[mask], "g": groups[mask]})
    yd = df["y"] - df.groupby("g")["y"].transform("mean")
    pd_ = df["p"] - df.groupby("g")["p"].transform("mean")
    den = float((yd ** 2).sum())
    return float(1.0 - float(((yd - pd_) ** 2).sum()) / den) if den > 0 else float("nan")


def h1_descriptive(rows: pd.DataFrame, draws: int = 2000, seed: int = BOOTSTRAP_SEED) -> dict:
    """Condition-shift summary on exact-point rows with cluster bootstrap over groups."""
    r = rows.reset_index(drop=True)
    pairs = contrast_pairs(r)
    mic = r["mic_uM"].to_numpy(dtype=np.float64)
    ug = r["mic_ugml"].to_numpy(dtype=np.float64) if "mic_ugml" in r else np.full(len(r), np.nan)
    gk = r["group_key"].to_numpy()
    # ratio form keeps exact twofold/fourfold shifts exact (log2(a)-log2(b) can fall just below 1.0)
    shift = np.abs(np.log2(mic[pairs[:, 1]] / mic[pairs[:, 0]])) if len(pairs) else np.zeros(0)
    band_eval = (np.isfinite(ug[pairs[:, 0]]) & np.isfinite(ug[pairs[:, 1]])) if len(pairs) else np.zeros(0, bool)
    ua, ub = (ug[pairs[:, 0]], ug[pairs[:, 1]]) if len(pairs) else (np.zeros(0), np.zeros(0))
    band = ((ua < BAND_LOW) & (ub > BAND_HIGH)) | ((ua > BAND_HIGH) & (ub < BAND_LOW)) if len(pairs) else np.zeros(0, bool)
    per = {}
    for i in range(len(pairs)):
        g = gk[pairs[i, 0]]
        d = per.setdefault(g, {"n": 0, "ge1": 0, "ge2": 0, "band": 0, "band_eval": 0})
        d["n"] += 1
        d["ge1"] += int(shift[i] >= 1.0)
        d["ge2"] += int(shift[i] >= 2.0)
        d["band"] += int(band[i])
        d["band_eval"] += int(band_eval[i])
    glist = list(per.values())
    num = {k: np.array([g[k] for g in glist], dtype=float) for k in ("n", "ge1", "ge2", "band", "band_eval")}
    rng = np.random.default_rng(seed)
    G = len(glist)
    out = {
        "n_rows": int(len(r)), "n_groups": int(r["group_key"].nunique()),
        "n_pairs": int(len(pairs)), "n_pairs_with_band_evaluable": int(band_eval.sum()),
        "n_ge1_twofold": int((shift >= 1.0).sum()), "frac_ge1_twofold": float((shift >= 1.0).mean()) if len(shift) else None,
        "n_ge2_fourfold": int((shift >= 2.0).sum()), "frac_ge2_fourfold": float((shift >= 2.0).mean()) if len(shift) else None,
        "median_abs_log2": float(np.median(shift)) if len(shift) else None,
        "band_moves": int(band.sum()), "frac_band_moves": float(band.sum() / len(pairs)) if len(pairs) else None,
    }
    if len(shift) and G:
        boot = {"ge1": [], "ge2": [], "band": []}
        done = 0
        while done < draws:
            k = min(250, draws - done)
            counts = rng.multinomial(G, np.full(G, 1.0 / G), size=k).astype(float)
            den = counts @ num["n"]
            with np.errstate(divide="ignore", invalid="ignore"):
                boot["ge1"].append(np.where(den > 0, (counts @ num["ge1"]) / den, np.nan))
                boot["ge2"].append(np.where(den > 0, (counts @ num["ge2"]) / den, np.nan))
                boot["band"].append(np.where(den > 0, (counts @ num["band"]) / den, np.nan))
            done += k
        for key in boot:
            arr = np.concatenate(boot[key])
            out[f"{key}_ci95"] = [float(np.nanquantile(arr, 0.025)), float(np.nanquantile(arr, 0.975))]
    out["draws"] = int(draws)
    out["seed"] = int(seed)
    return out


def additive_condition_reference(base, y: np.ndarray, fold: np.ndarray, preds_m1: np.ndarray) -> dict:
    """Additive within-group condition reference model (ACR), out-of-fold.

    Iteratively re-centres the condition model on group-demeaned rows, selects alpha by
    inner grouped CV, then adds the centred condition prediction to M1.
    """
    ccols = [c for c in base.cond_cols if c not in base.blind_cols]
    Xc = base.X[ccols].to_numpy(dtype=np.float64)
    n = len(y)
    c_hat = np.full(n, np.nan)
    y_dem = np.full(n, np.nan)
    alphas = []
    for f in range(N_FOLDS):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        tr_df = pd.DataFrame({"y": y[tr], "g": base.group[tr]})
        gy = tr_df.groupby("g")["y"].transform("mean").to_numpy()
        Xtr_raw = pd.DataFrame(Xc[tr], columns=ccols)
        Xtr_raw["g"] = base.group[tr]
        Xtr_dem = Xc[tr] - Xtr_raw.groupby("g").transform("mean").to_numpy()
        ytr_dem = y[tr] - gy
        inner = assign_group_folds(base.group[tr], seed=SEED, n_folds=INNER_FOLDS)
        best, best_mse = None, None
        for alpha in ACR_ALPHA_GRID:
            errs = []
            for k in range(INNER_FOLDS):
                itr, iva = inner != k, inner == k
                A, B = _impute_scale(Xtr_dem[itr].copy(), Xtr_dem[iva].copy())
                m = Ridge(alpha=alpha, solver="cholesky", fit_intercept=True).fit(A, ytr_dem[itr])
                errs.append(float(np.mean((ytr_dem[iva] - m.predict(B)) ** 2)))
            mse = float(np.mean(errs))
            if best_mse is None or mse < best_mse:
                best, best_mse = alpha, mse
        alphas.append(float(best))
        A, B = _impute_scale(Xtr_dem.copy(), Xc[va].copy())
        m = Ridge(alpha=best, solver="cholesky", fit_intercept=True).fit(A, ytr_dem)
        pred = m.predict(B)
        vdf = pd.DataFrame({"p": pred, "y": y[va], "g": base.group[va]})
        c_hat[va] = pred - vdf.groupby("g")["p"].transform("mean").to_numpy()
        y_dem[va] = vdf["y"].to_numpy() - vdf.groupby("g")["y"].transform("mean").to_numpy()
    acr = preds_m1 + c_hat
    pairs = contrast_pairs(base.rows)

    def sub(mask):
        return {"n_rows": int(mask.sum()), "M1_mae": mae(y[mask], preds_m1[mask]),
                "ACR_mae": mae(y[mask], acr[mask]),
                "delta_mae_M1_minus_ACR": mae(y[mask], preds_m1[mask]) - mae(y[mask], acr[mask])}

    vc = pd.Series(base.group).value_counts()
    multi = np.isin(base.group, vc[vc >= 2].index)
    return {
        "oob_r2_within": float(1.0 - float(((y_dem - c_hat) ** 2).sum()) / float((y_dem ** 2).sum())),
        "alphas_by_fold": alphas,
        "n_condition_features": len(ccols),
        "all_rows": sub(np.ones(n, dtype=bool)),
        "multi_row_groups": sub(multi),
        "concordance": concordance(y, acr, pairs)[0],
        "n_pairs_evaluable": concordance(y, acr, pairs)[1],
    }


def study_boundary(base, y: np.ndarray, fold: np.ndarray, preds_m1: np.ndarray,
                   m1_alphas: list[float]) -> dict:
    """M1 plus train-only smoothed study-ID target encoding (k=10), alpha inherited from M1."""
    n = len(y)
    pred = np.full(n, np.nan)
    study_only = np.full(n, np.nan)
    for f in range(N_FOLDS):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        ones_tr = np.array(["all"] * len(tr))
        ones_va = np.array(["all"] * len(va))
        te_tr = strain_target_encoding(base.study[tr], ones_tr, y[tr], base.study[tr], ones_tr, k=TE_SMOOTHING)
        te_va = strain_target_encoding(base.study[tr], ones_tr, y[tr], base.study[va], ones_va, k=TE_SMOOTHING)
        Xtr = base.X.iloc[tr][base.blind_cols].to_numpy(dtype=np.float64)
        Xva = base.X.iloc[va][base.blind_cols].to_numpy(dtype=np.float64)
        A, B = _impute_scale(np.hstack([te_tr.reshape(-1, 1), Xtr]), np.hstack([te_va.reshape(-1, 1), Xva]))
        m = Ridge(alpha=m1_alphas[f], solver="cholesky").fit(A, y[tr])
        pred[va] = m.predict(B)
        study_only[va] = te_va
    pairs = contrast_pairs(base.rows)
    return {
        "M1_mae": mae(y, preds_m1), "M1_plus_study_mae": mae(y, pred),
        "delta_mae_M1_minus_M1study": mae(y, preds_m1) - mae(y, pred),
        "study_only_mae": mae(y, study_only),
        "M1_plus_study_concordance": concordance(y, pred, pairs)[0],
        "M1_plus_study_n_pairs_evaluable": concordance(y, pred, pairs)[1],
        "note": "train-only smoothed study-ID target encoding (k=10) added to M1 features; alpha inherited from the M1 fold fit",
    }


def naive_te_diagnostic(base, y: np.ndarray, fold: np.ndarray, preds_m1: np.ndarray,
                        m1_alphas: list[float]) -> dict:
    naive = strain_target_encoding(base.strain, base.species, y, base.strain, base.species, k=TE_SMOOTHING)
    n = len(y)
    pred = np.full(n, np.nan)
    for f in range(N_FOLDS):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        Xtr = base.X.iloc[tr][base.blind_cols].to_numpy(dtype=np.float64)
        Xva = base.X.iloc[va][base.blind_cols].to_numpy(dtype=np.float64)
        A, B = _impute_scale(np.hstack([naive[tr].reshape(-1, 1), Xtr]), np.hstack([naive[va].reshape(-1, 1), Xva]))
        m = Ridge(alpha=m1_alphas[f], solver="cholesky").fit(A, y[tr])
        pred[va] = m.predict(B)
    return {"nested_M1_mae": mae(y, preds_m1), "naive_M1_mae": mae(y, pred),
            "naive_minus_nested": mae(y, pred) - mae(y, preds_m1),
            "note": "strain target encoding computed on all pool rows instead of train folds only; alpha inherited from M1"}


def permutation_null(base, y: np.ndarray, fold: np.ndarray, preds_m1: np.ndarray,
                     m2_alphas: list[float], obs_delta_mae: float, obs_concordance: float,
                     permutations: int = PERMUTATIONS, seed: int = PERM_SEED) -> dict:
    """Condition rows shuffled within peptide-strain group; M2 refit with fixed fold alpha."""
    cond_cols = list(base.cols["cond"])
    extra = [c for c in cond_cols if c not in base.blind_cols]
    pos = [cond_cols.index(c) for c in extra]
    X = base.X[cond_cols].to_numpy(dtype=np.float64)
    groups = base.group
    g_idx = pd.Series(np.arange(len(groups))).groupby(groups, sort=False).indices
    multi_pos = [v for v in g_idx.values() if len(v) >= 2]
    fold_slices = []
    for f in range(N_FOLDS):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        te_tr = _te(base, y, tr, tr)
        te_va = _te(base, y, tr, va)
        fold_slices.append((tr, va, te_tr, te_va))
    rng = np.random.default_rng(seed)
    pairs = contrast_pairs(base.rows)
    null_dmae, null_conc = [], []
    for _ in range(permutations):
        perm_idx = np.arange(len(groups))
        for p in multi_pos:
            perm_idx[p] = p[rng.permutation(len(p))]
        Xp = X.copy()
        Xp[:, pos] = X[perm_idx][:, pos]
        pred = np.full(len(y), np.nan)
        for f, (tr, va, te_tr, te_va) in enumerate(fold_slices):
            Xtr = np.hstack([te_tr.reshape(-1, 1), Xp[tr]])
            Xva = np.hstack([te_va.reshape(-1, 1), Xp[va]])
            A, B = _impute_scale(Xtr, Xva)
            m = Ridge(alpha=m2_alphas[f], solver="cholesky").fit(A, y[tr])
            pred[va] = m.predict(B)
        null_dmae.append(float(mae(y, preds_m1) - mae(y, pred)))
        null_conc.append(float(concordance(y, pred, pairs)[0]))
    nd, nc = np.array(null_dmae), np.array(null_conc)
    nc_f = nc[np.isfinite(nc)]
    return {"n_permutations": int(permutations), "seed": int(seed),
            "null_delta_mae": {"mean": float(nd.mean()), "sd": float(nd.std()),
                               "q95": float(np.quantile(nd, 0.95)),
                               "p_empirical": float((1.0 + float(np.sum(nd >= obs_delta_mae))) / (len(nd) + 1.0))},
            "null_concordance": {"mean": float(nc_f.mean()), "sd": float(nc_f.std()),
                                 "q95": float(np.quantile(nc_f, 0.95)),
                                 "p_empirical": float((1.0 + float(np.sum(nc_f >= obs_concordance))) / (len(nc_f) + 1.0))},
            "note": "condition feature rows shuffled within peptide-strain group; per-fold M2 alpha fixed to the observed fit; empirical p is one-sided against the observed primary metric"}


def _te(base, y: np.ndarray, fit_idx: np.ndarray, apply_idx: np.ndarray) -> np.ndarray:
    return strain_target_encoding(base.strain[fit_idx], base.species[fit_idx], y[fit_idx],
                                  base.strain[apply_idx], base.species[apply_idx], k=TE_SMOOTHING)
