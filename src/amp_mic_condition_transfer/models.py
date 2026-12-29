"""Feature assembly, train-only strain target encoding, and Ridge / HistGBM wrappers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .features import PEPTIDE_FEATURES, build_design_frames
from .splits import assign_group_folds

ALPHA_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
TE_SMOOTHING = 10.0
INNER_FOLDS = 5
MODEL_SEED = 20261229
HISTGBM_PARAMS = dict(
    max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
    l2_regularization=1.0, early_stopping=False, random_state=MODEL_SEED,
)


class BaseFeatures:
    """Exact-point design matrices shared across folds (no fold-dependent encoding here)."""

    def __init__(self, df: pd.DataFrame, vocab: dict):
        rows = df[df["exact_point"]].reset_index(drop=True)
        blind, cond_extra, y = build_design_frames(rows, vocab)
        self.n = len(rows)
        self.rows = rows
        self.y = y.to_numpy(dtype=np.float64)
        self.group = rows["group_key"].to_numpy()
        self.peptide = rows["peptide_key"].to_numpy()
        self.strain = rows["strain_key"].to_numpy()
        self.species = rows["species"].to_numpy()
        self.study = rows["study_id"].astype(str).to_numpy()
        pep = blind[PEPTIDE_FEATURES].copy()
        sp_cols = [c for c in blind.columns if c.startswith("species_")]
        spe = blind[sp_cols].copy()
        x = pd.concat([pep, spe, cond_extra], axis=1)
        self.blind_cols = list(pep.columns) + list(spe.columns)
        self.cond_cols = self.blind_cols + list(cond_extra.columns)
        self.X = x
        self.cols = {"blind": self.blind_cols, "cond": self.cond_cols}


def strain_target_encoding(strain_tr, species_tr, y_tr, strain_apply, species_apply, k: float = TE_SMOOTHING):
    """Smoothed strain mean, nested in smoothed species mean, nested in global mean.
    Fitted only on the rows supplied (training rows)."""
    global_mean = float(np.mean(y_tr))
    sp_sum, sp_cnt = {}, {}
    for s, yy in zip(species_tr, y_tr):
        sp_sum[s] = sp_sum.get(s, 0.0) + float(yy)
        sp_cnt[s] = sp_cnt.get(s, 0) + 1
    sp_mean = {s: (sp_sum[s] + k * global_mean) / (sp_cnt[s] + k) for s in sp_sum}
    st_sum, st_cnt = {}, {}
    for s, yy in zip(strain_tr, y_tr):
        st_sum[s] = st_sum.get(s, 0.0) + float(yy)
        st_cnt[s] = st_cnt.get(s, 0) + 1
    out = np.empty(len(strain_apply), dtype=np.float64)
    for i, (st, sp) in enumerate(zip(strain_apply, species_apply)):
        base = sp_mean.get(sp, global_mean)
        if st in st_sum:
            out[i] = (st_sum[st] + k * base) / (st_cnt[st] + k)
        else:
            out[i] = base
    return out


class FoldRunner:
    def __init__(self, base: BaseFeatures, seed: int = MODEL_SEED, alpha_grid=ALPHA_GRID, k: float = TE_SMOOTHING):
        self.base = base
        self.seed = seed
        self.alpha_grid = tuple(alpha_grid)
        self.k = k

    def _te(self, fit_idx, apply_idx):
        b = self.base
        return strain_target_encoding(
            b.strain[fit_idx], b.species[fit_idx], b.y[fit_idx],
            b.strain[apply_idx], b.species[apply_idx], k=self.k,
        )

    def _matrix(self, idx, te, mode, medians=None):
        b = self.base
        X = b.X.iloc[idx][b.cols[mode]].to_numpy(dtype=np.float64)
        if medians is not None:
            med = medians
        else:
            med = np.nanmedian(X, axis=0)
        ind = np.where(np.isnan(X))
        if len(ind[0]):
            X[ind] = np.take(med, ind[1])
        te_col = te.reshape(-1, 1)
        X = np.hstack([te_col, X])
        if medians is None:
            med_out = med
        else:
            med_out = medians
        return X, med_out

    def select_alpha(self, train_idx, mode):
        b = self.base
        groups = b.group[train_idx]
        inner = assign_group_folds(groups, seed=self.seed, n_folds=INNER_FOLDS)
        mse = np.zeros(len(self.alpha_grid))
        for f in range(INNER_FOLDS):
            itr = train_idx[inner != f]
            iva = train_idx[inner == f]
            te_tr = self._te(itr, itr)
            X_tr, med = self._matrix(itr, te_tr, mode)
            te_va = self._te(itr, iva)
            X_va, _ = self._matrix(iva, te_va, mode, med)
            scaler = StandardScaler().fit(X_tr)
            X_tr_s = scaler.transform(X_tr)
            X_va_s = scaler.transform(X_va)
            for ai, alpha in enumerate(self.alpha_grid):
                model = Ridge(alpha=alpha, solver="cholesky").fit(X_tr_s, b.y[itr])
                pred = model.predict(X_va_s)
                mse[ai] += float(np.mean((b.y[iva] - pred) ** 2))
        best = int(np.argmin(mse))  # ties -> smallest alpha (grid is ascending)
        return float(self.alpha_grid[best]), (mse / INNER_FOLDS).tolist()

    def prepare(self, train_idx, test_idx, mode):
        b = self.base
        te_tr = self._te(train_idx, train_idx)
        X_tr, med = self._matrix(train_idx, te_tr, mode)
        te_te = self._te(train_idx, test_idx)
        X_te, _ = self._matrix(test_idx, te_te, mode, med)
        return X_tr, X_te

    def fit_predict_ridge(self, train_idx, test_idx, mode, alpha=None):
        b = self.base
        X_tr, X_te = self.prepare(train_idx, test_idx, mode)
        info = {"mode": mode, "n_train": int(len(train_idx)), "n_test": int(len(test_idx))}
        if alpha is None:
            alpha, cv_mse = self.select_alpha(train_idx, mode)
            info["alpha_cv_mse"] = cv_mse
        info["alpha"] = float(alpha)
        scaler = StandardScaler().fit(X_tr)
        model = Ridge(alpha=alpha, solver="cholesky").fit(scaler.transform(X_tr), b.y[train_idx])
        pred = model.predict(scaler.transform(X_te))
        info["n_features"] = int(X_tr.shape[1])
        return pred, info

    def fit_predict_histgbm(self, train_idx, test_idx, mode):
        b = self.base
        X_tr, X_te = self.prepare(train_idx, test_idx, mode)
        model = HistGradientBoostingRegressor(**HISTGBM_PARAMS).fit(X_tr, b.y[train_idx])
        pred = model.predict(X_te)
        return pred, {"mode": mode, "n_features": int(X_tr.shape[1]), "n_train": int(len(train_idx)),
                      "n_test": int(len(test_idx)), "params": HISTGBM_PARAMS}
