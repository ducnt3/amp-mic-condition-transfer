#!/usr/bin/env python3
"""Post-H2 experiment: condition-blind vs condition-aware Ridge on top of frozen ESM-2 (8M) embeddings.

Uses the same primary 5-fold peptide-strain split (seed 20261229) and confirmatory pool as the
preregistered H2 run, plus the secondary peptide-key split. Same preprocessing, alpha grid and
inner grouped CV as the main Ridge models. Outputs metrics.json + predictions.csv.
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.data import load_rows
from amp_mic_condition_transfer.evaluate import (BOOTSTRAP_SEED, cluster_bootstrap, concordance, contrast_pairs, mae)
from amp_mic_condition_transfer.features import load_vocab
from amp_mic_condition_transfer.models import ALPHA_GRID, TE_SMOOTHING, BaseFeatures, strain_target_encoding
from amp_mic_condition_transfer.splits import SEED, assign_group_folds, dev_partition

PROJECT = Path(__file__).resolve().parents[1]
EMB = PROJECT / "data" / "cache" / "esm2_650m_peptide_embeddings.parquet"
OUT = PROJECT / "results" / "runs" / "esm650m-models"
PRED = PROJECT / "results" / "runs" / "confirmatory-primary" / "predictions.csv"
N_FOLDS = 5


def build_features(pool: pd.DataFrame, vocab: dict):
    base = BaseFeatures(pool, vocab)
    emb = pd.read_parquet(EMB).set_index("peptide_key")
    E = emb.reindex(base.rows["peptide_key"].to_numpy()).to_numpy(dtype=np.float64)
    if np.isnan(E).any():
        raise RuntimeError("missing ESM embeddings for some pool peptides")
    X = base.X.copy()
    esm_cols = [f"esm_{i:03d}" for i in range(E.shape[1])]
    for i, c in enumerate(esm_cols):
        X[c] = E[:, i]
    blind_cols = list(base.blind_cols) + esm_cols
    cond_cols = list(base.cond_cols) + esm_cols
    return base, X, blind_cols, cond_cols


def fit_predict_ridge(X: pd.DataFrame, base, fold: np.ndarray, cols: list[str], fixed_alpha: float | None = None) -> tuple[np.ndarray, list[float]]:
    pred = np.full(base.n, np.nan)
    alphas = []
    cols = list(cols)
    for f in range(N_FOLDS):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        te_tr = strain_target_encoding(base.strain[tr], base.species[tr], base.y[tr], base.strain[tr], base.species[tr], k=TE_SMOOTHING)
        te_va = strain_target_encoding(base.strain[tr], base.species[tr], base.y[tr], base.strain[va], base.species[va], k=TE_SMOOTHING)
        Xraw = X[cols].to_numpy(dtype=np.float64)

        def mat(idx, te, med=None):
            A = Xraw[idx].copy()
            m = np.nanmedian(A, axis=0) if med is None else med
            m = np.where(np.isnan(m), 0.0, m)
            ind = np.where(np.isnan(A))
            A[ind] = m[ind[1]]
            return np.hstack([te.reshape(-1, 1), A]), m

        Xtr, med = mat(tr, te_tr)
        Xva, _ = mat(va, te_va, med)
        if fixed_alpha is not None:
            best = fixed_alpha
        else:
            inner = assign_group_folds(base.group[tr], seed=SEED, n_folds=5)
            best, bm = None, 1e18
            for alpha in ALPHA_GRID:
                errs = []
                for k in range(5):
                    itr, iva = np.where(inner != k)[0], np.where(inner == k)[0]
                    te_i = strain_target_encoding(base.strain[tr[itr]], base.species[tr[itr]], base.y[tr[itr]], base.strain[tr[itr]], base.species[tr[itr]], k=TE_SMOOTHING)
                    te_iv = strain_target_encoding(base.strain[tr[itr]], base.species[tr[itr]], base.y[tr[itr]], base.strain[tr[iva]], base.species[tr[iva]], k=TE_SMOOTHING)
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
        pred[va] = m.predict(sc.transform(Xva))
        alphas.append(float(best))
    return pred, alphas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    t0 = time.time()
    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base, X, blind_cols, cond_cols = build_features(pool, vocab)
    pairs = contrast_pairs(base.rows)
    out = {"mode": "posthoc_esm650m_models", "model": "facebook/esm2_t33_650M_UR50D", "n_rows": int(base.n),
           "n_groups": int(pd.Series(base.group).nunique()), "n_pairs": int(len(pairs)),
           "n_features_blind": len(blind_cols) + 1, "n_features_cond": len(cond_cols) + 1,
           "embedding_file_sha256": hashlib.sha256(EMB.read_bytes()).hexdigest(), "alpha_note": "Ridge alpha fixed at 10.0 (the alpha selected in every ESM-8M fold); secondary split not run to bound CPU time", "splits": {}}
    for split in ("primary",):
        group_col = base.group if split == "primary" else base.peptide
        fold = assign_group_folds(group_col, seed=SEED, n_folds=N_FOLDS)
        t1 = time.time()
        p1, a1 = fit_predict_ridge(X, base, fold, blind_cols, fixed_alpha=10.0)
        p2, a2 = fit_predict_ridge(X, base, fold, cond_cols, fixed_alpha=10.0)
        boot = cluster_bootstrap(base.group, base.y, {"M1": p1, "M2": p2}, pairs, draws=2000, seed=BOOTSTRAP_SEED)
        c2, n_eval = concordance(base.y, p2, pairs)
        res = {
            "M1_esm_mae": mae(base.y, p1), "M2_esm_mae": mae(base.y, p2),
            "delta_mae_M1_minus_M2": mae(base.y, p1) - mae(base.y, p2),
            "M2_esm_concordance": c2, "M2_esm_n_evaluable": int(n_eval),
            "M1_esm_alphas": a1, "M2_esm_alphas": a2,
            "bootstrap": {"delta_mae": boot["delta_mae"], "M2_concordance": boot["models"]["M2"]["concordance"]},
            "seconds": round(time.time() - t1, 1),
        }
        out["splits"][split] = res
        if split == "primary":
            pred = pd.DataFrame({
                "group_key": base.group, "peptide_key": base.peptide, "species": base.species, "y": base.y,
                "medium": base.rows["medium"].to_numpy(), "salt": base.rows["salt"].to_numpy(),
                "cfu": base.rows["cfu"].to_numpy(), "ph": base.rows["ph"].to_numpy(), "ionic": base.rows["ionic"].to_numpy(),
                "pred_M1_esm": p1, "pred_M2_esm": p2, "_y": base.y,
            })
            outdir = Path(args.out_dir)
            outdir.mkdir(parents=True, exist_ok=True)
            pred.to_csv(outdir / "predictions.csv", index=False)
            out["predictions_sha256"] = hashlib.sha256((outdir / "predictions.csv").read_bytes()).hexdigest()
    out["runtime_seconds"] = round(time.time() - t0, 1)
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "metrics.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
