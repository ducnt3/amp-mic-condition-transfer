#!/usr/bin/env python3
"""Post-freeze crossed random-intercept mixed model for condition metadata (exploratory).

Fits y ~ condition features + (1 | study) + (1 | peptide-strain group within study) with
statsmodels MixedLM (ML), sparse variance-component design. 859/68,884 groups (1.2%) span more
than one study and are represented as group-within-study levels. Reports variance components,
marginal/conditional R2, ML likelihood-ratio test for the 49 condition-only fixed effects, and
5-fold OOF fixed-effect predictions on the frozen primary group split.
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.evaluate import concordance, contrast_pairs, mae  # noqa: E402
from amp_mic_condition_transfer.features import load_vocab  # noqa: E402
from amp_mic_condition_transfer.models import BaseFeatures  # noqa: E402
from amp_mic_condition_transfer.splits import SEED, assign_group_folds, dev_partition  # noqa: E402

OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "mixed-effects-model.json"


def make_design(base, cols, idx=None):
    X = base.X[cols].to_numpy(float) if idx is None else base.X.iloc[idx][cols].to_numpy(float)
    y = base.y if idx is None else base.y[idx]
    study = base.study if idx is None else base.study[idx]
    group = base.group if idx is None else base.group[idx]
    med = np.nanmedian(X, axis=0); med = np.where(np.isnan(med), 0.0, med)
    ind = np.where(np.isnan(X)); X[ind] = med[ind[1]]
    return X, y, study, group, med


def fit_model(Xraw, y, study, group, names, fix_cols=None, maxiter=80):
    # names are raw feature names; formula supplies the intercept
    sel = list(range(len(names))) if fix_cols is None else list(fix_cols)
    d = pd.DataFrame(Xraw[:, sel], columns=[names[i] for i in sel])
    d["y"] = y; d["study"] = study; d["grp"] = pd.Categorical(group).codes
    feats = [names[i] for i in sel]
    formula = "y ~ " + " + ".join(feats)
    t = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = smf.mixedlm(formula, d, groups=d["study"], vc_formula={"grp": "0 + C(grp)"}, use_sparse=True)
        mdf = md.fit(reml=False, method="lbfgs", maxiter=maxiter)
    vc_rows = mdf.cov_re
    vc_study = float(np.asarray(vc_rows)[0, 0]) if getattr(vc_rows, "shape", (0, 0))[0] > 0 else 0.0
    vc_grp = float(np.asarray(mdf.vcomp).ravel()[0]) if mdf.vcomp is not None and len(np.asarray(mdf.vcomp).ravel()) else 0.0
    resid = float(mdf.scale)
    fixed = mdf.fe_params.to_numpy(float)
    pred_fixed = np.column_stack([np.ones(len(Xraw)), Xraw[:, sel]]) @ fixed
    return mdf, {"n_rows": int(len(y)), "n_fixed": int(len(fixed)), "converged": bool(mdf.converged),
                 "llf_ml": float(mdf.llf), "variance_components": {
                     "study_intercept": vc_study, "group_within_study_intercept": vc_grp, "residual": resid},
                 "runtime_seconds": round(time.time() - t, 1)}, pred_fixed, fixed

def main():
    t0 = time.time()
    df = load_rows(); ex = df[df.exact_point].reset_index(drop=True)
    pool = ex[~dev_partition(ex.group_key)].reset_index(drop=True)
    base = BaseFeatures(pool, load_vocab())
    extra = [c for c in base.cond_cols if c not in base.blind_cols]
    out = {"description": "post-freeze exploratory linear mixed model: ML, random intercepts for study and peptide-strain group within study, condition/metadata fixed effects; not preregistered",
           "model": "statsmodels MixedLM, ML, sparse variance-component design", "n_rows": int(base.n),
           "n_groups": int(pd.Series(base.group).nunique()), "n_studies": int(pd.Series(base.study).nunique()),
           "multi_study_groups": int((pd.DataFrame({"g": base.group, "s": base.study}).groupby("g")["s"].nunique() > 1).sum()),
           "n_condition_only_features": len(extra)}
    try:
        X, y, study, group, med = make_design(base, list(base.cond_cols))
        names = [f"x{i}" for i in range(len(base.cond_cols))]
        m2, s2, p2, f2 = fit_model(X, y, study, group, names, maxiter=80)
        out["M2"] = s2
        blind_idx = [list(base.cond_cols).index(c) for c in base.blind_cols]
        m1, s1, p1, f1 = fit_model(X, y, study, group, names, fix_cols=blind_idx, maxiter=80)
        out["M1"] = s1
        # add R2 using fixed-effect predictions
        for tag, s, p in (("M1", s1, p1), ("M2", s2, p2)):
            vf = float(np.var(p))
            vc = s["variance_components"]
            tot = vf + vc["study_intercept"] + vc["group_within_study_intercept"] + vc["residual"]
            out[tag]["r2_marginal"] = vf / tot
            out[tag]["r2_conditional"] = (vf + vc["study_intercept"] + vc["group_within_study_intercept"]) / tot
            out[tag]["mae_fixed"] = mae(y, p)
        from scipy.stats import chi2
        lr = 2.0 * (s2["llf_ml"] - s1["llf_ml"])
        out["LRT_condition_fixed_effects_ML"] = {"LR": float(lr), "df": int(len(extra)),
            "p_value": float(chi2.sf(max(lr, 0.0), len(extra)))}
        # 5-fold OOF fixed-effect predictions using the same mixed-model specification
        fold = assign_group_folds(base.group, seed=SEED, n_folds=5)
        pred = np.full(base.n, np.nan)
        for f in range(5):
            tr = np.where(fold != f)[0]; va = np.where(fold == f)[0]
            Xtr_raw = X[tr]; Xva = X[va]
            # impute validation with training medians (X already imputed with full-pool medians for inference;
            # redo fold-safe median imputation here)
            def fold_matrix(idx):
                A = base.X.iloc[idx][list(base.cond_cols)].to_numpy(float)
                return A
            A = fold_matrix(tr); B = fold_matrix(va)
            fm = np.nanmedian(A, axis=0); fm = np.where(np.isnan(fm), 0.0, fm)
            ind = np.where(np.isnan(A)); A[ind] = fm[ind[1]]
            ind = np.where(np.isnan(B)); B[ind] = fm[ind[1]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = pd.DataFrame(A, columns=names); d["y"] = y[tr]; d["study"] = study[tr]; d["grp"] = pd.Categorical(group[tr]).codes
                md = smf.mixedlm("y ~ " + " + ".join(names), d, groups=d["study"], vc_formula={"grp": "0 + C(grp)"}, use_sparse=True)
                mf = md.fit(reml=False, method="lbfgs", maxiter=40)
            pred[va] = np.column_stack([np.ones(len(B)), B]) @ mf.fe_params.to_numpy(float)
            print("fold", f, "converged", mf.converged, flush=True)
        pairs = contrast_pairs(base.rows)
        out["oof_fixed_effects"] = {
            "mae": mae(y, pred), "concordance": concordance(y, pred, pairs)[0],
            "n_evaluable": concordance(y, pred, pairs)[1], "n_rows": int(base.n),
            "alphas": "ML mixed model per fold; fixed-effect population predictions",
        }
        pd.DataFrame({"group_key": base.group, "peptide_key": base.peptide, "study_id": base.study,
                      "y": base.y, "fold": fold, "pred_mixed_fixed": pred}).to_csv(
            PROJ / "results/runs/mixed-effects-predictions.csv", index=False)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        import traceback; traceback.print_exc()
    out["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
