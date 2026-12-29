#!/usr/bin/env python3
"""Post-H2 experiment O4: study-disjoint split (5 folds grouped by study_id, seed 20261229).

Evaluates descriptor Ridge and ESM-2 Ridge condition-blind vs condition-aware on unseen studies;
concordance is restricted to contrast pairs whose two rows fall in the same held-out fold.
Outputs results/verified/confirmatory-2026-12-29/study-disjoint-split.json and local predictions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.evaluate import (BOOTSTRAP_SEED, cluster_bootstrap, concordance, contrast_pairs, mae)  # noqa: E402
from amp_mic_condition_transfer.features import load_vocab  # noqa: E402
from amp_mic_condition_transfer.models import BaseFeatures  # noqa: E402
from amp_mic_condition_transfer.splits import SEED, N_FOLDS, assign_group_folds, dev_partition  # noqa: E402

OUT = PROJECT / "results" / "verified" / "confirmatory-2026-12-29" / "study-disjoint-split.json"
RUN = PROJECT / "results" / "runs" / "study-disjoint"


def eval_block(y, p1, p2, groups, pairs, tag):
    boot = cluster_bootstrap(groups, y, {"M1": p1, "M2": p2}, pairs, draws=2000, seed=BOOTSTRAP_SEED)
    c2, n_eval = concordance(y, p2, pairs)
    return {
        "M1_mae": mae(y, p1), "M2_mae": mae(y, p2), "delta_mae_M1_minus_M2": mae(y, p1) - mae(y, p2),
        "M2_concordance": c2, "n_pairs_evaluable": int(n_eval),
        "bootstrap": {"delta_mae": boot["delta_mae"], "M2_concordance": boot["models"]["M2"]["concordance"]},
    }


def main() -> int:
    t0 = time.time()
    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, vocab)
    fold = assign_group_folds(base.study, seed=SEED, n_folds=N_FOLDS)
    pairs_all = contrast_pairs(base.rows)
    same_fold = fold[pairs_all[:, 0]] == fold[pairs_all[:, 1]]
    pairs = pairs_all[same_fold]
    n_studies = int(pd.Series(base.study).nunique())
    out = {
        "description": "post-H2 O4 study-disjoint 5-fold split grouped by study_id (seed 20261229); rows of a study stay in one fold",
        "n_rows": int(base.n), "n_groups": int(pd.Series(base.group).nunique()), "n_studies": n_studies,
        "fold_rows": {str(f): int((fold == f).sum()) for f in range(N_FOLDS)},
        "fold_studies": {str(f): int(pd.Series(base.study[fold == f]).nunique()) for f in range(N_FOLDS)},
        "n_pairs_total": int(len(pairs_all)), "n_pairs_same_fold": int(len(pairs)),
        "n_pairs_cross_fold": int((~same_fold).sum()),
    }
    import run_esm_models as rem
    # descriptor Ridge
    p1, a1 = rem.fit_predict_ridge(base.X, base, fold, list(base.blind_cols))
    p2, a2 = rem.fit_predict_ridge(base.X, base, fold, list(base.cond_cols))
    out["descriptor_ridge"] = eval_block(base.y, p1, p2, base.group, pairs, "descriptor")
    out["descriptor_ridge"]["alphas_M1"] = a1
    out["descriptor_ridge"]["alphas_M2"] = a2
    # ESM Ridge
    base_esm, X_esm, blind_esm, cond_esm = rem.build_features(pool, vocab)
    e1, ea1 = rem.fit_predict_ridge(X_esm, base_esm, fold, blind_esm)
    e2, ea2 = rem.fit_predict_ridge(X_esm, base_esm, fold, cond_esm)
    out["esm_ridge"] = eval_block(base_esm.y, e1, e2, base_esm.group, pairs, "esm")
    out["esm_ridge"]["alphas_M1"] = ea1
    out["esm_ridge"]["alphas_M2"] = ea2
    # comparison to primary group-disjoint split
    pm = json.loads((PROJECT / "results" / "verified" / "confirmatory-2026-12-29" / "primary-metrics.json").read_text())
    em = json.loads((PROJECT / "results" / "verified" / "confirmatory-2026-12-29" / "esm-models-metrics.json").read_text())
    out["comparison_to_primary_group_split"] = {
        "descriptor_M1_mae_group_split": pm["primary_ridge"]["models"]["M1_ridge"]["mae"],
        "descriptor_M1_mae_study_disjoint": out["descriptor_ridge"]["M1_mae"],
        "descriptor_M1_mae_increase": out["descriptor_ridge"]["M1_mae"] - pm["primary_ridge"]["models"]["M1_ridge"]["mae"],
        "esm_M1_mae_group_split": em["splits"]["primary"]["M1_esm_mae"],
        "esm_M1_mae_study_disjoint": out["esm_ridge"]["M1_mae"],
        "esm_M1_mae_increase": out["esm_ridge"]["M1_mae"] - em["splits"]["primary"]["M1_esm_mae"],
    }
    out["runtime_seconds"] = round(time.time() - t0, 1)
    RUN.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame({
        "group_key": base.group, "peptide_key": base.peptide, "study_id": base.study, "y": base.y,
        "fold": fold, "pred_M1_ridge": p1, "pred_M2_ridge": p2, "pred_M1_esm": e1, "pred_M2_esm": e2,
    })
    pred.to_csv(RUN / "predictions.csv", index=False)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1)[:3500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
