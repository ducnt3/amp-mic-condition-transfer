#!/usr/bin/env python3
"""Post-H2 benchmark rescore: condition-resolved vs aggregated-label vs standard-condition benchmarks.

Uses the frozen DBAASP exact-point confirmatory pool, the primary 5-fold peptide-strain split
(seed 20261229), and the saved out-of-fold predictions of M0, M1/M2 Ridge, M1/M2 HistGBM and
M1/M2 Ridge+ESM (post-H2). Reports (R1) condition-resolved metrics and model ranking;
(R2) peptide-strain aggregated-label rescores (group-mean target and predictions);
(R3) standard-condition filtered benchmark (mhb/camhb, cfu 1e5-1e6, no salt/pH) evaluated with
full-trained predictions and with models retrained on the filtered benchmark.
Outputs results/verified/confirmatory-2026-12-29/benchmark-rescore.json.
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
from amp_mic_condition_transfer.evaluate import concordance, contrast_pairs, mae  # noqa: E402
from amp_mic_condition_transfer.features import load_vocab, parse_cfu_log10  # noqa: E402
from amp_mic_condition_transfer.models import BaseFeatures, FoldRunner  # noqa: E402
from amp_mic_condition_transfer.splits import SEED, assign_group_folds, dev_partition  # noqa: E402

OUT = PROJECT / "results" / "verified" / "confirmatory-2026-12-29" / "benchmark-rescore.json"


def rank_by_mae(d: dict) -> list[str]:
    return [k for k, _ in sorted(d.items(), key=lambda kv: kv[1])]


def main() -> int:
    t0 = time.time()
    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, vocab)
    pairs = contrast_pairs(base.rows)
    pm = pd.read_csv(PROJECT / "results" / "runs" / "confirmatory-primary" / "predictions.csv")
    pe = pd.read_csv(PROJECT / "results" / "runs" / "esm-models" / "predictions.csv")
    assert len(pm) == len(pe) == base.n and np.allclose(pm["y"], base.y) and np.allclose(pe["y"], base.y)
    preds = {
        "M0": pm["pred_M0"].to_numpy(float),
        "M1_ridge": pm["pred_M1_ridge"].to_numpy(float), "M2_ridge": pm["pred_M2_ridge"].to_numpy(float),
        "M1_hist": pm["pred_M1_hist"].to_numpy(float), "M2_hist": pm["pred_M2_hist"].to_numpy(float),
        "M1_esm": pe["pred_M1_esm"].to_numpy(float), "M2_esm": pe["pred_M2_esm"].to_numpy(float),
    }
    families = [("ridge", "M1_ridge", "M2_ridge"), ("hist", "M1_hist", "M2_hist"), ("esm", "M1_esm", "M2_esm")]
    out = {"description": "post-H2 benchmark rescore (exploratory; not preregistered)",
           "n_rows": int(base.n), "n_groups": int(pd.Series(base.group).nunique()), "n_pairs": int(len(pairs))}

    # R1 condition-resolved row benchmark
    r1 = {"model_mae": {k: mae(base.y, v) for k, v in preds.items()}}
    r1["ranking_by_mae"] = rank_by_mae(r1["model_mae"])
    r1["families"] = {}
    for fam, b, a in families:
        r1["families"][fam] = {
            "blind_mae": mae(base.y, preds[b]), "aware_mae": mae(base.y, preds[a]),
            "delta_mae_blind_minus_aware": mae(base.y, preds[b]) - mae(base.y, preds[a]),
            "aware_concordance": concordance(base.y, preds[a], pairs)[0],
            "n_evaluable": concordance(base.y, preds[a], pairs)[1],
        }
    out["R1_condition_resolved_rows"] = r1

    # R2 peptide-strain aggregated-label benchmark (QMAP/MBC-Attention style averaging)
    gdf = pd.DataFrame({"group_key": base.group, "y": base.y, **preds})
    gmean = gdf.groupby("group_key", sort=False).mean()
    yg = gmean["y"].to_numpy(float)
    r2 = {"n_groups": int(len(gmean)), "n_multi_row_groups": int((gdf.groupby("group_key").size() >= 2).sum()),
          "model_mae_group_mean": {k: mae(yg, gmean[k].to_numpy(float)) for k in preds}}
    r2["ranking_by_mae"] = rank_by_mae(r2["model_mae_group_mean"])
    r2["families"] = {}
    for fam, b, a in families:
        r2["families"][fam] = {
            "blind_mae": mae(yg, gmean[b].to_numpy(float)), "aware_mae": mae(yg, gmean[a].to_numpy(float)),
            "delta_mae_blind_minus_aware": mae(yg, gmean[b].to_numpy(float)) - mae(yg, gmean[a].to_numpy(float)),
            "note": "condition-aware predictions averaged within each peptide-strain group; target is the group mean log2 MIC",
        }
    out["R2_aggregated_group_mean_labels"] = r2

    # R3 standard-condition filtered benchmark (BATTLE-AMP-style: mhb/camhb, cfu 5-6, no salt, pH missing)
    med = pool["medium"].fillna("").str.strip().str.lower()
    cfu = pool["cfu"].fillna("").map(parse_cfu_log10)
    salt = pool["salt"].fillna("").str.strip()
    mask = (med.isin(["mhb", "camhb"]) & cfu.between(5, 6) & (salt == "") & pool["ph"].isna()).to_numpy()
    pairs_sub = pairs[mask[pairs[:, 0]] & mask[pairs[:, 1]]]
    ysub = base.y[mask]
    mic_all = pool["mic_uM"].to_numpy(float)
    sh_sub = np.abs(np.log2(mic_all[pairs_sub[:, 0]] / mic_all[pairs_sub[:, 1]])) if len(pairs_sub) else np.zeros(0)
    r3 = {"filter": "medium in {mhb, camhb} AND cfu in [1e5, 1e6] AND salt empty AND pH missing",
          "n_rows": int(mask.sum()), "n_groups": int(pool.loc[mask, "group_key"].nunique()),
          "n_pairs": int(len(pairs_sub)),
          "H1_pair_shift": {
              "n_pairs_observed_nontied": int(concordance(base.y, preds["M2_ridge"], pairs_sub)[1]),
              "frac_ge1_twofold": float((sh_sub >= 1).mean()) if len(sh_sub) else None,
              "frac_ge2_fourfold": float((sh_sub >= 2).mean()) if len(sh_sub) else None,
          }}
    r3["full_trained_models_on_filtered_subset"] = {
        "model_mae": {k: mae(ysub, v[mask]) for k, v in preds.items()},
        "families": {fam: {"blind_mae": mae(ysub, preds[b][mask]), "aware_mae": mae(ysub, preds[a][mask]),
                           "delta_mae_blind_minus_aware": mae(ysub, preds[b][mask]) - mae(ysub, preds[a][mask]),
                           "aware_concordance": concordance(base.y, preds[a], pairs_sub)[0],
                           "n_evaluable": concordance(base.y, preds[a], pairs_sub)[1]} for fam, b, a in families},
    }
    # retrain descriptor Ridge and ESM Ridge on the filtered benchmark (same procedure, folds on subset)
    sub = pool[mask].reset_index(drop=True)
    base_sub = BaseFeatures(sub, vocab)
    fold_sub = assign_group_folds(base_sub.group, seed=SEED, n_folds=5)
    import run_esm_models as rem
    p1, _ = rem.fit_predict_ridge(base_sub.X, base_sub, fold_sub, list(base_sub.blind_cols))
    p2, _ = rem.fit_predict_ridge(base_sub.X, base_sub, fold_sub, list(base_sub.cond_cols))
    pairs_sub2 = contrast_pairs(base_sub.rows)
    r3["retrained_descriptor_ridge_on_filtered"] = {
        "M1_mae": mae(base_sub.y, p1), "M2_mae": mae(base_sub.y, p2),
        "delta_mae_blind_minus_aware": mae(base_sub.y, p1) - mae(base_sub.y, p2),
        "M2_concordance": concordance(base_sub.y, p2, pairs_sub2)[0],
        "n_evaluable": concordance(base_sub.y, p2, pairs_sub2)[1],
    }
    try:
        base_esm, X_esm, blind_esm, cond_esm = rem.build_features(sub, vocab)
        e1, _ = rem.fit_predict_ridge(X_esm, base_esm, fold_sub, blind_esm)
        e2, _ = rem.fit_predict_ridge(X_esm, base_esm, fold_sub, cond_esm)
        r3["retrained_esm_ridge_on_filtered"] = {
            "M1_mae": mae(base_esm.y, e1), "M2_mae": mae(base_esm.y, e2),
            "delta_mae_blind_minus_aware": mae(base_esm.y, e1) - mae(base_esm.y, e2),
            "M2_concordance": concordance(base_esm.y, e2, pairs_sub2)[0],
            "n_evaluable": concordance(base_esm.y, e2, pairs_sub2)[1],
        }
    except Exception as e:
        r3["retrained_esm_ridge_on_filtered"] = {"error": f"{type(e).__name__}: {e}"}
    out["R3_standard_condition_filtered"] = r3
    out["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1)[:3500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
