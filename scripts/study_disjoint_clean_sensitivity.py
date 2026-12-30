#!/usr/bin/env python3
"""Study-disjoint sensitivity excluding peptide-strain groups that appear in both training and test."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.evaluate import concordance, contrast_pairs, mae  # noqa: E402
from amp_mic_condition_transfer.splits import dev_partition  # noqa: E402

OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "study-disjoint-clean-sensitivity.json"


def main():
    p = pd.read_csv(PROJ / "results/runs/study-disjoint/predictions.csv")
    one = (p.groupby("group_key")["fold"].transform("nunique") == 1).to_numpy()
    ex = load_rows(); ex = ex[ex["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    sub = pool[one].copy().reset_index(drop=True)
    sub["y"] = np.log2(sub["mic_uM"].to_numpy(float))
    for m in ["M1_ridge", "M2_ridge", "M1_esm", "M2_esm"]:
        sub["pred_" + m] = p.loc[one, "pred_" + m].to_numpy()
    fold = p["fold"].to_numpy()[one]
    pairs = contrast_pairs(sub)
    pairs = pairs[fold[pairs[:, 0]] == fold[pairs[:, 1]]]
    out = {
        "description": "post-freeze sensitivity for study-disjoint split excluding groups represented in both training and test (groups wholly in one fold only)",
        "n_rows_excluded": int(len(p) - one.sum()), "n_rows_excluded_pct": float(100 * (1 - one.mean())),
        "n_rows_retained": int(one.sum()), "n_groups_retained": int(sub["group_key"].nunique()),
        "n_pairs_same_fold": int(len(pairs)),
        "families": {},
    }
    for fam, a, b in (("descriptor_ridge", "M1_ridge", "M2_ridge"), ("esm_ridge", "M1_esm", "M2_esm")):
        c = concordance(sub["y"].to_numpy(), sub["pred_" + b].to_numpy(), pairs)
        out["families"][fam] = {
            "M1_mae": mae(sub["y"], sub["pred_" + a]), "M2_mae": mae(sub["y"], sub["pred_" + b]),
            "delta_mae": mae(sub["y"], sub["pred_" + a]) - mae(sub["y"], sub["pred_" + b]),
            "M2_concordance": c[0], "n_evaluable": c[1],
        }
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
