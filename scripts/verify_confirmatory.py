#!/usr/bin/env python3
"""Independently recompute confirmatory metrics from predictions.csv and compare with metrics.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.data import load_rows
from amp_mic_condition_transfer.features import load_vocab
from amp_mic_condition_transfer.models import BaseFeatures
from amp_mic_condition_transfer.pipeline import _evaluate_predictions
from amp_mic_condition_transfer.splits import dev_partition


def _close(a, b, tol=1e-9):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - b) <= tol
    return a == b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    rd = Path(args.run_dir)
    pred = pd.read_csv(rd / "predictions.csv")
    metrics = json.loads((rd / "metrics.json").read_text())
    sha = hashlib.sha256((rd / "predictions.csv").read_bytes()).hexdigest()
    checks = {"predictions_sha256": sha == metrics["predictions_sha256"]}
    # rebuild the exact rows (CSV round-trip turns missing condition strings into NaN)
    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, vocab)
    checks["row_order_and_y"] = bool(len(pred) == base.n and np.allclose(pred["y"].to_numpy(dtype=float), base.y))
    rows = base.rows[["group_key", "medium", "salt", "cfu", "ph", "ionic"]].reset_index(drop=True)
    rows["_y"] = base.y
    for block, prefix in (("primary_ridge", "ridge"), ("secondary_hist", "hist")):
        names = [f"M1_{prefix}", f"M2_{prefix}"]
        preds = {n: pred[f"pred_{n}"].to_numpy(dtype=np.float64) for n in names}
        recomputed = _evaluate_predictions(rows, preds, base.group, do_bootstrap=True)
        stored = metrics[block]
        for key in ("n_rows", "n_groups", "n_contrast_pairs", "delta_mae", "concordance_M2_vs_chance"):
            checks[f"{block}.{key}"] = _close(recomputed[key], stored[key], 1e-12)
        for key in ("models", "bootstrap"):
            checks[f"{block}.{key}"] = _close(recomputed[key], stored[key])
    checks["all_finite"] = bool(np.isfinite(pred[[c for c in pred.columns if c.startswith("pred_")]].to_numpy()).all())
    ok = all(checks.values())
    print(json.dumps({"run_dir": str(rd), "verified": ok,
                      "failed": [k for k, v in checks.items() if not v],
                      "n_checks": len(checks)}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
