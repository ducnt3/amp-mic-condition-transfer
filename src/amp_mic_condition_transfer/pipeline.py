"""Dev-fold pilot and (gated) confirmatory runners."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_CACHE, DEFAULT_PILOT_DIR, load_rows, snapshot_manifest_sha256
from .evaluate import (BOOTSTRAP_SEED, cluster_bootstrap, concordance, contrast_pairs, h2_decision, holm,
                       mae, paired_model_names)
from .features import DEFAULT_VOCAB, load_vocab
from .models import BaseFeatures, FoldRunner, MODEL_SEED
from .splits import SEED, assign_group_folds, dev_partition

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PILOT_FOLDS = 4


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _now() -> str:
    return dt.datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def _hash_preds(pred_df: pd.DataFrame) -> str:
    return hashlib.sha256(pred_df.to_csv(index=False).encode()).hexdigest()


def _evaluate_predictions(rows: pd.DataFrame, preds: dict[str, np.ndarray], groups: np.ndarray, do_bootstrap: bool = True) -> dict:
    y = rows["_y"].to_numpy(dtype=np.float64)
    pairs = contrast_pairs(rows)
    out = {
        "n_rows": int(len(rows)),
        "n_groups": int(pd.Series(groups).nunique()),
        "n_contrast_pairs": int(len(pairs)),
        "models": {},
    }
    for name, p in preds.items():
        c, n_eval = concordance(y, p, pairs)
        out["models"][name] = {"mae": mae(y, p), "concordance": c, "n_pairs_evaluable": n_eval}
    pair = paired_model_names(preds)
    if pair is not None:
        m1, m2 = pair
        out["delta_mae"] = out["models"][m1]["mae"] - out["models"][m2]["mae"]
        out["concordance_M2_vs_chance"] = out["models"][m2]["concordance"] - 0.5
    if do_bootstrap:
        out["bootstrap"] = cluster_bootstrap(groups, y, preds, pairs)
        out["bootstrap"]["seed"] = BOOTSTRAP_SEED
    return out


def run_dev_pilot(
    out_dir: Path | str,
    cache: Path | str = DEFAULT_CACHE,
    pilot_dir: Path | str = DEFAULT_PILOT_DIR,
    vocab_path: Path | str = DEFAULT_VOCAB,
    seed: int = SEED,
    do_bootstrap: bool = True,
) -> dict:
    """Vertical slice on the development partition (20% of peptide-strain groups, dev seed
    20261230), re-split into 4 internal group folds. Confirmatory pool groups are not read."""
    t0 = time.time()
    df = load_rows(cache, pilot_dir)
    vocab = load_vocab(vocab_path)
    ex = df[df["exact_point"]].reset_index(drop=True)
    is_dev = dev_partition(ex["group_key"])
    dev = ex[is_dev].reset_index(drop=True)
    base = BaseFeatures(dev, vocab)
    dev_fold = assign_group_folds(base.group, seed=seed, n_folds=PILOT_FOLDS)
    runner = FoldRunner(base)

    preds = {m: np.full(base.n, np.nan) for m in ("M0", "M1", "M2")}
    fold_info = []
    for f in range(PILOT_FOLDS):
        test_idx = np.where(dev_fold == f)[0]
        train_idx = np.where(dev_fold != f)[0]
        m0 = float(np.mean(base.y[train_idx]))
        preds["M0"][test_idx] = m0
        p1, info1 = runner.fit_predict_ridge(train_idx, test_idx, "blind")
        p2, info2 = runner.fit_predict_ridge(train_idx, test_idx, "cond")
        preds["M1"][test_idx] = p1
        preds["M2"][test_idx] = p2
        fold_info.append({"fold": f, "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
                          "M0_mean": m0, "M1": info1, "M2": info2})

    cond = base.rows[["medium", "salt", "cfu", "ph", "ionic"]].reset_index(drop=True)
    rows = pd.DataFrame({
        "group_key": base.group, "peptide_key": base.peptide,
        "y": base.y, "pred_M0": preds["M0"], "pred_M1": preds["M1"], "pred_M2": preds["M2"],
    })
    rows = pd.concat([rows, cond], axis=1)
    rows["_y"] = rows["y"]
    metrics = _evaluate_predictions(rows, preds, base.group, do_bootstrap=do_bootstrap)
    metrics.update({
        "mode": "dev_pilot",
        "generated": _now(),
        "git_commit": _git_commit(),
        "seed": seed,
        "pilot_folds": PILOT_FOLDS,
        "dev_definition": "development partition: 20% of exact-point peptide-strain groups (dev_partition seed 20261230), re-split into 4 group folds (seed 20261229); confirmatory pool groups excluded",
        "n_dev_rows": int(base.n),
        "snapshot_manifest_sha256": snapshot_manifest_sha256(pilot_dir),
        "vocab_sha256": hashlib.sha256(Path(vocab_path).read_bytes()).hexdigest(),
        "folds": fold_info,
        "runtime_seconds": round(time.time() - t0, 2),
        "python": platform.python_version(),
        "platform": platform.platform(),
    })
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "dev_predictions.csv"
    rows.to_csv(pred_path, index=False)
    metrics["predictions_sha256"] = _hash_preds(rows)
    (out_dir / "dev_metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
    return metrics


def _check_ready(project_root: Path = PROJECT_ROOT) -> str:
    ready = project_root / "READY"
    if not ready.is_file():
        raise RuntimeError("READY file missing: run check_confirmatory_ready.py before confirmatory runs")
    return hashlib.sha256(ready.read_bytes()).hexdigest()


def run_confirmatory(
    split: str,
    out_dir: Path | str,
    cache: Path | str = DEFAULT_CACHE,
    pilot_dir: Path | str = DEFAULT_PILOT_DIR,
    vocab_path: Path | str = DEFAULT_VOCAB,
    seed: int = SEED,
    do_bootstrap: bool = True,
    project_root: Path | str = PROJECT_ROOT,
) -> dict:
    """Confirmatory 5-fold run for one split ('primary' = group_key, 'secondary' = peptide_key)."""
    ready_sha = _check_ready(Path(project_root))
    t0 = time.time()
    df = load_rows(cache, pilot_dir)
    vocab = load_vocab(vocab_path)
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, vocab)
    group_col = base.group if split == "primary" else base.peptide
    fold = assign_group_folds(group_col, seed=seed, n_folds=5)
    runner = FoldRunner(base)
    model_names = ("M0", "M1_ridge", "M2_ridge", "M1_hist", "M2_hist")
    preds = {m: np.full(base.n, np.nan) for m in model_names}
    fold_info = []
    for f in range(5):
        test_idx = np.where(fold == f)[0]
        train_idx = np.where(fold != f)[0]
        ft0 = time.time()
        preds["M0"][test_idx] = float(np.mean(base.y[train_idx]))
        p1, i1 = runner.fit_predict_ridge(train_idx, test_idx, "blind")
        p2, i2 = runner.fit_predict_ridge(train_idx, test_idx, "cond")
        h1, ih1 = runner.fit_predict_histgbm(train_idx, test_idx, "blind")
        h2, ih2 = runner.fit_predict_histgbm(train_idx, test_idx, "cond")
        preds["M1_ridge"][test_idx], preds["M2_ridge"][test_idx] = p1, p2
        preds["M1_hist"][test_idx], preds["M2_hist"][test_idx] = h1, h2
        fold_info.append({"fold": f, "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
                          "seconds": round(time.time() - ft0, 1),
                          "M1_ridge": i1, "M2_ridge": i2, "M1_hist": ih1, "M2_hist": ih2})
        print(f"[{split}] fold {f} done n_test={len(test_idx)} {time.time()-ft0:.1f}s", file=sys.stderr, flush=True)

    cond = base.rows[["medium", "salt", "cfu", "ph", "ionic"]].reset_index(drop=True)
    rows = pd.DataFrame({"group_key": base.group, "peptide_key": base.peptide, "species": base.species, "y": base.y})
    rows = pd.concat([rows, cond], axis=1)
    for m in model_names:
        rows[f"pred_{m}"] = preds[m]
    rows["_y"] = rows["y"]
    eval_rows = rows
    ridge_preds = {k: preds[k] for k in ("M1_ridge", "M2_ridge")}
    hist_preds = {k: preds[k] for k in ("M1_hist", "M2_hist")}
    metrics = {
        "mode": f"confirmatory_{split}",
        "generated": _now(),
        "git_commit": _git_commit(),
        "ready_sha256": ready_sha,
        "seed": seed,
        "split": split,
        "snapshot_manifest_sha256": snapshot_manifest_sha256(pilot_dir),
        "vocab_sha256": hashlib.sha256(Path(vocab_path).read_bytes()).hexdigest(),
        "n_rows": int(base.n),
        "n_groups": int(rows["group_key"].nunique()),
        "n_peptides": int(rows["peptide_key"].nunique()),
        "primary_ridge": _evaluate_predictions(eval_rows, ridge_preds, rows["group_key"].to_numpy(), do_bootstrap),
        "secondary_hist": _evaluate_predictions(eval_rows, hist_preds, rows["group_key"].to_numpy(), do_bootstrap),
        "all_models_point": {m: {"mae": mae(base.y, preds[m]),
                                 "concordance": concordance(base.y, preds[m], contrast_pairs(eval_rows))[0]}
                             for m in model_names},
        "folds": fold_info,
        "runtime_seconds": round(time.time() - t0, 2),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    # Holm across the two primary tests (H2a delta MAE, H2b concordance of M2)
    boot = metrics["primary_ridge"].get("bootstrap", {})
    dm = boot.get("delta_mae", {})
    conc_m2 = boot.get("models", {}).get("M2_ridge", {}).get("concordance", {})
    p_a = dm.get("p_one_sided")
    p_b = conc_m2.get("p_one_sided")
    metrics["primary_ridge"]["h2_decision"] = h2_decision(
        metrics["primary_ridge"].get("delta_mae"), p_a, dm.get("ci_lo"),
        metrics["primary_ridge"].get("models", {}).get("M2_ridge", {}).get("concordance"), p_b,
        conc_m2.get("ci_lo"),
    )
    if p_a is not None and p_b is not None:
        adj = holm([p_a, p_b])
        metrics["primary_ridge"]["holm"] = {"H2a_p": p_a, "H2b_p": p_b, "H2a_p_holm": adj[0], "H2b_p_holm": adj[1]}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_dir / "predictions.csv", index=False)
    metrics["predictions_sha256"] = hashlib.sha256((out_dir / "predictions.csv").read_bytes()).hexdigest()
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
    return metrics
