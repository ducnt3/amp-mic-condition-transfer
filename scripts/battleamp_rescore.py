#!/usr/bin/env python3
"""Post-freeze rescore of frozen BATTLE-AMP published-predictor MIC outputs on DBAASP v4 (exploratory).

BATTLE-AMP's supplementary cache stores (true_mic, pred_mic) in the order of its filtered strain
tables (positive MIC, peptide length 5-60). We reconstruct sequence identifiers from those tables,
verify the true_mic order, then match uppercase sequences to exact-point DBAASP v4 rows of the same
strain (E. coli ATCC 25922; S. aureus ATCC 25923). Predictions are sequence-only and therefore
constant within a peptide-strain group: row-level MAE differs from group-mean MAE, and within-group
concordance is 0.5 by the predicted-tie rule. The models were trained on public AMP data including
DBAASP records, so this is a transcription/benchmark-protocol audit, not an independent test set.

Requires a checkout of https://github.com/szczurek-lab/battleamp-snakemake (commit recorded in output),
passed with --battleamp-root. Outputs results/verified/confirmatory-2026-12-29/battleamp-rescore.json.
"""
from __future__ import annotations

import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.evaluate import contrast_pairs, mae  # noqa: E402

OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "battleamp-rescore.json"
STRAINS = {
    "ecoli": ("escherichiacoliatcc25922_mic.csv", "Escherichia coli ATCC 25922"),
    "saureus": ("staphylococcusaureusatcc25923_mic.csv", "Staphylococcus aureus ATCC 25923"),
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--battleamp-root", required=True)
    args = ap.parse_args()
    root = Path(args.battleamp_root)
    t0 = time.time()
    df = load_rows()
    ex = df[df["exact_point"]].copy()
    ex["seq_up"] = ex["sequence"].str.upper().str.strip()

    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"

    models = sorted({p.name[len("mic_"):].rsplit("_", 1)[0]
                     for p in (root / "figure_supp_mic_cache").glob("mic_*.tsv")})
    result = {
        "description": "post-freeze rescore of frozen BATTLE-AMP supplementary MIC predictions on matched DBAASP v4 exact-point rows; exploratory, not preregistered",
        "source_repo": "https://github.com/szczurek-lab/battleamp-snakemake", "source_commit": commit,
        "cache": "figure_supp_mic_cache/mic_<model>_<strain>.tsv (true_mic, pred_mic only)",
        "lineage_caveat": "BATTLE-AMP models were trained on public AMP data that includes DBAASP records; matched rows are not an independent held-out test set",
        "units": "BATTLE-AMP supplementary cache true_mic and pred_mic are in ug/ml (benchmark_unit default); pred_mic converted to uM using DBAASP row molecular weight before log2",
        "n_models": len(models), "strains": {},
    }
    for sk, (fn, strain_raw) in STRAINS.items():
        truth = pd.read_csv(root / "data" / "activity" / "strain" / fn)
        truth["MICn"] = pd.to_numeric(truth["MIC"], errors="coerce")
        pos = truth[truth["MICn"] > 0].reset_index(drop=True)
        pos["seq_up"] = pos["sequence"].str.upper().str.strip()
        ours = ex[ex["strain_raw"] == strain_raw].copy()
        ev = {"strain": strain_raw, "n_battleamp_positive_sequences": int(pos["seq_up"].nunique()),
              "n_dbaasp_rows": int(len(ours)), "n_dbaasp_groups": int(ours["group_key"].nunique()),
              "models": {}}
        vals_arr = pos["MICn"].to_numpy(float)
        for mid in models:
            cp = root / "figure_supp_mic_cache" / f"mic_{mid}_{sk}.tsv"
            if not cp.exists():
                continue
            cache = pd.read_csv(cp, sep="\t")
            # BATTLE-AMP caches omit model-specific failures; recover order-preserving truth rows.
            match_idx = []
            cursor = 0
            for v in cache["true_mic"].to_numpy(float):
                found = None
                for j in range(cursor, len(vals_arr)):
                    if abs(vals_arr[j] - v) < 1e-9:
                        found = j
                        break
                if found is None:
                    break
                match_idx.append(found)
                cursor = found + 1
            if len(match_idx) != len(cache):
                ev["models"][mid] = {"error": f"cache true_mic not an order-preserving subsequence ({len(match_idx)}/{len(cache)})"}
                continue
            ok = pos.iloc[match_idx][["seq_up", "MICn"]].copy()
            ok["pred_mic_ugml"] = cache["pred_mic"].to_numpy(float)
            ok = ok.drop_duplicates("seq_up")
            m = ours.merge(ok[["seq_up", "MICn", "pred_mic_ugml"]], on="seq_up", how="inner")
            if len(m) == 0:
                continue
            # BATTLE-AMP cache units are ug/ml (benchmark_unit default); convert predicted MIC to uM
            m["pred_log2"] = np.log2(m["pred_mic_ugml"] * 1000.0 / m["mw"])
            m["truth_ok"] = np.isclose(m["MICn"].to_numpy(float), m["mic_ugml"].to_numpy(float), rtol=0.01, atol=1e-3)
            y = m["mic_uM"].to_numpy(float)
            ylog = np.log2(y)
            pred = m["pred_log2"].to_numpy(float)
            gm = m.groupby("group_key").agg(y=("mic_uM", "mean")).reset_index()
            gp = m.groupby("group_key")["pred_log2"].first().reset_index()
            g = gm.merge(gp, on="group_key")
            pairs = contrast_pairs(m.reset_index(drop=True))
            # constant prediction within group => predicted tie for every pair
            corr, _ = spearmanr(ylog, pred)
            gcorr, _ = spearmanr(np.log2(g["y"].to_numpy(float)), g["pred_log2"].to_numpy(float))
            gm_ok = m[m["truth_ok"]].groupby("group_key").agg(y=("mic_uM", "mean")).reset_index()
            gp_ok = m[m["truth_ok"]].groupby("group_key")["pred_log2"].first().reset_index()
            gok = gm_ok.merge(gp_ok, on="group_key")
            gm_mae_ok = mae(np.log2(gok["y"].to_numpy(float)), gok["pred_log2"].to_numpy(float)) if len(gok) else None
            seq_m = m.drop_duplicates("seq_up")
            truth_match = np.isclose(seq_m["MICn"].to_numpy(float), seq_m["mic_ugml"].to_numpy(float),
                                     rtol=0.01, atol=1e-3)
            ev["models"][mid] = {
                "n_matched_rows": int(len(m)), "n_matched_groups": int(m["group_key"].nunique()),
                "n_matched_sequences": int(seq_m["seq_up"].nunique()),
                "truth_mic_ugml_exact_within1pct": float(truth_match.mean()),
                "truth_mic_ugml_median_abs_diff": float(np.median(np.abs(seq_m["MICn"].to_numpy(float) - seq_m["mic_ugml"].to_numpy(float)))),
                "n_evaluable_pairs": int(len(pairs)),
                "row_mae_log2_uM": mae(ylog, pred),
                "row_mae_mic_uM": mae(y, 2.0 ** pred),
                "group_mean_mae_log2_uM": mae(np.log2(g["y"].to_numpy(float)), g["pred_log2"].to_numpy(float)),
                "row_spearman": float(corr), "group_mean_spearman": float(gcorr),
                "n_rows_truth_concordant": int(m["truth_ok"].sum()),
                "frac_rows_truth_concordant": float(m["truth_ok"].mean()),
                "row_mae_log2_uM_truth_concordant": mae(ylog[m["truth_ok"].to_numpy()], pred[m["truth_ok"].to_numpy()]) if m["truth_ok"].any() else None,
                "group_mean_mae_log2_uM_truth_concordant": gm_mae_ok,
                "within_group_concordance": 0.5 if len(pairs) else None,
                "cache_sha256": sha(cp),
            }
        # row-shift distribution among matched rows is model-independent; use any matched group set
        if ev["models"]:
            mid0 = next(iter(ev["models"]))
            cache = pd.read_csv(root / "figure_supp_mic_cache" / f"mic_{mid0}_{sk}.tsv", sep="\t")
            match_idx = []; cursor = 0
            for v in cache["true_mic"].to_numpy(float):
                for j in range(cursor, len(vals_arr)):
                    if abs(vals_arr[j] - v) < 1e-9:
                        match_idx.append(j); cursor = j + 1; break
            okp = pos.iloc[match_idx][["seq_up"]].copy(); okp["pred_mic_ugml"] = cache["pred_mic"].to_numpy(float)
            m = ours.merge(okp.drop_duplicates("seq_up"), on="seq_up", how="inner").reset_index(drop=True)
            pairs = contrast_pairs(m)
            if len(pairs):
                shift = np.abs(np.log2(m.loc[pairs[:, 1], "mic_uM"].to_numpy(float)) -
                               np.log2(m.loc[pairs[:, 0], "mic_uM"].to_numpy(float)))
                ev["matched_contrast_pair_shift"] = {
                    "n_pairs": int(len(pairs)), "frac_ge_twofold": float((shift >= 1).mean()),
                    "frac_ge_fourfold": float((shift >= 2).mean()), "median_abs_log2": float(np.median(shift)),
                }
        # summary across models
        vals = [v for v in ev["models"].values() if "row_mae_log2_uM" in v]
        if vals:
            ev["model_summary"] = {
                "row_mae_log2_min": float(min(v["row_mae_log2_uM"] for v in vals)),
                "row_mae_log2_median": float(np.median([v["row_mae_log2_uM"] for v in vals])),
                "row_mae_log2_max": float(max(v["row_mae_log2_uM"] for v in vals)),
                "group_mean_mae_log2_median": float(np.median([v["group_mean_mae_log2_uM"] for v in vals])),
                "all_within_group_concordance_0.5": True,
            }
        result["strains"][sk] = ev
    result["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result, indent=1)[:5000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
