#!/usr/bin/env python3
"""Package the reusable DBAASP v4 condition-transfer benchmark (folds, baselines, card)."""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kendalltau

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.splits import SEED, N_FOLDS, assign_group_folds, dev_partition  # noqa: E402

OUTDIR = PROJ / "benchmark"
OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "benchmark-package.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def publication_components(study_ids):
    ids = sorted(set(map(str, study_ids)))
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for s in ids:
        find("S:" + s)
        toks = [t for t in s.split("+") if t]
        for t in toks:
            union("S:" + s, "P:" + t)
        for t in toks[1:]:
            union("P:" + toks[0], "P:" + t)
    roots = sorted({find("S:" + s) for s in ids})
    code = {r: f"pub{i:04d}" for i, r in enumerate(roots)}
    return {s: code[find("S:" + s)] for s in ids}


def main():
    t0 = time.time()
    df = load_rows()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool_mask = ~dev_partition(ex["group_key"])
    pool = ex[pool_mask].reset_index(drop=True)
    # primary folds: dev groups marked -1; confirmatory-pool rows get group folds
    dev_groups = sorted(set(ex.loc[~pool_mask, "group_key"]))
    fold = np.full(len(pool), -1, dtype=int)
    fold[:] = assign_group_folds(pool["group_key"], seed=SEED, n_folds=N_FOLDS)
    grp = pool[["group_key", "peptide_key", "species"]].drop_duplicates("group_key").reset_index(drop=True)
    gf = assign_group_folds(grp["group_key"], seed=SEED, n_folds=N_FOLDS)
    gdf = grp.copy(); gdf["fold"] = gf
    gdf.to_csv(OUTDIR / "folds" / "primary-group-folds.csv", index=False)
    # study-disjoint folds over pool studies
    studies = sorted(set(pool["study_id"].astype(str)))
    comp_map = publication_components(studies)
    comps = np.array([comp_map[s] for s in studies])
    comp_unique = sorted(set(comps.tolist()))
    cf = assign_group_folds(np.array(comp_unique), seed=SEED, n_folds=N_FOLDS)
    comp_fold = dict(zip(comp_unique, cf.tolist()))
    pd.DataFrame({"study_id": studies, "publication_component": comps,
                  "fold": [comp_fold[c] for c in comps]}).to_csv(OUTDIR / "folds" / "study-disjoint-folds.csv", index=False)
    # dev groups list
    pd.DataFrame({"group_key": dev_groups}).to_csv(OUTDIR / "folds" / "dev-groups.csv", index=False)
    # baseline predictions (derived; rows are DBAASP records but no sequences/raw fields)
    pm = pd.read_csv(PROJ / "results/runs/confirmatory-primary/predictions.csv")
    pe = pd.read_csv(PROJ / "results/runs/esm-models/predictions.csv")
    ps = pd.read_csv(PROJ / "results/runs/study-disjoint/predictions.csv")
    base = pm[["group_key", "peptide_key", "species", "y", "medium", "salt", "cfu", "ph", "ionic",
               "pred_M0", "pred_M1_ridge", "pred_M2_ridge", "pred_M1_hist", "pred_M2_hist"]].copy()
    for c in ["pred_M1_esm", "pred_M2_esm"]:
        base[c] = pe[c].to_numpy(float)
    base = base.merge(gdf, on="group_key", how="left")
    study_fold_map = dict(zip(studies, [comp_fold[comp_map[s]] for s in studies]))
    base["study_fold"] = base["group_key"].map(
        pool[["group_key", "study_id"]].drop_duplicates("group_key").assign(
            study_id=lambda d: d["study_id"].astype(str)).set_index("group_key")["study_id"].map(study_fold_map))
    bp = OUTDIR / "baselines" / "primary-predictions.csv.gz"
    base.to_csv(bp, index=False, compression="gzip")
    sp = OUTDIR / "baselines" / "study-disjoint-predictions.csv.gz"
    ps.to_csv(sp, index=False, compression="gzip")
    # compare rankings (Kendall tau)
    rs = json.loads((PROJ / "results/verified/confirmatory-2026-12-29/benchmark-rescore.json").read_text())
    r1 = [m for m in rs["R1_condition_resolved_rows"]["ranking_by_mae"] if m != "M0"]
    r2 = [m for m in rs["R2_aggregated_group_mean_labels"]["ranking_by_mae"] if m != "M0"]
    r3_mae = rs["R3_standard_condition_filtered"]["full_trained_models_on_filtered_subset"]["model_mae"]
    r3 = [k for k, _ in sorted(r3_mae.items(), key=lambda kv: kv[1]) if k != "M0"]
    def rank_vec(order):
        return [order.index(m) for m in r1]
    tau12 = kendalltau(rank_vec(r1), rank_vec(r2)).statistic
    tau13 = kendalltau(rank_vec(r1), rank_vec(r3)).statistic
    tau23 = kendalltau(rank_vec(r2), rank_vec(r3)).statistic
    meta = {
        "name": "DBAASP v4 condition-transfer benchmark",
        "description": "Frozen exact-point AMP MIC rows with condition metadata on DBAASP v4; primary split holds out peptide-strain groups (20% development partition, 80% confirmatory pool in 5 group folds)",
        "snapshot": "DBAASP v4 API 2026-12-28 (frozen snapshot; see project data provenance)",
        "n_exact_rows_total": int(len(ex)), "n_exact_groups_total": int(ex["group_key"].nunique()),
        "n_confirmatory_rows": int(len(pool)), "n_confirmatory_groups": int(pool["group_key"].nunique()),
        "n_confirmatory_peptides": int(pool["peptide_key"].nunique()), "n_confirmatory_species": int(pool["species"].nunique()),
        "n_dev_groups": int(len(dev_groups)), "n_study_disjoint_composite_ids": int(len(studies)),
        "n_study_disjoint_studies": int(len(comp_unique)),
        "n_study_disjoint_components": int(len(comp_unique)),
        "seed": int(SEED), "n_folds": int(N_FOLDS),
        "files": {
            "primary_folds": {"path": "folds/primary-group-folds.csv", "sha256": sha(OUTDIR / "folds/primary-group-folds.csv")},
            "study_disjoint_folds": {"path": "folds/study-disjoint-folds.csv", "sha256": sha(OUTDIR / "folds/study-disjoint-folds.csv")},
            "primary_predictions": {"path": "baselines/primary-predictions.csv.gz", "sha256": sha(bp),
                                     "columns": list(base.columns)},
            "study_disjoint_predictions": {"path": "baselines/study-disjoint-predictions.csv.gz", "sha256": sha(sp)},
        },
        "baseline_models_primary": ["M0", "M1_ridge", "M2_ridge", "M1_hist", "M2_hist", "M1_esm", "M2_esm"],
        "ranking_R1_condition_resolved": r1, "ranking_R2_group_mean": r2, "ranking_R3_standard_condition": r3,
        "kendall_tau": {"R1_vs_R2": float(tau12), "R1_vs_R3": float(tau13), "R2_vs_R3": float(tau23)},
        "study_disjoint_split": "publication components (connected components of composite study_id strings sharing any PubMed/identifier token); cluster bootstrap resamples components",
        "licence": {"code": "MIT", "derived_results_and_predictions": "CC BY 4.0", "raw_DBAASP_records": "not redistributed; attribution required"},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    (OUTDIR / "metadata.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: meta[k] for k in ("n_confirmatory_rows", "n_confirmatory_groups", "n_study_disjoint_studies", "kendall_tau")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
