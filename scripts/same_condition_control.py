#!/usr/bin/env python3
"""Same-condition control for H1: within-group shift for pairs with identical recorded condition fields.

Post-H2 analysis requested during G5.5 review. Uses the frozen exact-point rows and the frozen
condition-contrast rule; a pair with no differing condition field is a same-condition pair.
Outputs results/verified/design-2026-12-29/same-condition-control.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.data import load_rows
from amp_mic_condition_transfer.evaluate import _differs
from amp_mic_condition_transfer.splits import dev_partition

OUT = Path(__file__).resolve().parents[1] / "results" / "verified" / "design-2026-12-29" / "same-condition-control.json"
DRAWS = 2000
SEED = 20261229


def collect(rows: pd.DataFrame) -> tuple[list[dict], dict]:
    d = rows.reset_index(drop=True)
    recs = d[["group_key", "medium", "salt", "cfu", "ph", "ionic", "mic_uM", "study_id"]].to_dict("records")
    idx = d.groupby("group_key", sort=False).indices
    pairs = []
    for _gk, pos in idx.items():
        if len(pos) < 2:
            continue
        for a_i in range(len(pos)):
            a = recs[pos[a_i]]
            for b_i in range(a_i + 1, len(pos)):
                b = recs[pos[b_i]]
                differs = _differs(a["medium"], b["medium"], a["salt"], b["salt"], a["cfu"], b["cfu"],
                                   a["ph"], b["ph"], a["ionic"], b["ionic"])
                shift = abs(float(np.log2(a["mic_uM"] / b["mic_uM"])))
                same_study = bool(a["study_id"] == b["study_id"] and a["study_id"] != "unknown")
                def present(v):
                    if v is None:
                        return False
                    if isinstance(v, float) and np.isnan(v):
                        return False
                    return str(v).strip() != ""
                all_present = all(present(a[f]) and present(b[f]) for f in ("medium", "salt", "cfu", "ionic", "ph"))
                med_cfu_present = present(a["medium"]) and present(a["cfu"]) and present(b["medium"]) and present(b["cfu"])
                pairs.append({"group_key": a["group_key"], "shift": shift, "contrast": bool(differs),
                              "same_study": same_study, "same_condition": not bool(differs),
                              "condition_contrast": bool(differs),
                              "same_condition_same_study": (not bool(differs)) and same_study,
                              "condition_contrast_same_study": bool(differs) and same_study,
                              "all5_present": all_present, "med_cfu_present": med_cfu_present,
                              "same_condition_all5": (not bool(differs)) and all_present,
                              "contrast_all5": bool(differs) and all_present,
                              "same_condition_med_cfu": (not bool(differs)) and med_cfu_present,
                              "contrast_med_cfu": bool(differs) and med_cfu_present})
    return pairs, {"n_rows": int(len(d)), "n_groups": int(d["group_key"].nunique())}


def summary(pairs: list[dict], key, draws: int = DRAWS, seed: int = SEED) -> dict:
    sub = [p for p in pairs if p[key]]
    if not sub:
        return {"n_pairs": 0}
    shifts = np.array([p["shift"] for p in sub])
    per = {}
    for p in sub:
        g = per.setdefault(p["group_key"], [0, 0, 0])
        g[0] += 1
        g[1] += int(p["shift"] >= 1.0)
        g[2] += int(p["shift"] >= 2.0)
    n = np.array([v[0] for v in per.values()], dtype=float)
    g1 = np.array([v[1] for v in per.values()], dtype=float)
    g2 = np.array([v[2] for v in per.values()], dtype=float)
    G = len(per)
    rng = np.random.default_rng(seed)
    b1, b2 = [], []
    done = 0
    while done < draws:
        k = min(250, draws - done)
        c = rng.multinomial(G, np.full(G, 1.0 / G), size=k).astype(float)
        den = c @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            b1.append(np.where(den > 0, (c @ g1) / den, np.nan))
            b2.append(np.where(den > 0, (c @ g2) / den, np.nan))
        done += k
    b1, b2 = np.concatenate(b1), np.concatenate(b2)
    return {
        "n_pairs": int(len(shifts)), "n_groups": int(G),
        "n_ge1_twofold": int((shifts >= 1.0).sum()), "frac_ge1_twofold": float((shifts >= 1.0).mean()),
        "ge1_ci95": [float(np.nanquantile(b1, 0.025)), float(np.nanquantile(b1, 0.975))],
        "n_ge2_fourfold": int((shifts >= 2.0).sum()), "frac_ge2_fourfold": float((shifts >= 2.0).mean()),
        "ge2_ci95": [float(np.nanquantile(b2, 0.025)), float(np.nanquantile(b2, 0.975))],
        "median_abs_log2": float(np.median(shifts)), "q75_abs_log2": float(np.quantile(shifts, 0.75)),
        "draws": int(draws), "seed": int(seed),
    }


def diff_ci(pairs: list[dict], a_key: str, b_key: str, draws: int = DRAWS, seed: int = SEED) -> dict:
    """Cluster bootstrap CI for fraction(>=2fold) and fraction(>=4fold) difference a_key - b_key."""
    sub = [p for p in pairs if p[a_key] or p[b_key]]
    per = {}
    for p in sub:
        g = per.setdefault(p["group_key"], {"na": 0, "nb": 0, "a1": 0, "a2": 0, "b1": 0, "b2": 0})
        if p[a_key]:
            g["na"] += 1; g["a1"] += int(p["shift"] >= 1.0); g["a2"] += int(p["shift"] >= 2.0)
        if p[b_key]:
            g["nb"] += 1; g["b1"] += int(p["shift"] >= 1.0); g["b2"] += int(p["shift"] >= 2.0)
    G = len(per)
    arr = {k: np.array([v[k] for v in per.values()], dtype=float) for k in ("na", "nb", "a1", "a2", "b1", "b2")}
    rng = np.random.default_rng(seed)
    d1, d2 = [], []
    done = 0
    while done < draws:
        k = min(250, draws - done)
        c = rng.multinomial(G, np.full(G, 1.0 / G), size=k).astype(float)
        da, db = c @ arr["na"], c @ arr["nb"]
        ca1, cb1 = c @ arr["a1"], c @ arr["b1"]
        ca2, cb2 = c @ arr["a2"], c @ arr["b2"]
        with np.errstate(divide="ignore", invalid="ignore"):
            d1.append(np.where((da > 0) & (db > 0), ca1 / da - cb1 / db, np.nan))
            d2.append(np.where((da > 0) & (db > 0), ca2 / da - cb2 / db, np.nan))
        done += k
    d1, d2 = np.concatenate(d1), np.concatenate(d2)
    def frac(key, thr):
        vals = [p["shift"] for p in sub if p[key]]
        return float(np.mean([v >= thr for v in vals])) if vals else None
    return {"observed_ge1_diff": None if frac(a_key, 1) is None or frac(b_key, 1) is None else frac(a_key, 1) - frac(b_key, 1),
            "ge1_diff_ci95": [float(np.nanquantile(d1, 0.025)), float(np.nanquantile(d1, 0.975))] if np.isfinite(d1).any() else None,
            "observed_ge2_diff": None if frac(a_key, 2) is None or frac(b_key, 2) is None else frac(a_key, 2) - frac(b_key, 2),
            "ge2_diff_ci95": [float(np.nanquantile(d2, 0.025)), float(np.nanquantile(d2, 0.975))] if np.isfinite(d2).any() else None,
            "n_a": int(sum(p[a_key] for p in sub)), "n_b": int(sum(p[b_key] for p in sub))}


def main() -> int:
    df = load_rows()
    ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    out = {"description": "within-group exact-point pairs split by whether any recorded condition field differs (frozen rule); post-H2 control requested in G5.5 review"}
    for name, rows in (("full_exact_point", ex), ("confirmatory_pool", pool)):
        pairs, base = collect(rows)
        out[name] = {
            **base,
            "pairs_total": len(pairs),
            "same_condition": summary(pairs, "same_condition"),
            "condition_contrast": summary(pairs, "condition_contrast"),
            "same_condition_same_study": summary(pairs, "same_condition_same_study"),
            "condition_contrast_same_study": summary(pairs, "condition_contrast_same_study"),
            "same_condition_cross_study": summary(pairs, "same_condition") if False else None,
        }
        # 2x2 strata (same-condition vs contrast, same-study vs cross-study)
        for p in pairs:
            p["same_condition_cross_study"] = p["same_condition"] and not p["same_study"]
            p["condition_contrast_cross_study"] = p["condition_contrast"] and not p["same_study"]
        for typ in ("same_condition", "condition_contrast", "same_condition_same_study", "condition_contrast_same_study",
                    "same_condition_cross_study", "condition_contrast_cross_study", "same_condition_all5",
                    "contrast_all5", "same_condition_med_cfu", "contrast_med_cfu"):
            out[name][typ] = summary(pairs, typ)
        out[name]["contrast_minus_same_condition"] = diff_ci(pairs, "condition_contrast", "same_condition")
        out[name]["contrast_minus_same_condition_all5"] = diff_ci(pairs, "contrast_all5", "same_condition_all5")
        out[name]["contrast_minus_same_condition_med_cfu"] = diff_ci(pairs, "contrast_med_cfu", "same_condition_med_cfu")
        out[name]["n_all5_present_pairs"] = int(sum(1 for p in pairs if p["all5_present"]))
        out[name]["n_med_cfu_present_pairs"] = int(sum(1 for p in pairs if p["med_cfu_present"]))
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
