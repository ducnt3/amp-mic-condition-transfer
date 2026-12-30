#!/usr/bin/env python3
"""Sensitivity description: exact-duplicate rows retained vs removed (post-freeze reviewer request)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import parse_snapshot, DEFAULT_PILOT_DIR  # noqa: E402
from amp_mic_condition_transfer.evaluate import _differs  # noqa: E402

OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "dedup-sensitivity.json"


def summarize(df):
    ex = df[df["exact_point"]].reset_index(drop=True)
    recs = ex[["group_key", "medium", "salt", "cfu", "ph", "ionic", "mic_uM"]].to_dict("records")
    idx = ex.groupby("group_key", sort=False).indices
    contrast, same = [], []
    for g, pos in idx.items():
        if len(pos) < 2:
            continue
        for i in range(len(pos)):
            a = recs[pos[i]]
            for j in range(i + 1, len(pos)):
                b = recs[pos[j]]
                d = abs(np.log2(a["mic_uM"] / b["mic_uM"]))
                if _differs(a["medium"], b["medium"], a["salt"], b["salt"], a["cfu"], b["cfu"],
                            a["ph"], b["ph"], a["ionic"], b["ionic"]):
                    contrast.append(d)
                else:
                    same.append(d)
    def stat(vals):
        v = np.array(vals, float)
        return {"n_pairs": int(len(v)), "frac_ge_twofold": float((v >= 1).mean()) if len(v) else None,
                "frac_ge_fourfold": float((v >= 2).mean()) if len(v) else None,
                "median_abs_log2": float(np.median(v)) if len(v) else None}
    return {"n_exact_rows": int(len(ex)), "n_groups": int(ex["group_key"].nunique()),
            "condition_contrast": stat(contrast), "no_detected_contrast": stat(same)}


def main():
    t0 = time.time()
    dedup_df, c_dedup = parse_snapshot(DEFAULT_PILOT_DIR, dedupe=True)
    raw_df, c_raw = parse_snapshot(DEFAULT_PILOT_DIR, dedupe=False)
    out = {
        "description": "post-freeze sensitivity retaining exact-duplicate rows (dedupe disabled in parser; exploratory, not preregistered)",
        "dedup_applied": summarize(dedup_df),
        "dedup_disabled": summarize(raw_df),
        "rows_dropped_exact_duplicate": int(c_dedup["rows_dropped_exact_duplicate"]),
        "counts_dedup": {k: int(c_dedup[k]) for k in ("rows_dropped_exact_duplicate", "mic_rows_deduped", "parsed_mic_rows", "exact_point_rows")},
        "counts_raw": {k: int(c_raw.get(k, 0)) for k in ("rows_dropped_exact_duplicate", "mic_rows_deduped", "parsed_mic_rows", "exact_point_rows")},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
