#!/usr/bin/env python3
"""Audit missing study provenance in the confirmatory pool (post-freeze reviewer request)."""
import json, sys
from pathlib import Path
PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.splits import dev_partition  # noqa: E402

OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "study-provenance-audit.json"


def main():
    ex = load_rows(); ex = ex[ex["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    unk = pool["study_id"].astype(str) == "unknown"
    out = {"description": "study provenance completeness audit on confirmatory pool",
           "n_rows": int(len(pool)), "n_unknown_rows": int(unk.sum()),
           "pct_unknown_rows": float(100 * unk.mean()), "n_unknown_groups": int(pool.loc[unk, "group_key"].nunique()),
           "unknown_rows_form_one_component": bool(pool.loc[unk, "study_id"].nunique() <= 1)}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
