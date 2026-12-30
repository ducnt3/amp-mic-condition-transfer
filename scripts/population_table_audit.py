#!/usr/bin/env python3
"""Exact-point population counts by split for Table 1 (post-freeze reviewer request)."""
import json, sys
from pathlib import Path
PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.splits import dev_partition  # noqa: E402

OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "population-table-audit.json"


def main():
    ex = load_rows(); ex = ex[ex["exact_point"]].reset_index(drop=True)
    mask = dev_partition(ex.group_key)
    out = {"description": "population counts for Table 1, all on exact-point rows; peptide and species counts can overlap between development and confirmatory partitions",
           "full": {}, "development": {}, "confirmatory": {}}
    for name, sub in (("full", ex), ("development", ex[mask]), ("confirmatory", ex[~mask])):
        out[name] = {"rows": int(len(sub)), "groups": int(sub["group_key"].nunique()),
                     "peptides": int(sub["peptide_key"].nunique()), "species": int(sub["species"].nunique()),
                     "multi_row_groups": int((sub.groupby("group_key").size() >= 2).sum()),
                     "rows_in_multi_row_groups": int(sub.groupby("group_key").size().loc[lambda s: s >= 2].sum())}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
