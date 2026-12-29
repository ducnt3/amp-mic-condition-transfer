#!/usr/bin/env python3
"""Summarise parsed MIC rows (parse-type shares, unit classes, condition-field coverage)."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.data import load_rows


def main() -> int:
    df = load_rows()
    p = df[df["parsed"]]
    n = len(p)
    out = {
        "parsed_mic_rows": int(n),
        "exact_point_rows": int(df["exact_point"].sum()),
        "conc_type_share": {k: float(v) for k, v in p["conc_type"].value_counts(normalize=True).items()},
        "unit_class_share": {k: float(v) for k, v in p["unit_class"].value_counts(normalize=True).items()},
        "field_coverage_share": {
            "medium": float((p["medium"].fillna("").str.strip() != "").mean()),
            "cfu": float((p["cfu"].fillna("").str.strip() != "").mean()),
            "salt": float((p["salt"].fillna("").str.strip() != "").mean()),
            "ionic": float((p["ionic"].fillna("").str.strip() != "").mean()),
            "ph": float(p["ph"].notna().mean()),
        },
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
