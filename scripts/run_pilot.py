#!/usr/bin/env python3
"""Run the G3 dev-partition pilot (Ridge M0/M1/M2, 4 group folds inside the 20% dev partition)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.pipeline import run_dev_pilot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/runs/pilot-dev-slice")
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args()
    m = run_dev_pilot(args.out_dir, do_bootstrap=not args.no_bootstrap)
    print(json.dumps({
        "n_dev_rows": m["n_dev_rows"],
        "runtime_seconds": m["runtime_seconds"],
        "models": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in m["models"].items()},
        "delta_mae": m["delta_mae"],
        "concordance_M2_vs_chance": m["concordance_M2_vs_chance"],
        "predictions_sha256": m["predictions_sha256"],
        "bootstrap": m.get("bootstrap", {}).get("delta_mae"),
    }, indent=1))


if __name__ == "__main__":
    main()
