#!/usr/bin/env python3
"""Run one gated confirmatory split ('primary' or 'secondary'). Refuses without READY."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.pipeline import run_confirmatory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["primary", "secondary"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args()
    m = run_confirmatory(args.split, args.out_dir, do_bootstrap=not args.no_bootstrap)
    print(json.dumps({k: m[k] for k in ("mode", "n_rows", "n_groups", "n_peptides", "runtime_seconds")}, indent=1))


if __name__ == "__main__":
    main()
