#!/usr/bin/env python3
"""G3 artifacts: row reconciliation against the frozen kill test and feature/encoding counts.

Read-only on the frozen parsed snapshot; writes one JSON file for the H1 report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
PILOT_DIR = PROJECT_ROOT.parent / "invention-engine" / "pilots" / "inv-0080-amp-mic-condition-transfer"

from amp_mic_condition_transfer.data import load_rows
from amp_mic_condition_transfer.evaluate import contrast_pairs
from amp_mic_condition_transfer.features import DEFAULT_VOCAB, build_vocab, load_vocab
from amp_mic_condition_transfer.splits import dev_partition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "runs" / "g3-artifacts" / "artifacts.json"))
    args = ap.parse_args()

    df = load_rows()
    vocab = load_vocab()
    ex = df[df["exact_point"]].reset_index(drop=True)
    kill = json.loads((PILOT_DIR / "kill_test_results.json").read_text())
    vc = ex["group_key"].value_counts()
    pairs = contrast_pairs(ex)
    pair_groups = ex.loc[np.unique(pairs), "group_key"].nunique()

    def count(value, expected):
        return {"computed": int(value), "kill_test": int(expected), "match": int(value) == int(expected)}

    reconciliation = {
        "parsed_mic_rows": count(len(df), kill["counts"]["parsed_mic_rows"]),
        "exact_point_rows": count(len(ex), kill["counts"]["exact_point_rows"]),
        "groups_ge2_exact": count((vc >= 2).sum(), kill["counts"]["groups_ge2_exact"]),
        "exact_point_contrast_pairs": count(len(pairs), kill["counts"]["exact_point_contrast_pairs"]),
        "exact_point_pairs_with_group": count(pair_groups, kill["counts"]["exact_point_pairs_with_group"]),
        "group_key_nunique": int(ex["group_key"].nunique()),
        "peptide_key_nunique": int(ex["peptide_key"].nunique()),
        "strain_key_nunique": int(ex["strain_key"].nunique()),
        "species_nunique": int(ex["species"].nunique()),
        "study_id_nonunknown": int((ex["study_id"] != "unknown").sum()),
        "study_id_unknown_share": float((ex["study_id"] == "unknown").mean()),
    }

    def categorical_counts(series: pd.Series, levels: list[str], missing_label: str = "missing"):
        s = series.fillna("").astype(str).str.strip().str.lower()
        missing = int((s == "").sum())
        present = s[s != ""]
        in_vocab = int(present.isin(levels).sum())
        other = int((present != "").sum() - in_vocab)
        return {
            "rows": int(len(s)),
            "missing": missing,
            "present": int(len(present)),
            "n_raw_levels_present": int(present.nunique()),
            "n_vocab_levels": int(len(levels)),
            "rows_in_vocab": in_vocab,
            "rows_other_rare": other,
            "vocab_levels": levels,
        }

    from amp_mic_condition_transfer.features import parse_cfu_log10, parse_ionic, parse_ph

    cfu = ex["cfu"].fillna("").map(parse_cfu_log10)
    ionic = ex["ionic"].fillna("").map(parse_ionic)
    ph = ex["ph"].map(parse_ph)
    numeric = {}
    for name, s in (("cfu_log10", cfu), ("ionic", ionic), ("ph", ph)):
        ok = s.dropna()
        numeric[name] = {
            "rows": int(len(s)),
            "parsed": int(ok.size),
            "missing_or_unparseable": int(len(s) - ok.size),
            **({"min": float(ok.min()), "median": float(ok.median()), "max": float(ok.max())} if ok.size else {}),
        }

    from amp_mic_condition_transfer.features import PEPTIDE_FEATURES, peptide_descriptors

    pep = ex[["peptide_key", "sequence", "nterm", "cterm", "mw"]].drop_duplicates("peptide_key")
    desc = {pk: peptide_descriptors(seq, nterm, cterm, mw)
            for pk, seq, nterm, cterm, mw in pep.itertuples(index=False)}
    desc_df = pd.DataFrame.from_dict(desc, orient="index")[PEPTIDE_FEATURES]
    descriptor_counts = {
        "unique_peptides": int(len(desc_df)),
        "missing_by_descriptor": {c: int(desc_df[c].isna().sum()) for c in PEPTIDE_FEATURES},
        "nterm_counts": ex["nterm"].fillna("").value_counts().head(10).to_dict(),
        "cterm_counts": ex["cterm"].fillna("").value_counts().head(10).to_dict(),
        "nonstandard_letter_peptides": int(sum(any(ch not in "ACDEFGHIKLMNPQRSTVWY" for ch in (seq or "").upper())
                                              for seq in pep["sequence"])),
    }

    dev_mask = dev_partition(ex["group_key"])
    dev = ex[dev_mask].reset_index(drop=True)
    pool = ex[~dev_mask].reset_index(drop=True)
    dvc = dev["group_key"].value_counts()
    pvc = pool["group_key"].value_counts()
    splits = {
        "dev": {
            "rows": int(len(dev)),
            "groups": int(dev["group_key"].nunique()),
            "multi_row_groups": int((dvc >= 2).sum()),
            "rows_in_multi_row_groups": int(dvc[dvc >= 2].sum()),
            "contrast_pairs": int(len(contrast_pairs(dev))),
        },
        "confirmatory_pool": {
            "rows": int(len(pool)),
            "groups": int(pool["group_key"].nunique()),
            "peptides": int(pool["peptide_key"].nunique()),
            "species": int(pool["species"].nunique()),
            "multi_row_groups": int((pvc >= 2).sum()),
            "rows_in_multi_row_groups": int(pvc[pvc >= 2].sum()),
            "contrast_pairs": int(len(contrast_pairs(pool))),
        },
    }

    out = {
        "vocab_sha256": hashlib.sha256(Path(DEFAULT_VOCAB).read_bytes()).hexdigest(),
        "vocabulary_rebuild_matches_file": build_vocab(df) == vocab,
        "reconciliation": reconciliation,
        "features": {
            "medium": categorical_counts(ex["medium"], vocab["medium"]),
            "salt": categorical_counts(ex["salt"], vocab["salt"]),
            "species": categorical_counts(ex["species"], vocab["species"]),
            "numeric": numeric,
            "peptide_descriptors": descriptor_counts,
        },
        "splits": splits,
    }
    out["features"]["medium"].pop("vocab_levels")
    out["features"]["salt"].pop("vocab_levels")
    out["features"]["species"].pop("vocab_levels")
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str)[:4500])


if __name__ == "__main__":
    main()
