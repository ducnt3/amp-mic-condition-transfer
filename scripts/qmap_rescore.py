#!/usr/bin/env python3
"""External public-benchmark rescore on QMAP (E. coli, canonical L-amino-acid, free termini).

Runs the QMAP benchmark protocol for all five predefined homology-aware splits with a linear model
on frozen ESM-2 (8M) mean-pooled embeddings, and for split 0 compares evaluation on QMAP's aggregated
per-peptide labels with evaluation on condition-resolved DBAASP exact-point rows matched by sequence.
Post-H2 external-validation experiment; QMAP data are downloaded from HuggingFace at runtime and not
redistributed.
Outputs results/verified/confirmatory-2026-12-29/qmap-rescore.json.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from transformers import AutoModel, AutoTokenizer

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402

OUT = PROJECT / "results" / "verified" / "confirmatory-2026-12-29" / "qmap-rescore.json"
MODEL = "facebook/esm2_t6_8M_UR50D"
ALLOWED = set("ACDEFGHIKLMNPQRSTVWYBXZOU")


def sanitize(seq: str) -> str:
    s = re.sub(r"\s+", "", (seq or "").upper())
    return "".join(ch if ch in ALLOWED else "X" for ch in s) or "X"


def embed(seqs: list[str]) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    torch.set_num_threads(4)
    out = np.zeros((len(seqs), 320), dtype=np.float32)
    order = np.argsort([len(s) for s in seqs])
    bs = 64
    with torch.no_grad():
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            batch = [sanitize(seqs[i]) for i in idx]
            enc = tok(batch, return_tensors="pt", padding=True)
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].bool().clone()
            special = torch.zeros_like(mask)
            special[:, 0] = True
            lengths = enc["attention_mask"].sum(1) - 1
            special[torch.arange(len(idx)), lengths] = True
            m = (mask & ~special).unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out[idx] = pooled.cpu().numpy().astype(np.float32)
    return out


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    t0 = time.time()
    from qmap.benchmark import QMAPBenchmark, DBAASPDataset

    filt = lambda x: (x.with_bacterial_targets(["Escherichia coli"]).with_canonical_only()
                      .with_l_aa_only().with_terminal_modification(False, False))
    full = filt(DBAASPDataset())
    tab = full.tabular(["sequence", "Escherichia coli"])
    seqs = tab["sequence"].str.upper().tolist()
    y = np.log10(tab["Escherichia coli"].to_numpy(dtype=float))
    print("QMAP filtered E. coli", len(seqs), flush=True)
    E = embed(seqs)
    seq_to_idx = {s: i for i, s in enumerate(seqs)}
    out = {"description": "post-H2 external benchmark rescore on QMAP (E. coli, canonical L-aa, free termini)",
           "model": f"Ridge(alpha=10) on frozen {MODEL} mean-pooled embeddings (320-d); log10 MIC target as in QMAP",
           "n_filtered_dataset": len(seqs)}
    splits = []
    for split in range(5):
        bench = filt(QMAPBenchmark(split=split))
        tb = bench.tabular(["sequence", "Escherichia coli"])
        test_seq = tb["sequence"].str.upper().tolist()
        test_y = np.log10(tb["Escherichia coli"].to_numpy(dtype=float))
        mask = bench.get_train_mask(full.sequences)
        train_idx = np.where(mask)[0]
        # only rows with finite target and needed sequence
        model = Ridge(alpha=10.0).fit(E[train_idx], y[train_idx])
        pred = model.predict(E[[seq_to_idx[s] for s in test_seq]])
        splits.append({"split": split, "n_train": int(len(train_idx)), "n_test": int(len(test_seq)),
                       "pearson_r": pearson(pred, test_y), "mae_log10": float(np.mean(np.abs(pred - test_y)))})
        if split == 0:
            # condition-resolved comparison on matched DBAASP v4 exact-point E. coli rows
            df = load_rows()
            ex = df[df["exact_point"] & df["species"].str.lower().eq("escherichia coli")
                    & df["nterm"].eq("FREE") & df["cterm"].eq("FREE")].reset_index(drop=True)
            test_map = dict(zip(test_seq, pred))
            ex["pred_log10"] = ex["sequence"].str.upper().map(test_map)
            ex = ex[ex["pred_log10"].notna()].copy()
            ex["y_log10"] = np.log10(ex["mic_uM"].to_numpy(dtype=float))
            # per-sequence metrics comparing aggregated QMAP label with condition-resolved rows
            agg = ex.groupby("sequence").agg(pred=("pred_log10", "first"), y_row=("y_log10", "mean"),
                                             y_qmap=("sequence", lambda s: 0.0), n_rows=("y_log10", "size"))
            qmap_map = dict(zip(test_seq, test_y))
            agg["y_qmap"] = [qmap_map.get(s) for s in agg.index]
            agg = agg.dropna(subset=["y_qmap"])
            out["split0_condition_resolved"] = {
                "n_matched_sequences": int(len(agg)), "n_exact_point_rows": int(len(ex)),
                "rows_per_matched_sequence_mean": float(agg["n_rows"].mean()),
                "pcc_aggregated_qmap_label_vs_pred": pearson(agg["pred"], agg["y_qmap"]),
                "mae_aggregated_qmap_label": float(np.mean(np.abs(agg["pred"] - agg["y_qmap"]))),
                "pcc_condition_resolved_row_label_vs_pred": pearson(ex["pred_log10"], ex["y_log10"]),
                "mae_condition_resolved_row_label": float(np.mean(np.abs(ex["pred_log10"] - ex["y_log10"]))),
                "pcc_matched_row_mean_vs_qmap_label": pearson(agg["y_row"], agg["y_qmap"]),
                "mae_matched_row_mean_vs_qmap_label": float(np.mean(np.abs(agg["y_row"] - agg["y_qmap"]))),
                "note": "prediction is one value per peptide from the QMAP split-0 model; condition-resolved labels are DBAASP v4 exact-point log10(uM) rows matched by sequence and E. coli species",
            }
    out["splits"] = splits
    out["summary"] = {
        "pearson_r_mean": float(np.mean([s["pearson_r"] for s in splits])),
        "pearson_r_min": float(np.min([s["pearson_r"] for s in splits])),
        "pearson_r_max": float(np.max([s["pearson_r"] for s in splits])),
        "mae_log10_mean": float(np.mean([s["mae_log10"] for s in splits])),
    }
    out["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
