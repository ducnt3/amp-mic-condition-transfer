#!/usr/bin/env python3
"""Compute frozen mean-pooled ESM-2 (8M) embeddings for every unique peptide in the exact-point snapshot.

Post-H2 experiment for G5.5 review (competitive pretrained sequence representation). Model:
facebook/esm2_t6_8M_UR50D (320-dim), frozen weights, mean pooling over non-special tokens,
sequences sanitised to the ESM alphabet (characters outside ACDEFGHIKLMNPQRSTVWYBXZOU -> X).
Writes data/cache/esm2_8m_peptide_embeddings.parquet keyed by peptide_key.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.data import load_rows

OUT = Path(__file__).resolve().parents[1] / "data" / "cache" / "esm2_8m_peptide_embeddings.parquet"
META = Path(__file__).resolve().parents[1] / "results" / "verified" / "design-2026-12-29" / "esm2-8m-embeddings-meta.json"
MODEL = "facebook/esm2_t6_8M_UR50D"
ALLOWED = set("ACDEFGHIKLMNPQRSTVWYBXZOU")


def sanitize(seq: str) -> str:
    s = re.sub(r"\s+", "", (seq or "").upper())
    return "".join(ch if ch in ALLOWED else "X" for ch in s) or "X"


def main() -> int:
    t0 = time.time()
    df = load_rows()
    ex = df[df["exact_point"]]
    pep = ex[["peptide_key", "sequence"]].drop_duplicates("peptide_key").reset_index(drop=True)
    pep["clean"] = pep["sequence"].map(sanitize)
    pep["len"] = pep["clean"].str.len()
    print("unique peptides", len(pep), "max len", pep["len"].max(), "total residues", int(pep["len"].sum()))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    torch.set_num_threads(4)
    order = np.argsort(pep["len"].to_numpy(), kind="stable")
    embs = np.zeros((len(pep), 320), dtype=np.float32)
    bs = 64
    with torch.no_grad():
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            seqs = pep["clean"].to_numpy()[idx].tolist()
            enc = tok(seqs, return_tensors="pt", padding=True)
            out = model(**enc).last_hidden_state
            # mean over non-special, non-pad tokens
            mask = enc["attention_mask"].bool().clone()
            special = torch.zeros_like(mask)
            special[:, 0] = True  # cls
            if enc["attention_mask"].sum(1).min() > 1:
                # eos positions: last non-pad token per row
                lengths = enc["attention_mask"].sum(1) - 1
                special[torch.arange(len(idx)), lengths] = True
            mask = mask & ~special
            m = mask.unsqueeze(-1).float()
            pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
            embs[idx] = pooled.cpu().numpy().astype(np.float32)
            if start % (bs * 20) == 0:
                print(f"  {start + len(idx)}/{len(pep)} {time.time() - t0:.1f}s", flush=True)
    out = pd.DataFrame(embs, columns=[f"esm_{i:03d}" for i in range(embs.shape[1])])
    out.insert(0, "peptide_key", pep["peptide_key"].to_numpy())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    meta = {
        "model": MODEL, "embedding_dim": 320, "pooling": "mean over non-special non-pad tokens",
        "sanitization": "characters outside ESM alphabet -> X; empty -> X", "n_peptides": int(len(pep)),
        "n_rows": int(len(out)), "file": str(OUT.relative_to(Path(__file__).resolve().parents[1])),
        "file_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    META.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
