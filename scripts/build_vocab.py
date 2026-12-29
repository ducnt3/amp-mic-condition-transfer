#!/usr/bin/env python3
"""Build the frozen categorical vocabulary from the snapshot (no labels used)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.data import load_rows
from amp_mic_condition_transfer.features import DEFAULT_VOCAB, build_vocab, save_vocab

def main():
    df = load_rows()
    vocab = build_vocab(df)
    save_vocab(vocab)
    for k, v in vocab.items():
        print(k, len(v), v)

if __name__ == "__main__":
    main()
