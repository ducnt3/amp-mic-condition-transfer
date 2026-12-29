"""Deterministic peptide descriptors and assay-condition encoding.

Peptide descriptors use fixed sequence formulas (Kyte-Doolittle hydropathy, EMBOSS pKa
set); the molecular weight comes from the frozen parsing step (RDKit MolWt from SMILES
when available). Condition fields follow the frozen parse rules documented in
research/preregistration.md.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCAB = PROJECT_ROOT / "configs" / "feature_vocab.json"

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
PKA_POS = {"NTERM": 8.6, "K": 10.8, "R": 12.5, "H": 6.5}
PKA_NEG = {"CTERM": 3.6, "D": 3.9, "E": 4.1, "C": 8.5, "Y": 10.1}
AROMATIC = set("FWYH")
HYDROPHOBIC = set("AILVMFWY")

PEPTIDE_FEATURES = [
    "pep_length", "pep_mw", "pep_net_charge_ph7", "pep_gravy",
    "pep_aromatic_fraction", "pep_hydrophobic_fraction", "pep_pi",
]

# Frozen categorical vocabularies (built from the full snapshot without labels).
MEDIUM_MIN_COUNT = 100
MEDIUM_MAX_LEVELS = 25
SALT_MIN_COUNT = 50
SALT_MAX_LEVELS = 20
SPECIES_MIN_COUNT = 50
SPECIES_MAX_LEVELS = 50

CFU_RE = re.compile(r"^(\d+(?:\.\d+)?)e(\d+)(?:-(\d+(?:\.\d+)?)e(\d+))?$")
SUM_RE = re.compile(r"^\d+(?:\.\d+)?(?:\s*\+\s*\d+(?:\.\d+)?)+$")
RANGE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$")


def peptide_descriptors(sequence: str, nterm: str = "FREE", cterm: str = "FREE", mw: float | None = None) -> dict:
    seq = "".join(ch for ch in (sequence or "").strip().upper() if ch in STANDARD_AA)
    n = len(seq)
    out = {
        "pep_length": float(len((sequence or "").strip())),
        "pep_mw": float(mw) if mw is not None and not (isinstance(mw, float) and math.isnan(mw)) else np.nan,
        "pep_net_charge_ph7": np.nan,
        "pep_gravy": np.nan,
        "pep_aromatic_fraction": np.nan,
        "pep_hydrophobic_fraction": np.nan,
        "pep_pi": np.nan,
    }
    if n == 0:
        return out
    counts = {aa: seq.count(aa) for aa in STANDARD_AA}

    def charge(ph: float) -> float:
        pos = 0.0
        if nterm.upper() != "ACE":
            pos += 1.0 / (1.0 + 10.0 ** (ph - PKA_POS["NTERM"]))
        for aa in ("K", "R", "H"):
            pos += counts[aa] / (1.0 + 10.0 ** (ph - PKA_POS[aa]))
        neg = 0.0
        if cterm.upper() != "AMD":
            neg += 1.0 / (1.0 + 10.0 ** (PKA_NEG["CTERM"] - ph))
        for aa in ("D", "E", "C", "Y"):
            neg += counts[aa] / (1.0 + 10.0 ** (PKA_NEG[aa] - ph))
        return pos - neg

    out["pep_net_charge_ph7"] = charge(7.0)
    out["pep_gravy"] = sum(KYTE_DOOLITTLE[aa] * counts[aa] for aa in STANDARD_AA) / n
    out["pep_aromatic_fraction"] = sum(counts[aa] for aa in AROMATIC) / n
    out["pep_hydrophobic_fraction"] = sum(counts[aa] for aa in HYDROPHOBIC) / n
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if charge(mid) > 0:
            lo = mid
        else:
            hi = mid
    out["pep_pi"] = (lo + hi) / 2.0
    return out


def parse_cfu_log10(raw: str) -> float:
    s = (raw or "").strip().lower().replace(" ", "")
    m = CFU_RE.match(s)
    if not m:
        return np.nan
    v1 = math.log10(float(m.group(1))) + int(m.group(2))
    if m.group(3):
        v2 = math.log10(float(m.group(3))) + int(m.group(4))
        return (v1 + v2) / 2.0
    return v1


def parse_ionic(raw: str) -> float:
    s = (raw or "").strip()
    if not s:
        return np.nan
    try:
        return float(s)
    except ValueError:
        pass
    if SUM_RE.match(s):
        return float(sum(float(x) for x in re.split(r"\s*\+\s*", s)))
    return np.nan


def parse_ph(raw) -> float:
    if raw is None:
        return np.nan
    s = str(raw).strip()
    if not s:
        return np.nan
    try:
        return float(s)
    except ValueError:
        pass
    m = RANGE_RE.match(s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0
    return np.nan


def build_vocab(df: pd.DataFrame) -> dict:
    """Build frozen categorical vocabularies from exact-point rows (no labels used)."""
    ex = df[df["exact_point"]].copy()
    ex["medium_norm"] = ex["medium"].fillna("").str.strip().str.lower()
    ex["salt_norm"] = ex["salt"].fillna("").str.strip().str.lower()

    def levels(series: pd.Series, min_count: int, max_levels: int) -> list[str]:
        vc = series[series != ""].value_counts()
        keep = [str(k) for k, c in vc.items() if c >= min_count]
        keep = sorted(keep, key=lambda k: (-int(vc[k]), k))[:max_levels]
        return sorted(keep)

    return {
        "medium": levels(ex["medium_norm"], MEDIUM_MIN_COUNT, MEDIUM_MAX_LEVELS),
        "salt": levels(ex["salt_norm"], SALT_MIN_COUNT, SALT_MAX_LEVELS),
        "species": levels(ex["species"], SPECIES_MIN_COUNT, SPECIES_MAX_LEVELS),
    }


def save_vocab(vocab: dict, path: Path | str = DEFAULT_VOCAB) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(vocab, indent=1, sort_keys=True) + "\n")


def load_vocab(path: Path | str = DEFAULT_VOCAB) -> dict:
    return json.loads(Path(path).read_text())


def _cat(value: str, levels: list[str], missing_label: str) -> str:
    v = (value or "").strip().lower()
    if not v:
        return missing_label
    return v if v in levels else "other"


def condition_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row condition columns used by the condition-aware model."""
    return pd.DataFrame({
        "medium_cat": df["medium"].fillna("").map(lambda v: _cat(v, [], "x")),  # replaced in encode
        "medium_norm": df["medium"].fillna("").str.strip().str.lower(),
        "salt_norm": df["salt"].fillna("").str.strip().str.lower(),
        "cfu_log10": df["cfu"].fillna("").map(parse_cfu_log10),
        "ionic_val": df["ionic"].fillna("").map(parse_ionic),
        "ph_val": df["ph"].map(parse_ph),
    })


def build_design_frames(df: pd.DataFrame, vocab: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return (X_blind, X_cond_extra, y) for exact-point rows.

    X_blind: peptide descriptors + species one-hot + strain_key (raw, for train-only target
    encoding) + peptide_key (raw, for cached descriptors).
    X_cond_extra: condition one-hot/numeric + missing indicators.
    y: log2 MIC in uM.
    """
    rows = df[df["exact_point"]].reset_index(drop=True)
    y = np.log2(rows["mic_uM"].to_numpy(dtype=np.float64))

    # peptide descriptors, cached by peptide key
    pep_feats = {}
    for pk, seq, nterm, cterm, mw in rows[["peptide_key", "sequence", "nterm", "cterm", "mw"]].drop_duplicates("peptide_key").itertuples(index=False):
        pep_feats[pk] = peptide_descriptors(seq, nterm, cterm, mw)
    pep_df = pd.DataFrame.from_dict(pep_feats, orient="index")[PEPTIDE_FEATURES].reindex(rows["peptide_key"].to_numpy())
    pep_df.index = rows.index

    blind = pep_df.copy()
    blind["strain_key"] = rows["strain_key"].to_numpy()
    blind["peptide_key"] = rows["peptide_key"].to_numpy()
    blind["species"] = rows["species"].to_numpy()

    species_levels = vocab["species"]
    sp = rows["species"].map(lambda v: v if v in species_levels else "other")
    sp_cols = [f"species_{l}" for l in species_levels] + ["species_other"]
    sp_dummies = pd.get_dummies(sp, prefix="species", dtype=np.float64).reindex(columns=sp_cols, fill_value=0.0)
    blind = pd.concat([blind, sp_dummies], axis=1)

    cond = pd.DataFrame(index=rows.index)
    med = rows["medium"].fillna("").str.strip().str.lower().map(lambda v: "missing" if not v else (v if v in vocab["medium"] else "other"))
    salt = rows["salt"].fillna("").str.strip().str.lower().map(lambda v: "missing" if not v else (v if v in vocab["salt"] else "other"))
    med_cols = [f"medium_{l}" for l in vocab["medium"]] + ["medium_other", "medium_missing"]
    salt_cols = [f"salt_{l}" for l in vocab["salt"]] + ["salt_other", "salt_missing"]
    med_d = pd.get_dummies(med, prefix="medium", dtype=np.float64).reindex(columns=med_cols, fill_value=0.0)
    salt_d = pd.get_dummies(salt, prefix="salt", dtype=np.float64).reindex(columns=salt_cols, fill_value=0.0)
    cfu_log10 = rows["cfu"].fillna("").map(parse_cfu_log10)
    ionic_val = rows["ionic"].fillna("").map(parse_ionic)
    ph_val = rows["ph"].map(parse_ph)
    cond["cfu_log10"] = cfu_log10
    cond["cfu_missing"] = cfu_log10.isna().astype(np.float64)
    cond["ionic_val"] = ionic_val
    cond["ionic_missing"] = ionic_val.isna().astype(np.float64)
    cond["ph_val"] = ph_val
    cond["ph_missing"] = ph_val.isna().astype(np.float64)
    cond = pd.concat([cond, med_d, salt_d], axis=1)

    return blind, cond, pd.Series(y, name="y")
