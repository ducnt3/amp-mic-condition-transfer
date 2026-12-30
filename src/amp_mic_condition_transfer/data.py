"""Load and parse the frozen DBAASP v4 snapshot.

The parsing functions implement the frozen kill-test protocol
(pilots/inv-0080-amp-mic-condition-transfer/protocol.yaml, SHA-256
60e82d84ee97fc6719bde463cd2dc13d7029862ff24951f4955fed3cad4a06dd) so that the
confirmatory harness analyses exactly the rows the kill test counted.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

AA_MASS = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "E": 129.1155, "Q": 128.1307, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}
H2O = 18.01528
AMIDE_SHIFT = -0.98474
ACETYL_SHIFT = 42.0367

EXACT_RE = re.compile(r"^\d+(?:\.\d+)?$|^\.\d+$")
NUM = r"\d+(?:\.\d+)?|\.\d+"
RANGE_RE = re.compile(rf"^({NUM})\s*(?:-|–|to)\s*({NUM})$", re.I)
INEQ_RE = re.compile(rf"^(>=|=>|≥|>|<=|=<|≤|<)\s*({NUM})$")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PILOT_DIR = PROJECT_ROOT.parent / "invention-engine" / "pilots" / "inv-0080-amp-mic-condition-transfer"
DEFAULT_CACHE = PROJECT_ROOT / "data" / "cache" / "parsed_mic_rows.parquet"

# Counts asserted against the frozen kill-test result (kill_test_results.json).
EXPECTED_COUNTS = {
    "records_loaded": 25542,
    "records_monomer": 24867,
    "mic_rows_deduped": 136971,
    "parsed_mic_rows": 133456,
    "exact_point_rows": 96604,
}


def norm_text(v) -> str:
    if v is None:
        return ""
    return re.sub(r"\s+", " ", str(v).strip()).lower()


def name_of(v) -> str:
    if isinstance(v, dict):
        n = v.get("name")
        return "" if n is None else str(n).strip()
    if isinstance(v, str):
        return v.strip()
    return ""


def term_key(rec, f1, f2) -> str:
    for f in (f1, f2):
        v = rec.get(f)
        if isinstance(v, dict):
            nm = (v.get("name") or "").strip()
            if nm:
                return nm.upper()
        elif isinstance(v, str) and v.strip():
            return v.strip().upper()
    return "FREE"


def molecular_weight(rec):
    for sm in rec.get("smiles") or []:
        if not isinstance(sm, dict):
            continue
        s = (sm.get("smiles") or "").strip()
        if not s:
            continue
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                mw = Descriptors.MolWt(mol)
                if mw and mw > 0:
                    return float(mw), "smiles"
        except Exception:
            continue
    seq = (rec.get("sequence") or "").strip()
    if seq and all(ch.upper() in AA_MASS for ch in seq):
        nterm = term_key(rec, "nTerminus", "nterminus")
        cterm = term_key(rec, "cTerminus", "cterminus")
        if nterm in ("FREE", "ACE") and cterm in ("FREE", "AMD"):
            mw = sum(AA_MASS[ch.upper()] for ch in seq) + H2O
            if cterm == "AMD":
                mw += AMIDE_SHIFT
            if nterm == "ACE":
                mw += ACETYL_SHIFT
            return float(mw), "residue_sum"
    return None, None


def parse_unit(unit_name):
    if unit_name is None:
        return None, None
    u = norm_text(unit_name).replace(" ", "")
    for ch in ("\u00b5", "\u03bc", "\u03a5"):
        u = u.replace(ch, "u")
    if u in ("ug/ml", "mcg/ml", "mg/l"):
        return "mass", 1.0
    if u == "mg/ml":
        return "mass", 1000.0
    if u == "ng/ml":
        return "mass", 0.001
    if u == "um":
        return "molar", 1.0
    if u == "mm":
        return "molar", 1000.0
    if u == "nm":
        return "molar", 0.001
    return "unknown", None


def parse_conc(c):
    if c is None:
        return {"type": "unparseable", "raw": ""}
    s = str(c).strip().replace("\u2013", "-")
    if EXACT_RE.match(s):
        v = float(s)
        if v > 0:
            return {"type": "exact", "value": v, "raw": c}
        return {"type": "unparseable", "raw": c, "reason": "nonpositive"}
    m = RANGE_RE.match(s)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        if lo > 0 and hi > 0:
            if lo > hi:
                lo, hi = hi, lo
            return {"type": "range", "lo": lo, "hi": hi, "raw": c}
        return {"type": "unparseable", "raw": c, "reason": "nonpositive"}
    m = INEQ_RE.match(s.replace(" ", ""))
    if m:
        op = m.group(1).replace("=>", ">=").replace("=<", "<=").replace("≥", ">=").replace("≤", "<=")
        b = float(m.group(2))
        if b > 0:
            return {"type": "ineq", "op": op, "bound": b, "raw": c}
        return {"type": "unparseable", "raw": c, "reason": "nonpositive"}
    return {"type": "unparseable", "raw": c}


def _scale(conc, factor):
    t = conc["type"]
    if t == "exact":
        return {"exact": conc["value"] * factor}
    if t == "range":
        return {"lo": conc["lo"] * factor, "hi": conc["hi"] * factor}
    if t == "ineq":
        return {"op": conc["op"], "bound": conc["bound"] * factor}
    return {}


def to_uM_and_ugml(conc, unit_class, factor, mw):
    out = {"uM": None, "ugml": None}
    if unit_class == "molar":
        out["uM"] = _scale(conc, factor)
        if mw:
            out["ugml"] = _scale(conc, factor * mw / 1000.0)
    elif unit_class == "mass":
        out["ugml"] = _scale(conc, factor)
        if mw:
            out["uM"] = _scale(conc, factor * 1000.0 / mw)
    return out


def norm_ref(r) -> str:
    return re.sub(r"\s+", " ", str(r).strip()) if r is not None else ""


def load_manifest(pilot_dir: Path | str = DEFAULT_PILOT_DIR) -> dict:
    return json.loads((Path(pilot_dir) / "fetch_manifest.json").read_text())


def parse_snapshot(pilot_dir: Path | str = DEFAULT_PILOT_DIR, dedupe: bool = True) -> tuple[pd.DataFrame, dict]:
    """Parse every MIC row of the frozen snapshot; return (rows DataFrame, counts)."""
    pilot_dir = Path(pilot_dir)
    rec_dir = pilot_dir / "raw" / "records"
    manifest = load_manifest(pilot_dir)
    counts = collections.Counter()
    records = []
    for pid_s, meta in manifest["records"].items():
        if meta.get("status") is None:
            continue
        rec = json.loads((rec_dir / f"{pid_s}.json").read_text())
        records.append(rec)
    counts["records_loaded"] = len(records)

    all_activities_by_pk = collections.defaultdict(list)
    pk_meta = {}
    for rec in records:
        rid = rec.get("id")
        comp = name_of(rec.get("complexity")).lower()
        if comp != "monomer":
            counts["records_non_monomer"] += 1
            continue
        counts["records_monomer"] += 1
        seq = (rec.get("sequence") or "").strip()
        nterm = term_key(rec, "nTerminus", "nterminus")
        cterm = term_key(rec, "cTerminus", "cterminus")
        pk = (seq, nterm, cterm)
        mw, _method = molecular_weight(rec)
        # Global study (publication) id: row["reference"] indexes the record's `articles` list
        # by 1-based position; the id is the article's PubMed id (else DBAASP article id).
        study_ids = []
        for art in rec.get("articles") or []:
            if not isinstance(art, dict):
                study_ids.append("")
                continue
            pub = (art.get("pubmed") or {}).get("pubmedId") if isinstance(art.get("pubmed"), dict) else None
            study_ids.append(str(pub) if pub else f"art:{art.get('id')}")
        if pk not in pk_meta:
            pk_meta[pk] = {"mw": mw, "records": []}
        pk_meta[pk]["records"].append(rid)
        for row in rec.get("targetActivities") or []:
            sp = row.get("targetSpecies")
            strain_raw = sp.get("name") if isinstance(sp, dict) else (sp if isinstance(sp, str) else "")
            strain_raw = "" if strain_raw is None else str(strain_raw).strip()
            strain_key = norm_text(strain_raw)
            med = row.get("medium") or {}
            if isinstance(med, dict):
                med_key = norm_text(med.get("name")) or norm_text(med.get("description"))
            else:
                med_key = norm_text(med)
            unit_raw = name_of(row.get("unit"))
            ph_raw = row.get("ph")
            ph_val = None
            if ph_raw is not None and str(ph_raw).strip() != "":
                try:
                    ph_val = float(str(ph_raw).strip())
                except ValueError:
                    ph_val = None
            salt_key = norm_text(row.get("saltType"))
            cfu_key = norm_text(row.get("cfu")).replace(" ", "")
            ionic_key = norm_text(row.get("ionicStrength"))
            act = row.get("activity")
            dedupe_key = (
                strain_key, str(row.get("activityMeasureValue") or "").strip(),
                str(row.get("concentration") or "").strip(), unit_raw,
                med_key, salt_key, cfu_key, None if ph_val is None else ph_val,
                ionic_key, norm_ref(row.get("reference")), act,
            )
            ref_str = norm_ref(row.get("reference"))
            idxs = [int(tok) for tok in re.findall(r"\d+", ref_str)]
            mapped = [study_ids[i - 1] for i in idxs if 1 <= i <= len(study_ids) and study_ids[i - 1]]
            if not mapped and len(study_ids) == 1 and study_ids[0]:
                mapped = [study_ids[0]]
            study_id = "+".join(sorted(set(mapped))) if mapped else "unknown"
            all_activities_by_pk[pk].append({
                "pk": pk, "record_id": rid, "dedupe_key": dedupe_key,
                "strain_raw": strain_raw, "strain_key": strain_key,
                "measure": str(row.get("activityMeasureValue") or "").strip(),
                "measure_group": name_of(row.get("activityMeasureGroup")),
                "concentration_raw": row.get("concentration"),
                "unit_raw": unit_raw, "medium": med_key, "salt": salt_key,
                "cfu": cfu_key, "ph": ph_val, "ionic": ionic_key,
                "reference": ref_str, "study_id": study_id, "activity": act,
            })

    out_rows = []
    for pk, rows in all_activities_by_pk.items():
        seen = set()
        for r in rows:
            dk = r["dedupe_key"]
            if dedupe:
                if dk in seen:
                    counts["rows_dropped_exact_duplicate"] += 1
                    continue
                seen.add(dk)
            m = r["measure"].upper()
            g = (r["measure_group"] or "").upper()
            if not (m == "MIC" or g == "MIC"):
                continue
            counts["mic_rows_deduped"] += 1
            unit_class, factor = parse_unit(r["unit_raw"])
            conc = parse_conc(r["concentration_raw"])
            parsed = unit_class in ("mass", "molar") and conc["type"] in ("exact", "range", "ineq")
            mw = pk_meta[pk]["mw"]
            convertible = bool(parsed and (unit_class == "molar" or (unit_class == "mass" and mw)))
            if not parsed:
                if unit_class == "unknown":
                    counts["mic_unknown_unit"] += 1
                if conc["type"] == "unparseable":
                    counts["mic_unparseable_concentration"] += 1
                continue
            counts["parsed_mic_rows"] += 1
            vals = to_uM_and_ugml(conc, unit_class, factor, mw) if convertible else {"uM": None, "ugml": None}
            exact_point = bool(conc["type"] == "exact" and conc["value"] > 0 and convertible and r["strain_key"])
            if exact_point:
                counts["exact_point_rows"] += 1
            seq, nterm, cterm = r["pk"]
            out_rows.append({
                "record_id": r["record_id"],
                "sequence": seq, "nterm": nterm, "cterm": cterm,
                "peptide_key": "|".join(r["pk"]),
                "mw": mw,
                "strain_raw": r["strain_raw"], "strain_key": r["strain_key"],
                "species": " ".join(r["strain_key"].split()[:2]),
                "group_key": r["pk"][0] + "|" + r["pk"][1] + "|" + r["pk"][2] + "||" + r["strain_key"],
                "concentration_raw": "" if r["concentration_raw"] is None else str(r["concentration_raw"]),
                "unit_raw": r["unit_raw"], "unit_class": unit_class,
                "conc_type": conc["type"],
                "parsed": True, "convertible": convertible, "exact_point": exact_point,
                "mic_uM": vals["uM"]["exact"] if exact_point else None,
                "mic_ugml": vals["ugml"]["exact"] if (exact_point and vals["ugml"]) else None,
                "medium": r["medium"], "salt": r["salt"], "cfu": r["cfu"],
                "ph": r["ph"], "ionic": r["ionic"],
                "reference": r["reference"], "study_id": r["study_id"], "activity": r["activity"],
            })

    df = pd.DataFrame(out_rows)
    if dedupe:
        for key, expected in EXPECTED_COUNTS.items():
            if counts[key] != expected:
                raise AssertionError(f"parsed count mismatch for {key}: {counts[key]} != {expected}")
    return df, dict(counts)


def load_rows(cache: Path | str = DEFAULT_CACHE, pilot_dir: Path | str = DEFAULT_PILOT_DIR) -> pd.DataFrame:
    cache = Path(cache)
    if cache.exists():
        return pd.read_parquet(cache)
    df, _ = parse_snapshot(pilot_dir)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def snapshot_manifest_sha256(pilot_dir: Path | str = DEFAULT_PILOT_DIR) -> str:
    p = Path(pilot_dir) / "fetch_manifest.json"
    return hashlib.sha256(p.read_bytes()).hexdigest()
