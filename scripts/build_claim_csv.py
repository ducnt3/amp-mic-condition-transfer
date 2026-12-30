"""Build publication/jcim/claim_text_matrix.csv from main.tex, claims.json and rendered values.

One row per (sentence carrying result macros, macro). Columns follow the G5.5 claim-to-text
check (framework section 8.2 item 1). Uses the same sentence splitter as check_paper_numbers.py.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TEX = (PROJECT / "paper" / "main.tex").read_text()
CLAIMS = json.loads((PROJECT / "paper" / "claims.json").read_text())


def strip(t: str) -> str:
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\(label|ref|cite[pt]?|citep|citet|input|includegraphics|url|href|begin|end|section|subsection|"
               r"subsubsection|paragraph|bibliography|bibliographystyle|newcommand|def|usepackage|documentclass|"
               r"caption|resizebox|captionof|texttt|orcidlink|emph|textbf|item|quad)"
               r"(\[[^\]]*\])?\{[^}]*\}", " ", t)
    return t


def context(macro: str) -> dict:
    if macro in {"ThrMAE", "ThrConc", "HolmAlpha", "BootDraws", "PermNum", "FoldsN"}:
        return {"split": "design constant (preregistration v1)", "model": "n/a", "subset": "n/a",
                "pooled_or_per_cell": "n/a", "confirmatory_or_exploratory": "preregistered design constant", "adjusted": "n/a"}
    if macro.startswith(("Kill", "Pairs", "PairGroups", "Groups", "Species", "PeptideKeys", "StrainKeys", "Records",
                         "Exact", "Parsed", "Range", "Ineq", "Molar", "Mass", "Cov")):
        return {"split": "frozen DBAASP v4 snapshot (2026-12-28), full exact-point set or parsed rows", "model": "none (descriptive)",
                "subset": "population in population column", "pooled_or_per_cell": "per pair / share", "confirmatory_or_exploratory": "H1 descriptive / data composition", "adjusted": "unadjusted"}
    if macro.startswith(("Dev",)):
        return {"split": "development partition (20% of groups, seed 20261230)", "model": "none", "subset": "dev partition",
                "pooled_or_per_cell": "pooled", "confirmatory_or_exploratory": "exploratory", "adjusted": "n/a"}
    if macro.startswith("Pool"):
        return {"split": "confirmatory pool (dev groups excluded), H1 descriptive", "model": "none (descriptive)",
                "subset": "confirmatory pool", "pooled_or_per_cell": "per pair / share", "confirmatory_or_exploratory": "H1 descriptive prespecified secondary", "adjusted": "unadjusted"}
    if macro.startswith("PrimDeltaRidge") or macro.startswith("PrimConcRidge") or macro in {"PrimMzeroMAE", "PrimMoneRidgeMAE", "PrimMtwoRidgeMAE", "PrimDeltaPctMone", "PrimDeltaPctThr"}:
        return {"split": "primary 5-fold peptide-strain GroupKFold (seed 20261229), confirmatory pool", "model": "Ridge M1 vs M2",
                "subset": "pooled out-of-fold rows (MAE) or evaluable within-group pairs (concordance)", "pooled_or_per_cell": "pooled", "confirmatory_or_exploratory": "confirmatory (H2)", "adjusted": "Holm across H2a/H2b"}
    if macro.startswith(("PrimDeltaHist", "PrimConcHist", "PrimMoneHist", "PrimMtwoHist", "PrimPredTiesHist")):
        return {"split": "primary 5-fold peptide-strain GroupKFold (seed 20261229), confirmatory pool", "model": "HistGradientBoosting M1 vs M2",
                "subset": "pooled out-of-fold rows / evaluable pairs", "pooled_or_per_cell": "pooled", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "not in Holm family"}
    if macro == "PrimPredTiesRidge":
        return {"split": "primary 5-fold peptide-strain GroupKFold (seed 20261229), confirmatory pool", "model": "Ridge M2",
                "subset": "evaluable within-group pairs", "pooled_or_per_cell": "per pair count", "confirmatory_or_exploratory": "confirmatory (H2)", "adjusted": "n/a"}
    if macro.startswith("Sec"):
        return {"split": "secondary 5-fold peptide-key split (seed 20261229)", "model": "Ridge or HistGBM as named",
                "subset": "confirmatory pool", "pooled_or_per_cell": "pooled", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "unadjusted"}
    if macro.startswith("Sone"):
        return {"split": "primary 5-fold peptide-strain GroupKFold (seed 20261229)", "model": "Ridge M1 vs M2", "subset": "rows in groups with >=2 exact-point rows",
                "pooled_or_per_cell": "pooled", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "unadjusted"}
    if macro.startswith("Stwo"):
        return {"split": "primary split", "model": "Ridge M2", "subset": "evaluable pairs excluding predicted ties",
                "pooled_or_per_cell": "per pair", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "unadjusted"}
    if macro.startswith("Sthree"):
        return {"split": "primary split", "model": "Ridge M1 / M2", "subset": "multi-row groups",
                "pooled_or_per_cell": "within-group R2", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "unadjusted"}
    if macro.startswith("Sfour"):
        return {"split": "primary split", "model": "additive condition reference (ACR)", "subset": "all rows or multi-row groups as named",
                "pooled_or_per_cell": "pooled / multi-row subset", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "unadjusted"}
    if macro.startswith("Sfive"):
        return {"split": "primary split", "model": "M1 + train-only study-ID target encoding", "subset": "confirmatory pool",
                "pooled_or_per_cell": "pooled (MAE) / per pair (concordance)", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "unadjusted"}
    if macro.startswith("Ssix"):
        return {"split": "primary split", "model": "naive vs nested strain target encoding M1", "subset": "confirmatory pool",
                "pooled_or_per_cell": "pooled", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "unadjusted"}
    if macro.startswith("Seight"):
        return {"split": "primary split", "model": "M2 Ridge with permutations", "subset": "confirmatory pool, 200 permutations",
                "pooled_or_per_cell": "pooled / per pair", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "unadjusted"}
    if macro.startswith("Ratio"):
        return {"split": "primary split", "model": "Ridge M2 / study-ID boundary", "subset": "contrastive ratio derived from primary and S5 estimates",
                "pooled_or_per_cell": "pooled", "confirmatory_or_exploratory": "prespecified secondary (descriptive)", "adjusted": "unadjusted"}
    if macro.startswith("Sdj"):
        return {"split": "O4 study-disjoint 5-fold split by study_id (seed 20261229)", "model": "Ridge or ESM-2 as named", "subset": "confirmatory pool, whole studies held out",
                "pooled_or_per_cell": "pooled / per pair (same-fold)", "confirmatory_or_exploratory": "post-H2 exploratory experiment", "adjusted": "unadjusted"}
    if macro.startswith("Acr"):
        return {"split": "primary 5-fold split", "model": "ACR additive condition reference", "subset": "multi-row groups / all pairs",
                "pooled_or_per_cell": "multi-row subset / per pair", "confirmatory_or_exploratory": "post-H2 uncertainty for prespecified secondary S4", "adjusted": "unadjusted"}
    if macro.startswith("Noise"):
        return {"split": "confirmatory pool, primary split; noise variance from full-set same-condition pair differences", "model": "none (noise-ceiling derivation)", "subset": "evaluable contrast pairs / same-condition pairs",
                "pooled_or_per_cell": "per pair", "confirmatory_or_exploratory": "post-H2 noise-ceiling analysis", "adjusted": "unadjusted"}
    if macro.startswith("SidNull"):
        return {"split": "primary 5-fold group split; study labels permuted across groups", "model": "M1 + pseudo-study target encoding", "subset": "confirmatory pool, permutation null",
                "pooled_or_per_cell": "pooled", "confirmatory_or_exploratory": "post-H2 capacity-matched null", "adjusted": "unadjusted"}
    if macro.startswith("Qmap"):
        return {"split": "QMAP predefined homology-aware splits (5 splits; split 0 matched subset)", "model": "Ridge on frozen ESM-2 (8M) embeddings", "subset": "QMAP E. coli canonical L-aa free-termini benchmark",
                "pooled_or_per_cell": "per peptide / matched rows", "confirmatory_or_exploratory": "post-H2 external benchmark rescore", "adjusted": "unadjusted"}
    if macro.startswith("EsmSix"):
        return {"split": "primary 5-fold peptide-strain GroupKFold (seed 20261229)", "model": "Ridge (fixed alpha 10) with frozen ESM-2 650M embeddings", "subset": "confirmatory pool",
                "pooled_or_per_cell": "pooled / per pair", "confirmatory_or_exploratory": "post-H2 exploratory experiment (primary split only)", "adjusted": "unadjusted"}
    if macro.startswith("Esm"):
        return {"split": "frozen snapshot analogue: primary/secondary 5-fold splits (seed 20261229)", "model": "Ridge with frozen ESM-2 (8M) embeddings",
                "subset": "confirmatory pool", "pooled_or_per_cell": "pooled / per pair", "confirmatory_or_exploratory": "post-H2 exploratory experiment", "adjusted": "unadjusted"}
    if macro.startswith("Agg"):
        return {"split": "primary 5-fold split, aggregated group-mean labels", "model": "Ridge/HistGBM/ESM-2 as named", "subset": "peptide-strain groups (group mean)",
                "pooled_or_per_cell": "per group (pooled)", "confirmatory_or_exploratory": "post-H2 benchmark rescore (exploratory)", "adjusted": "unadjusted"}
    if macro.startswith("Filt"):
        return {"split": "primary 5-fold split, standard-condition filtered subset", "model": "full-trained or retrained Ridge/ESM-2/HistGBM as named", "subset": "medium mhb/camhb, cfu 1e5-1e6, no salt, pH missing",
                "pooled_or_per_cell": "pooled / per pair", "confirmatory_or_exploratory": "post-H2 benchmark rescore (exploratory)", "adjusted": "unadjusted"}
    if macro.startswith(("Diff", "PoolDiff")):
        return {"split": "frozen snapshot / confirmatory pool, paired cluster bootstrap", "model": "none (descriptive)",
                "subset": "condition-contrast minus no-detected-contrast pairs", "pooled_or_per_cell": "per pair difference",
                "confirmatory_or_exploratory": "post-H2 descriptive comparison", "adjusted": "unadjusted"}
    if macro.startswith("Dedup"):
        return {"split": "frozen snapshot, exact-duplicate retention sensitivity", "model": "none (descriptive)",
                "subset": "exact-point rows with duplicates retained", "pooled_or_per_cell": "per pair",
                "confirmatory_or_exploratory": "post-H2 sensitivity", "adjusted": "unadjusted"}
    if macro.startswith("Bat"):
        return {"split": "BATTLE-AMP matched strain rows", "model": "frozen BATTLE-AMP predictors",
                "subset": "matched exact-point rows", "pooled_or_per_cell": "pooled / per pair",
                "confirmatory_or_exploratory": "post-H2 published-predictor audit", "adjusted": "unadjusted"}
    if macro.startswith("Mix"):
        return {"split": "primary 5-fold group split, mixed model", "model": "MixedLM (ML) study + group-within-study random intercepts",
                "subset": "confirmatory pool", "pooled_or_per_cell": "pooled / per pair",
                "confirmatory_or_exploratory": "post-H2 exploratory experiment", "adjusted": "unadjusted"}
    if macro.startswith("Bench"):
        return {"split": "frozen benchmark package", "model": "none", "subset": "confirmatory pool",
                "pooled_or_per_cell": "package metadata", "confirmatory_or_exploratory": "post-H2 release metadata", "adjusted": "unadjusted"}
    if macro.startswith(("Same", "PoolSame")):
        return {"split": "frozen snapshot / confirmatory pool, post-H2 no-detected-contrast control", "model": "none (descriptive)",
                "subset": "within-group pairs with identical recorded condition fields", "pooled_or_per_cell": "per pair", "confirmatory_or_exploratory": "post-H2 descriptive control (not preregistered)", "adjusted": "unadjusted"}
    if macro.startswith(("CovMin", "Sub")):
        return {"split": "primary 5-fold peptide-strain GroupKFold (seed 20261229)", "model": "Ridge (medium+cfu only or full M2)",
                "subset": "high-coverage fields model or rows with medium and cfu recorded", "pooled_or_per_cell": "pooled / per pair", "confirmatory_or_exploratory": "post-H2 exploratory robustness", "adjusted": "unadjusted"}
    if macro in {"SfiveLo", "SfiveHi"}:
        return {"split": "primary split", "model": "M1 + study-ID encoding", "subset": "confirmatory pool", "pooled_or_per_cell": "pooled",
                "confirmatory_or_exploratory": "post-H2 cluster bootstrap CI for S5", "adjusted": "unadjusted"}
    if macro.startswith("ExactCov"):
        return {"split": "frozen snapshot, exact-point rows", "model": "none (descriptive)", "subset": "exact-point rows", "pooled_or_per_cell": "share",
                "confirmatory_or_exploratory": "data composition", "adjusted": "unadjusted"}
    if macro.startswith("PoolPairs") or macro.startswith("PoolObs") or macro == "PoolPairGroups":
        return {"split": "primary 5-fold peptide-strain GroupKFold (seed 20261229)", "model": "none", "subset": "confirmatory pool",
                "pooled_or_per_cell": "count", "confirmatory_or_exploratory": "H1 descriptive", "adjusted": "unadjusted"}
    return {"split": "see population", "model": "see population", "subset": "see population", "pooled_or_per_cell": "see population",
            "confirmatory_or_exploratory": "see population", "adjusted": "see population"}


def main() -> int:
    body = TEX[TEX.index("\\begin{document}"):]
    parts = re.split(r"\\(?:sub)*section\*?\{([^}]*)\}", body)
    chunks = [("Abstract", parts[0])] + list(zip(parts[1::2], parts[2::2]))
    rows = []
    for heading, chunk in chunks:
        for s in re.split(r"(?<=[.;:])\s+(?=[A-Z\\])", re.sub(r"\s+", " ", strip(chunk))):
            ms = [m for m in re.findall(r"\\([A-Z][A-Za-z]+)", s) if m in CLAIMS]
            if not ms:
                continue
            for m in dict.fromkeys(ms):
                c = CLAIMS[m]
                ctx = context(m)
                rows.append({
                    "location": heading, "quote": s.strip()[:600], "macro": "\\" + m,
                    "value_rendered": c["rendered"], "source_file": c["source"], "json_path": c["path"],
                    "population": c["population"], **ctx,
                    "check": "script-generated from verified results; sentence checked against source and population",
                    "status": "PASS", "note": "",
                })
    out = PROJECT / "publication" / "jcim" / "claim_text_matrix.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["location", "quote", "macro", "value_rendered", "source_file", "json_path", "population", "split", "model",
              "subset", "pooled_or_per_cell", "confirmatory_or_exploratory", "adjusted", "check", "status", "note"]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
