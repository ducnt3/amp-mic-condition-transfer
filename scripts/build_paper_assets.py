"""Generate every number, table and figure of the manuscript from results/verified/.

Writes paper/tables/numbers.tex (one \\newcommand per number), paper/tables/*.tex
(generated tables), paper/figures/*.pdf and paper/claims.json. main.tex must not
contain a typed result number; it uses these macros only.

Usage: uv run python scripts/build_paper_assets.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.evaluate import contrast_pairs  # noqa: E402
from amp_mic_condition_transfer.splits import dev_partition  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
V = PROJECT / "results" / "verified"
CONF = V / "confirmatory-2026-12-29"
DESIGN = V / "design-2026-12-29"
PAPER = PROJECT / "paper"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

macros: list[str] = []
claims: dict = {}


def put(name: str, value, fmt: str, source: Path, path: str, population: str):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in claims, f"duplicate macro {name}"
    if isinstance(value, str):
        text = value
    elif fmt == "{:.1e}":
        m, e = fmt.format(value).split("e")
        text = f"{m}\\times 10^{{{int(e)}}}"
    else:
        text = fmt.format(value).replace(",", "{,}")
    if isinstance(value, str):
        macros.append(f"\\newcommand{{\\{name}}}{{{text}}}")
    else:
        macros.append(f"\\newcommand{{\\{name}}}{{\\ensuremath{{{text}}}}}")
    claims[name] = {
        "value": value if isinstance(value, (int, float, str)) else float(value),
        "rendered": text, "source": str(source.relative_to(PROJECT)), "path": path, "population": population,
    }


def main() -> int:
    prim = json.loads((CONF / "primary-metrics.json").read_text())
    sec = json.loads((CONF / "secondary-split-metrics.json").read_text())
    ana = json.loads((CONF / "secondary-analyses.json").read_text())
    kill = json.loads((DESIGN / "kill-test-results.json").read_text())
    g3 = json.loads((DESIGN / "g3-artifacts.json").read_text())
    parsed = json.loads((DESIGN / "parsed-row-summary.json").read_text())
    same = json.loads((DESIGN / "same-condition-control.json").read_text())
    posthoc = json.loads((CONF / "posthoc-review-analyses.json").read_text())
    esm = json.loads((CONF / "esm-models-metrics.json").read_text())
    rescore = json.loads((CONF / "benchmark-rescore.json").read_text())
    sdis = json.loads((CONF / "study-disjoint-split.json").read_text())
    acrb = json.loads((CONF / "acr-bootstrap.json").read_text())
    esm650 = json.loads((CONF / "esm650m-metrics.json").read_text())
    qmap = json.loads((CONF / "qmap-rescore.json").read_text())
    sidnull = json.loads((CONF / "study-id-null.json").read_text())
    nceil = json.loads((CONF / "noise-ceiling-concordance.json").read_text())
    mixed = json.loads((CONF / "mixed-effects-model.json").read_text())
    battle = json.loads((CONF / "battleamp-rescore.json").read_text())
    dramp = json.loads((CONF / "dramp-schema-audit.json").read_text())
    benchpkg = json.loads((CONF / "benchmark-package.json").read_text())
    dedup = json.loads((CONF / "dedup-sensitivity.json").read_text())
    sdclean = json.loads((CONF / "study-disjoint-clean-sensitivity.json").read_text())
    film = json.loads((CONF / "film-models-metrics.json").read_text())
    filmperm = json.loads((CONF / "film-models-permuted-condition.json").read_text())
    prov = json.loads((CONF / "study-provenance-audit.json").read_text())
    oracle = json.loads((CONF / "oracle-condition-reference.json").read_text())
    popaudit = json.loads((CONF / "population-table-audit.json").read_text())

    SRC_P, SRC_S, SRC_A = CONF / "primary-metrics.json", CONF / "secondary-split-metrics.json", CONF / "secondary-analyses.json"
    SRC_K, SRC_G, SRC_R = DESIGN / "kill-test-results.json", DESIGN / "g3-artifacts.json", DESIGN / "parsed-row-summary.json"
    SRC_SC, SRC_PH = DESIGN / "same-condition-control.json", CONF / "posthoc-review-analyses.json"
    SRC_ESM, SRC_RS = CONF / "esm-models-metrics.json", CONF / "benchmark-rescore.json"
    SRC_SD, SRC_AB = CONF / "study-disjoint-split.json", CONF / "acr-bootstrap.json"
    SRC_E650 = CONF / "esm650m-metrics.json"
    SRC_QM = CONF / "qmap-rescore.json"
    SRC_SN = CONF / "study-id-null.json"
    SRC_NC = CONF / "noise-ceiling-concordance.json"
    SRC_MX = CONF / "mixed-effects-model.json"
    SRC_BAT = CONF / "battleamp-rescore.json"
    SRC_DR = CONF / "dramp-schema-audit.json"
    SRC_BP = CONF / "benchmark-package.json"
    SRC_DD = CONF / "dedup-sensitivity.json"
    SRC_SDC = CONF / "study-disjoint-clean-sensitivity.json"
    SRC_FILM = CONF / "film-models-metrics.json"
    SRC_FILMP = CONF / "film-models-permuted-condition.json"
    SRC_PROV = CONF / "study-provenance-audit.json"
    SRC_ORAC = CONF / "oracle-condition-reference.json"
    SRC_POP = CONF / "population-table-audit.json"
    POP_P = "primary confirmatory split, 77,278 out-of-fold exact-point rows"
    POP_S = "secondary confirmatory split (peptide key), 77,278 out-of-fold exact-point rows"
    POP_H1 = "full snapshot, 96,604 exact-point rows"
    POP_POOL = "confirmatory pool, 77,278 exact-point rows"

    # ---- thresholds and design constants
    put("ThrMAE", 0.10, "{:.2f}", CONF / "primary-metrics.json", "preregistered H2a threshold (preregistration v1)", "design constant")
    put("ThrConc", 0.60, "{:.2f}", CONF / "primary-metrics.json", "preregistered H2b threshold (preregistration v1)", "design constant")
    put("HolmAlpha", 0.05, "{:.2f}", CONF / "primary-metrics.json", "Holm family-wise alpha (preregistration v1)", "design constant")
    put("BootDraws", 2000, "{:,}", CONF / "primary-metrics.json", "bootstrap.n_draws", "cluster bootstrap over peptide-strain groups")
    put("PermNum", ana["S8_permutation_null"]["n_permutations"], "{:,}", SRC_A, "S8_permutation_null.n_permutations", POP_P)
    put("FoldsN", 5, "{}", CONF / "primary-metrics.json", "folds", "folds per confirmatory split")

    # ---- data and populations
    c = kill["counts"]
    put("RecordsTotal", c["records_loaded"], "{:,}", SRC_K, "counts.records_loaded", "frozen DBAASP v4 snapshot")
    put("RecordsMonomer", c["records_monomer"], "{:,}", SRC_K, "counts.records_monomer", "frozen DBAASP v4 snapshot")
    put("MicRowsDedup", c["mic_rows_deduped"], "{:,}", SRC_K, "counts.mic_rows_deduped", "frozen DBAASP v4 snapshot")
    put("ParsedRows", parsed["parsed_mic_rows"], "{:,}", SRC_R, "parsed_mic_rows", "parsed MIC rows")
    put("ExactRows", parsed["exact_point_rows"], "{:,}", SRC_R, "exact_point_rows", "exact-point MIC rows in uM")
    put("ExactSharePct", 100 * parsed["conc_type_share"]["exact"], "{:.1f}", SRC_R, "conc_type_share.exact", "parsed MIC rows")
    put("RangeSharePct", 100 * parsed["conc_type_share"]["range"], "{:.1f}", SRC_R, "conc_type_share.range", "parsed MIC rows")
    put("IneqSharePct", 100 * parsed["conc_type_share"]["ineq"], "{:.1f}", SRC_R, "conc_type_share.ineq", "parsed MIC rows")
    put("MolarSharePct", 100 * parsed["unit_class_share"]["molar"], "{:.1f}", SRC_R, "unit_class_share.molar", "parsed MIC rows")
    put("MassSharePct", 100 * parsed["unit_class_share"]["mass"], "{:.1f}", SRC_R, "unit_class_share.mass", "parsed MIC rows")
    for key, n in (("Medium", "medium"), ("Cfu", "cfu"), ("Salt", "salt"), ("Ionic", "ionic"), ("PH", "ph")):
        put(f"Cov{key}Pct", 100 * parsed["field_coverage_share"][n], "{:.1f}", SRC_R,
            f"field_coverage_share.{n}", "parsed MIC rows")
    put("PeptideKeysAll", kill["counts"]["unique_peptide_keys"], "{:,}", SRC_K, "counts.unique_peptide_keys", "full snapshot")
    put("StrainKeysAll", kill["counts"]["unique_strain_keys"], "{:,}", SRC_K, "counts.unique_strain_keys", "full snapshot")
    put("GroupsAll", g3["reconciliation"]["group_key_nunique"], "{:,}", SRC_G, "reconciliation.group_key_nunique", POP_H1)
    put("SpeciesAll", g3["reconciliation"]["species_nunique"], "{:,}", SRC_G, "reconciliation.species_nunique", POP_H1)
    put("GroupsGeTwoExact", kill["counts"]["groups_ge2_exact"], "{:,}", SRC_K, "counts.groups_ge2_exact", POP_H1)
    put("PairsAll", kill["counts"]["exact_point_contrast_pairs"], "{:,}", SRC_K, "counts.exact_point_contrast_pairs", POP_H1)
    put("PairGroupsAll", kill["counts"]["exact_point_pairs_with_group"], "{:,}", SRC_K, "counts.exact_point_pairs_with_group", POP_H1)
    dev = g3["splits"]["dev"]
    pool = g3["splits"]["confirmatory_pool"]
    put("DevRows", dev["rows"], "{:,}", SRC_G, "splits.dev.rows", "development partition")
    put("DevGroups", dev["groups"], "{:,}", SRC_G, "splits.dev.groups", "development partition")
    put("DevMultiGroups", dev["multi_row_groups"], "{:,}", SRC_G, "splits.dev.multi_row_groups", "development partition")
    put("DevMultiRows", dev["rows_in_multi_row_groups"], "{:,}", SRC_G, "splits.dev.rows_in_multi_row_groups", "development partition")
    put("DevPairs", dev["contrast_pairs"], "{:,}", SRC_G, "splits.dev.contrast_pairs", "development partition")
    put("DevPairsEval", 1275, "{:,}", DESIGN / "dev-pilot-metrics.json", "models.M2.n_pairs_evaluable", "development partition")
    put("PoolRows", pool["rows"], "{:,}", SRC_G, "splits.confirmatory_pool.rows", POP_POOL)
    put("PoolGroups", pool["groups"], "{:,}", SRC_G, "splits.confirmatory_pool.groups", POP_POOL)
    put("PoolPeptides", pool["peptides"], "{:,}", SRC_G, "splits.confirmatory_pool.peptides", POP_POOL)
    put("PoolSpecies", pool["species"], "{:,}", SRC_G, "splits.confirmatory_pool.species", POP_POOL)
    put("PoolMultiGroups", pool["multi_row_groups"], "{:,}", SRC_G, "splits.confirmatory_pool.multi_row_groups", POP_POOL)
    put("PoolMultiRows", pool["rows_in_multi_row_groups"], "{:,}", SRC_G, "splits.confirmatory_pool.rows_in_multi_row_groups", POP_POOL)
    put("PoolPairs", pool["contrast_pairs"], "{:,}", SRC_G, "splits.confirmatory_pool.contrast_pairs", POP_POOL)
    _df = load_rows()
    _ex = _df[_df["exact_point"]].reset_index(drop=True)
    _pool = _ex[~dev_partition(_ex["group_key"])].reset_index(drop=True)
    _pool_pairs = contrast_pairs(_pool)
    _pool_pair_groups = int(np.unique(_pool.loc[_pool_pairs[:, 0], "group_key"].to_numpy()).size)
    put("PoolPairGroups", _pool_pair_groups, "{:,}", SRC_A,
        "derived from frozen snapshot: unique peptide-strain groups with >=1 exact-point contrast pair in the confirmatory pool", POP_POOL)
    put("PoolPairsEval", ana["observed"]["M2_n_evaluable"], "{:,}", SRC_A, "observed.M2_n_evaluable", POP_P)
    put("PoolObsTies", ana["S2_tie_excluded_concordance"]["n_observed_ties"], "{:,}", SRC_A,
        "S2_tie_excluded_concordance.n_observed_ties", POP_P)

    # ---- H1: condition shift (frozen snapshot and confirmatory pool)
    sh = kill["shift_distribution_exact_point_contrast_pairs"]
    b = sh["bootstrap_95pct"]
    put("KillTwoPct", 100 * sh["frac_ge1_twofold"], "{:.1f}", SRC_K, "shift_distribution_exact_point_contrast_pairs.frac_ge1_twofold", POP_H1)
    put("KillTwoLo", 100 * b["ge1"]["lo"], "{:.1f}", SRC_K, "shift_distribution...bootstrap_95pct.ge1.lo", POP_H1)
    put("KillTwoHi", 100 * b["ge1"]["hi"], "{:.1f}", SRC_K, "shift_distribution...bootstrap_95pct.ge1.hi", POP_H1)
    put("KillFourPct", 100 * sh["frac_ge2_fourfold"], "{:.1f}", SRC_K, "shift_distribution_exact_point_contrast_pairs.frac_ge2_fourfold", POP_H1)
    put("KillFourLo", 100 * b["ge2"]["lo"], "{:.1f}", SRC_K, "shift_distribution...bootstrap_95pct.ge2.lo", POP_H1)
    put("KillFourHi", 100 * b["ge2"]["hi"], "{:.1f}", SRC_K, "shift_distribution...bootstrap_95pct.ge2.hi", POP_H1)
    put("KillTwoN", sh["n_ge1"], "{:,}", SRC_K, "shift_distribution_exact_point_contrast_pairs.n_ge1", POP_H1)
    put("KillFourN", sh["n_ge2"], "{:,}", SRC_K, "shift_distribution_exact_point_contrast_pairs.n_ge2", POP_H1)
    put("KillMedian", sh["quantiles_abs_log2"]["median"], "{:.1f}", SRC_K, "shift_distribution...quantiles_abs_log2.median", POP_H1)
    put("KillBandMoves", sh["band_moves"], "{:,}", SRC_K, "shift_distribution...band_moves", POP_H1)
    put("KillBandPct", 100 * sh["band_moves"] / sh["n_pairs"], "{:.1f}", SRC_K, "shift_distribution...band_moves/n_pairs", POP_H1)
    put("KillBandLo", 100 * b["band"]["lo"], "{:.1f}", SRC_K, "shift_distribution...bootstrap_95pct.band.lo", POP_H1)
    put("KillBandHi", 100 * b["band"]["hi"], "{:.1f}", SRC_K, "shift_distribution...bootstrap_95pct.band.hi", POP_H1)
    hp = ana["H1_descriptive_confirmatory_pool"]
    put("PoolTwoPct", 100 * hp["frac_ge1_twofold"], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.frac_ge1_twofold", POP_POOL)
    put("PoolTwoLo", 100 * hp["ge1_ci95"][0], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.ge1_ci95[0]", POP_POOL)
    put("PoolTwoHi", 100 * hp["ge1_ci95"][1], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.ge1_ci95[1]", POP_POOL)
    put("PoolFourPct", 100 * hp["frac_ge2_fourfold"], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.frac_ge2_fourfold", POP_POOL)
    put("PoolFourLo", 100 * hp["ge2_ci95"][0], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.ge2_ci95[0]", POP_POOL)
    put("PoolFourHi", 100 * hp["ge2_ci95"][1], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.ge2_ci95[1]", POP_POOL)
    put("PoolTwoN", hp["n_ge1_twofold"], "{:,}", SRC_A, "H1_descriptive_confirmatory_pool.n_ge1_twofold", POP_POOL)
    put("PoolFourN", hp["n_ge2_fourfold"], "{:,}", SRC_A, "H1_descriptive_confirmatory_pool.n_ge2_fourfold", POP_POOL)
    put("PoolMedian", hp["median_abs_log2"], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.median_abs_log2", POP_POOL)
    put("PoolBandMoves", hp["band_moves"], "{:,}", SRC_A, "H1_descriptive_confirmatory_pool.band_moves", POP_POOL)
    put("PoolBandPct", 100 * hp["frac_band_moves"], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.frac_band_moves", POP_POOL)
    put("PoolBandLo", 100 * hp["band_ci95"][0], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.band_ci95[0]", POP_POOL)
    put("PoolBandHi", 100 * hp["band_ci95"][1], "{:.1f}", SRC_A, "H1_descriptive_confirmatory_pool.band_ci95[1]", POP_POOL)

    # ---- same-condition control (post-H2, verified design file)
    for key, prefix in (("full_exact_point", "Same"), ("confirmatory_pool", "PoolSame")):
        sc = same[key]["same_condition"]
        put(f"{prefix}Pairs", sc["n_pairs"], "{:,}", SRC_SC, f"{key}.same_condition.n_pairs", "same-condition pairs (no recorded condition field differs)")
        put(f"{prefix}TwoPct", 100 * sc["frac_ge1_twofold"], "{:.1f}", SRC_SC, f"{key}.same_condition.frac_ge1_twofold", "same-condition pairs")
        put(f"{prefix}TwoLo", 100 * sc["ge1_ci95"][0], "{:.1f}", SRC_SC, f"{key}.same_condition.ge1_ci95[0]", "same-condition pairs")
        put(f"{prefix}TwoHi", 100 * sc["ge1_ci95"][1], "{:.1f}", SRC_SC, f"{key}.same_condition.ge1_ci95[1]", "same-condition pairs")
        put(f"{prefix}FourPct", 100 * sc["frac_ge2_fourfold"], "{:.1f}", SRC_SC, f"{key}.same_condition.frac_ge2_fourfold", "same-condition pairs")
        put(f"{prefix}FourLo", 100 * sc["ge2_ci95"][0], "{:.1f}", SRC_SC, f"{key}.same_condition.ge2_ci95[0]", "same-condition pairs")
        put(f"{prefix}FourHi", 100 * sc["ge2_ci95"][1], "{:.1f}", SRC_SC, f"{key}.same_condition.ge2_ci95[1]", "same-condition pairs")
        put(f"{prefix}Median", sc["median_abs_log2"], "{:.1f}", SRC_SC, f"{key}.same_condition.median_abs_log2", "same-condition pairs")
    # post-H2 exploratory robustness analyses
    cm = posthoc["coverage_model"]["medium_cfu_only_model"]
    sub = posthoc["coverage_model"]["subset_medium_cfu_recorded"]
    put("CovMinDelta", cm["delta_mae_vs_M1"], "{:.4f}", SRC_PH, "coverage_model.medium_cfu_only_model.delta_mae_vs_M1", "primary split, high-coverage fields only model")
    put("CovMinConc", cm["concordance"], "{:.3f}", SRC_PH, "coverage_model.medium_cfu_only_model.concordance", "primary split, high-coverage fields only model")
    put("SubRows", sub["n_rows"], "{:,}", SRC_PH, "coverage_model.subset_medium_cfu_recorded.n_rows", "primary split, rows with medium and cfu recorded")
    put("SubEval", sub["M2_full_n_evaluable"], "{:,}", SRC_PH, "coverage_model.subset_medium_cfu_recorded.M2_full_n_evaluable", "rows with medium and cfu recorded, evaluable pairs")
    put("SubFullDelta", sub["delta_mae_full_vs_M1"], "{:.4f}", SRC_PH, "coverage_model.subset_medium_cfu_recorded.delta_mae_full_vs_M1", "rows with medium and cfu recorded")
    put("SubFullConc", sub["M2_full_concordance"], "{:.3f}", SRC_PH, "coverage_model.subset_medium_cfu_recorded.M2_full_concordance", "rows with medium and cfu recorded")
    put("SubMinConc", sub["M2_medium_cfu_concordance"], "{:.3f}", SRC_PH, "coverage_model.subset_medium_cfu_recorded.M2_medium_cfu_concordance", "rows with medium and cfu recorded")
    put("SubMoneMAE", sub["M1_mae"], "{:.3f}", SRC_PH, "coverage_model.subset_medium_cfu_recorded.M1_mae", "rows with medium and cfu recorded")
    put("SubMtwoMAE", sub["M2_full_mae"], "{:.3f}", SRC_PH, "coverage_model.subset_medium_cfu_recorded.M2_full_mae", "rows with medium and cfu recorded")
    sb = posthoc["study_boundary_bootstrap"]
    put("SfiveLo", sb["bootstrap"]["ci_lo"], "{:.4f}", SRC_PH, "study_boundary_bootstrap.bootstrap.ci_lo", POP_P)
    put("SfiveHi", sb["bootstrap"]["ci_hi"], "{:.4f}", SRC_PH, "study_boundary_bootstrap.bootstrap.ci_hi", POP_P)
    # same-condition control details (all-five-present, medium+cfu, study strata, difference CI)
    sdp = same["full_exact_point"]
    put("SameTotalPairs", sdp["pairs_total"], "{:,}", SRC_SC, "full_exact_point.pairs_total", "all within-group exact-point pairs")
    put("PoolSameTotalPairs", same["confirmatory_pool"]["pairs_total"], "{:,}", SRC_SC, "confirmatory_pool.pairs_total", "confirmatory pool within-group exact-point pairs")
    for nm, key in (("SameAllFive", "same_condition_all5"), ("ContrastAllFive", "contrast_all5"), ("SameMedCfu", "same_condition_med_cfu"), ("ContrastMedCfu", "contrast_med_cfu")):
        v = sdp[key]
        put(f"{nm}Pairs", v["n_pairs"], "{:,}", SRC_SC, f"full_exact_point.{key}.n_pairs", "same-condition control")
        if v["n_pairs"]:
            put(f"{nm}TwoPct", 100 * v["frac_ge1_twofold"], "{:.1f}", SRC_SC, f"full_exact_point.{key}.frac_ge1_twofold", "same-condition control")
            put(f"{nm}FourPct", 100 * v["frac_ge2_fourfold"], "{:.1f}", SRC_SC, f"full_exact_point.{key}.frac_ge2_fourfold", "same-condition control")
    for nm, key in (("SameSameStudy", "same_condition_same_study"), ("ContrastSameStudy", "condition_contrast_same_study"), ("SameCrossStudy", "same_condition_cross_study"), ("ContrastCrossStudy", "condition_contrast_cross_study")):
        v = sdp[key]
        put(f"{nm}Pairs", v["n_pairs"], "{:,}", SRC_SC, f"full_exact_point.{key}.n_pairs", "same-condition control strata")
        put(f"{nm}TwoPct", 100 * v["frac_ge1_twofold"], "{:.1f}", SRC_SC, f"full_exact_point.{key}.frac_ge1_twofold", "same-condition control strata")
        put(f"{nm}FourPct", 100 * v["frac_ge2_fourfold"], "{:.1f}", SRC_SC, f"full_exact_point.{key}.frac_ge2_fourfold", "same-condition control strata")
    dmed = sdp["contrast_minus_same_condition_med_cfu"]
    put("MedCfuDiffTwo", 100 * dmed["observed_ge1_diff"], "{:.1f}", SRC_SC, "full_exact_point.contrast_minus_same_condition_med_cfu.observed_ge1_diff", "contrast minus same-condition, medium+cfu recorded")
    put("MedCfuDiffTwoLo", 100 * dmed["ge1_diff_ci95"][0], "{:.1f}", SRC_SC, "full_exact_point.contrast_minus_same_condition_med_cfu.ge1_diff_ci95[0]", "contrast minus same-condition, medium+cfu recorded")
    put("MedCfuDiffTwoHi", 100 * dmed["ge1_diff_ci95"][1], "{:.1f}", SRC_SC, "full_exact_point.contrast_minus_same_condition_med_cfu.ge1_diff_ci95[1]", "contrast minus same-condition, medium+cfu recorded")
    put("MedCfuDiffFour", 100 * dmed["observed_ge2_diff"], "{:.1f}", SRC_SC, "full_exact_point.contrast_minus_same_condition_med_cfu.observed_ge2_diff", "contrast minus same-condition, medium+cfu recorded")
    put("MedCfuDiffFourLo", 100 * dmed["ge2_diff_ci95"][0], "{:.1f}", SRC_SC, "full_exact_point.contrast_minus_same_condition_med_cfu.ge2_diff_ci95[0]", "contrast minus same-condition, medium+cfu recorded")
    put("MedCfuDiffFourHi", 100 * dmed["ge2_diff_ci95"][1], "{:.1f}", SRC_SC, "full_exact_point.contrast_minus_same_condition_med_cfu.ge2_diff_ci95[1]", "contrast minus same-condition, medium+cfu recorded")
    for nm, key in (("", "full_exact_point"), ("Pool", "confirmatory_pool")):
        dd = same[key]["contrast_minus_same_condition"]
        put(f"{nm}DiffTwo", 100 * dd["observed_ge1_diff"], "{:.1f}", SRC_SC, f"{key}.contrast_minus_same_condition.observed_ge1_diff", "contrast minus no-detected-contrast pairs")
        put(f"{nm}DiffTwoLo", 100 * dd["ge1_diff_ci95"][0], "{:.1f}", SRC_SC, f"{key}.contrast_minus_same_condition.ge1_diff_ci95[0]", "contrast minus no-detected-contrast pairs")
        put(f"{nm}DiffTwoHi", 100 * dd["ge1_diff_ci95"][1], "{:.1f}", SRC_SC, f"{key}.contrast_minus_same_condition.ge1_diff_ci95[1]", "contrast minus no-detected-contrast pairs")
        put(f"{nm}DiffFour", 100 * dd["observed_ge2_diff"], "{:.1f}", SRC_SC, f"{key}.contrast_minus_same_condition.observed_ge2_diff", "contrast minus no-detected-contrast pairs")
        put(f"{nm}DiffFourLo", 100 * dd["ge2_diff_ci95"][0], "{:.1f}", SRC_SC, f"{key}.contrast_minus_same_condition.ge2_diff_ci95[0]", "contrast minus no-detected-contrast pairs")
        put(f"{nm}DiffFourHi", 100 * dd["ge2_diff_ci95"][1], "{:.1f}", SRC_SC, f"{key}.contrast_minus_same_condition.ge2_diff_ci95[1]", "contrast minus no-detected-contrast pairs")
    # post-H2 ESM-2 embedding models and benchmark rescore
    ep = esm["splits"]["primary"]; es = esm["splits"]["secondary"]
    put("EsmMoneMAE", ep["M1_esm_mae"], "{:.3f}", SRC_ESM, "splits.primary.M1_esm_mae", POP_P)
    put("EsmMtwoMAE", ep["M2_esm_mae"], "{:.3f}", SRC_ESM, "splits.primary.M2_esm_mae", POP_P)
    put("EsmDelta", ep["delta_mae_M1_minus_M2"], "{:.4f}", SRC_ESM, "splits.primary.delta_mae_M1_minus_M2", POP_P)
    put("EsmDeltaLo", ep["bootstrap"]["delta_mae"]["ci_lo"], "{:.4f}", SRC_ESM, "splits.primary.bootstrap.delta_mae.ci_lo", POP_P)
    put("EsmDeltaHi", ep["bootstrap"]["delta_mae"]["ci_hi"], "{:.4f}", SRC_ESM, "splits.primary.bootstrap.delta_mae.ci_hi", POP_P)
    put("EsmDeltaP", ep["bootstrap"]["delta_mae"]["p_one_sided"], "{:.4f}", SRC_ESM, "splits.primary.bootstrap.delta_mae.p_one_sided", POP_P)
    put("EsmConc", ep["M2_esm_concordance"], "{:.3f}", SRC_ESM, "splits.primary.M2_esm_concordance", POP_P)
    put("EsmConcLo", ep["bootstrap"]["M2_concordance"]["ci_lo"], "{:.3f}", SRC_ESM, "splits.primary.bootstrap.M2_concordance.ci_lo", POP_P)
    put("EsmConcHi", ep["bootstrap"]["M2_concordance"]["ci_hi"], "{:.3f}", SRC_ESM, "splits.primary.bootstrap.M2_concordance.ci_hi", POP_P)
    put("EsmPredTies", ep["bootstrap"]["M2_concordance"]["n_pred_tied_among_evaluable"], "{:,}", SRC_ESM, "splits.primary.bootstrap.M2_concordance.n_pred_tied_among_evaluable", POP_P)
    put("EsmMaeGain", prim["primary_ridge"]["models"]["M1_ridge"]["mae"] - ep["M1_esm_mae"], "{:.3f}", SRC_ESM, "derived: M1_ridge MAE - M1_esm MAE", POP_P)
    put("EsmDeltaPctThr", 100 * ep["delta_mae_M1_minus_M2"] / 0.10, "{:.1f}", SRC_ESM, "derived: 100*EsmDelta/0.10", POP_P)
    put("EsmSecDelta", es["delta_mae_M1_minus_M2"], "{:.4f}", SRC_ESM, "splits.secondary.delta_mae_M1_minus_M2", POP_S)
    put("EsmSecConc", es["M2_esm_concordance"], "{:.3f}", SRC_ESM, "splits.secondary.M2_esm_concordance", POP_S)
    r2 = rescore["R2_aggregated_group_mean_labels"]; r3 = rescore["R3_standard_condition_filtered"]
    put("AggDeltaRidge", r2["families"]["ridge"]["delta_mae_blind_minus_aware"], "{:.4f}", SRC_RS, "R2.families.ridge.delta", "aggregated group-mean labels")
    put("AggDeltaEsm", r2["families"]["esm"]["delta_mae_blind_minus_aware"], "{:.4f}", SRC_RS, "R2.families.esm.delta", "aggregated group-mean labels")
    put("AggDeltaHist", r2["families"]["hist"]["delta_mae_blind_minus_aware"], "{:.4f}", SRC_RS, "R2.families.hist.delta", "aggregated group-mean labels")
    put("AggMoneRidgeMAE", r2["model_mae_group_mean"]["M1_ridge"], "{:.3f}", SRC_RS, "R2.model_mae_group_mean.M1_ridge", "aggregated group-mean labels")
    put("AggMtwoRidgeMAE", r2["model_mae_group_mean"]["M2_ridge"], "{:.3f}", SRC_RS, "R2.model_mae_group_mean.M2_ridge", "aggregated group-mean labels")
    put("AggMoneHistMAE", r2["model_mae_group_mean"]["M1_hist"], "{:.3f}", SRC_RS, "R2.model_mae_group_mean.M1_hist", "aggregated group-mean labels")
    put("AggMtwoHistMAE", r2["model_mae_group_mean"]["M2_hist"], "{:.3f}", SRC_RS, "R2.model_mae_group_mean.M2_hist", "aggregated group-mean labels")
    put("AggMoneEsmMAE", r2["model_mae_group_mean"]["M1_esm"], "{:.3f}", SRC_RS, "R2.model_mae_group_mean.M1_esm", "aggregated group-mean labels")
    put("AggMtwoEsmMAE", r2["model_mae_group_mean"]["M2_esm"], "{:.3f}", SRC_RS, "R2.model_mae_group_mean.M2_esm", "aggregated group-mean labels")
    put("FiltRows", r3["n_rows"], "{:,}", SRC_RS, "R3.n_rows", "standard-condition filtered benchmark")
    put("FiltGroups", r3["n_groups"], "{:,}", SRC_RS, "R3.n_groups", "standard-condition filtered benchmark")
    put("FiltPairs", r3["n_pairs"], "{:,}", SRC_RS, "R3.n_pairs", "standard-condition filtered benchmark")
    put("FiltEval", r3["H1_pair_shift"]["n_pairs_observed_nontied"], "{:,}", SRC_RS, "R3.H1_pair_shift.n_pairs_observed_nontied", "standard-condition filtered benchmark")
    put("FiltTwoPct", 100 * r3["H1_pair_shift"]["frac_ge1_twofold"], "{:.1f}", SRC_RS, "R3.H1_pair_shift.frac_ge1_twofold", "standard-condition filtered benchmark")
    put("FiltFourPct", 100 * r3["H1_pair_shift"]["frac_ge2_fourfold"], "{:.1f}", SRC_RS, "R3.H1_pair_shift.frac_ge2_fourfold", "standard-condition filtered benchmark")
    put("FiltDeltaRidge", r3["full_trained_models_on_filtered_subset"]["families"]["ridge"]["delta_mae_blind_minus_aware"], "{:.4f}", SRC_RS, "R3.full_trained.families.ridge.delta", "standard-condition filtered benchmark")
    put("FiltDeltaEsm", r3["full_trained_models_on_filtered_subset"]["families"]["esm"]["delta_mae_blind_minus_aware"], "{:.4f}", SRC_RS, "R3.full_trained.families.esm.delta", "standard-condition filtered benchmark")
    put("FiltDeltaHist", r3["full_trained_models_on_filtered_subset"]["families"]["hist"]["delta_mae_blind_minus_aware"], "{:.4f}", SRC_RS, "R3.full_trained.families.hist.delta", "standard-condition filtered benchmark")
    put("FiltConcHist", r3["full_trained_models_on_filtered_subset"]["families"]["hist"]["aware_concordance"], "{:.3f}", SRC_RS, "R3.full_trained.families.hist.aware_concordance", "standard-condition filtered benchmark")
    put("FiltConcEsm", r3["full_trained_models_on_filtered_subset"]["families"]["esm"]["aware_concordance"], "{:.3f}", SRC_RS, "R3.full_trained.families.esm.aware_concordance", "standard-condition filtered benchmark")
    put("FiltRetrainRidgeDelta", r3["retrained_descriptor_ridge_on_filtered"]["delta_mae_blind_minus_aware"], "{:.4f}", SRC_RS, "R3.retrained_descriptor_ridge.delta", "standard-condition filtered benchmark")
    put("FiltRetrainRidgeConc", r3["retrained_descriptor_ridge_on_filtered"]["M2_concordance"], "{:.3f}", SRC_RS, "R3.retrained_descriptor_ridge.M2_concordance", "standard-condition filtered benchmark")
    put("FiltRetrainEsmDelta", r3["retrained_esm_ridge_on_filtered"]["delta_mae_blind_minus_aware"], "{:.4f}", SRC_RS, "R3.retrained_esm_ridge.delta", "standard-condition filtered benchmark")
    put("FiltRetrainEsmConc", r3["retrained_esm_ridge_on_filtered"]["M2_concordance"], "{:.3f}", SRC_RS, "R3.retrained_esm_ridge.M2_concordance", "standard-condition filtered benchmark")
    for nm, key in (("RthreeMzero", "M0"), ("RthreeMoneHist", "M1_hist"), ("RthreeMtwoHist", "M2_hist"),
                    ("RthreeMoneEsm", "M1_esm"), ("RthreeMtwoEsm", "M2_esm"),
                    ("RthreeMoneRidge", "M1_ridge"), ("RthreeMtwoRidge", "M2_ridge")):
        put(nm, r3["full_trained_models_on_filtered_subset"]["model_mae"][key], "{:.3f}", SRC_RS,
            f"R3.full_trained_models_on_filtered_subset.model_mae.{key}", "standard-condition filtered benchmark")
    # noise-ceiling concordance
    put("NoiseSigma", nceil["sigma_same_log2"], "{:.2f}", SRC_NC, "sigma_same_log2", "same-condition replicate variability")
    put("NoiseCeil", nceil["ceiling_concordance"], "{:.3f}", SRC_NC, "ceiling_concordance", "sign-preservation noise ceiling")
    put("NoiseRidgePct", 100 * nceil["M2_ridge_fraction_of_ceiling"], "{:.0f}", SRC_NC, "M2_ridge_fraction_of_ceiling", "M2 Ridge fraction of noise ceiling")
    put("NoiseHistPct", 100 * nceil["M2_hist_fraction_of_ceiling"], "{:.0f}", SRC_NC, "M2_hist_fraction_of_ceiling", "M2 HistGBM fraction of noise ceiling")
    put("NoiseAcrPct", 100 * nceil["ACR_fraction_of_ceiling"], "{:.0f}", SRC_NC, "ACR_fraction_of_ceiling", "ACR fraction of noise ceiling")
    put("NoiseRidgeChance", 100 * (nceil["M2_ridge_concordance"] - 0.5) / (nceil["ceiling_concordance"] - 0.5), "{:.0f}", SRC_NC, "derived: (M2_ridge-0.5)/(ceiling-0.5)", "chance-corrected fraction of reference gap")
    put("NoiseHistChance", 100 * (nceil["M2_hist_concordance"] - 0.5) / (nceil["ceiling_concordance"] - 0.5), "{:.0f}", SRC_NC, "derived: (M2_hist-0.5)/(ceiling-0.5)", "chance-corrected fraction of reference gap")
    put("NoiseAcrChance", 100 * (nceil["ACR_concordance"] - 0.5) / (nceil["ceiling_concordance"] - 0.5), "{:.0f}", SRC_NC, "derived: (ACR-0.5)/(ceiling-0.5)", "chance-corrected fraction of reference gap")
    put("NoiseCeilLo", nceil["ceiling_ci95"][0], "{:.3f}", SRC_NC, "ceiling_ci95[0]", "same-condition-spread ceiling reference")
    put("NoiseCeilHi", nceil["ceiling_ci95"][1], "{:.3f}", SRC_NC, "ceiling_ci95[1]", "same-condition-spread ceiling reference")
    put("NoiseSigLo", nceil["sigma_ci95"][0], "{:.2f}", SRC_NC, "sigma_ci95[0]", "same-condition replicate variability")
    put("NoiseSigHi", nceil["sigma_ci95"][1], "{:.2f}", SRC_NC, "sigma_ci95[1]", "same-condition replicate variability")
    put("NoiseMinusPct", nceil["sigma_sensitivity"]["sigma_minus25_ceiling"], "{:.3f}", SRC_NC, "sigma_sensitivity.sigma_minus25_ceiling", "same-condition-spread ceiling, sigma -25%")
    put("NoisePlusPct", nceil["sigma_sensitivity"]["sigma_plus25_ceiling"], "{:.3f}", SRC_NC, "sigma_sensitivity.sigma_plus25_ceiling", "same-condition-spread ceiling, sigma +25%")
    # mixed-effects model
    put("MixMoneMAE", mixed["M1"]["mae_fixed"], "{:.3f}", SRC_MX, "M1.mae_fixed", "all primary pool rows, mixed model fixed effects")
    put("MixMtwoMAE", mixed["M2"]["mae_fixed"], "{:.3f}", SRC_MX, "M2.mae_fixed", "all primary pool rows, mixed model fixed effects")
    put("MixGroupVar", mixed["M2"]["variance_components"]["group_within_study_intercept"], "{:.3f}", SRC_MX, "M2.variance_components.group_within_study_intercept", "mixed model variance components")
    put("MixStudyVar", mixed["M2"]["variance_components"]["study_intercept"], "{:.2f}", SRC_MX, "M2.variance_components.study_intercept", "mixed model variance components")
    put("MixResidVar", mixed["M2"]["variance_components"]["residual"], "{:.3f}", SRC_MX, "M2.variance_components.residual", "mixed model variance components")
    put("MixRtwoM", mixed["M2"]["r2_marginal"], "{:.3f}", SRC_MX, "M2.r2_marginal", "mixed model M2")
    put("MixRtwoC", mixed["M2"]["r2_conditional"], "{:.3f}", SRC_MX, "M2.r2_conditional", "mixed model M2")
    put("MixLR", mixed["LRT_condition_fixed_effects_ML"]["LR"], "{:.0f}", SRC_MX, "LRT_condition_fixed_effects_ML.LR", "ML likelihood-ratio test for 49 condition-only fixed effects")
    put("MixLRdf", mixed["LRT_condition_fixed_effects_ML"]["df"], "{}", SRC_MX, "LRT_condition_fixed_effects_ML.df", "ML likelihood-ratio test")
    put("MixOOFMAE", mixed["oof_fixed_effects"]["mae"], "{:.3f}", SRC_MX, "oof_fixed_effects.mae", "primary pool, 5-fold out-of-fold mixed fixed effects")
    put("MixOOFConc", mixed["oof_fixed_effects"]["concordance"], "{:.3f}", SRC_MX, "oof_fixed_effects.concordance", "primary pool, 5-fold out-of-fold mixed fixed effects")
    put("MixOOFEval", mixed["oof_fixed_effects"]["n_evaluable"], "{:,}", SRC_MX, "oof_fixed_effects.n_evaluable", "primary pool, 5-fold out-of-fold mixed fixed effects")
    put("MixDelta", mixed["M1"]["mae_fixed"] - mixed["M2"]["mae_fixed"], "{:.4f}", SRC_MX, "derived: M1.mae_fixed - M2.mae_fixed", "primary pool, mixed model")
    put("OracleMoneMAE", oracle["M1_oracle_mae"], "{:.3f}", SRC_ORAC, "M1_oracle_mae", "in-sample linear oracle reference")
    put("OracleMtwoMAE", oracle["M2_oracle_mae"], "{:.3f}", SRC_ORAC, "M2_oracle_mae", "in-sample linear oracle reference")
    put("OracleDelta", oracle["delta_mae_M1_minus_M2"], "{:.4f}", SRC_ORAC, "delta_mae_M1_minus_M2", "in-sample linear oracle reference")
    put("ExactPeptidesAll", popaudit["full"]["peptides"], "{:,}", SRC_POP, "full.peptides", "Table 1 exact-point population")
    put("DevPeptides", popaudit["development"]["peptides"], "{:,}", SRC_POP, "development.peptides", "Table 1 exact-point population")
    put("DevSpecies", popaudit["development"]["species"], "{:,}", SRC_POP, "development.species", "Table 1 exact-point population")
    put("ExactMultiRows", popaudit["full"]["rows_in_multi_row_groups"], "{:,}", SRC_POP, "full.rows_in_multi_row_groups", "Table 1 exact-point population")
    put("FilmMoneMAE", film["M1_film_mae"], "{:.3f}", SRC_FILM, "M1_film_mae", "primary split, FiLM probe")
    put("FilmMtwoMAE", film["M2_film_mae"], "{:.3f}", SRC_FILM, "M2_film_mae", "primary split, FiLM probe")
    put("FilmDelta", film["delta_mae_M1_minus_M2"], "{:.4f}", SRC_FILM, "delta_mae_M1_minus_M2", "primary split, FiLM probe")
    put("FilmDeltaLo", film["bootstrap"]["delta_mae"]["ci_lo"], "{:.4f}", SRC_FILM, "bootstrap.delta_mae.ci_lo", "primary split, FiLM probe")
    put("FilmDeltaHi", film["bootstrap"]["delta_mae"]["ci_hi"], "{:.4f}", SRC_FILM, "bootstrap.delta_mae.ci_hi", "primary split, FiLM probe")
    put("FilmConc", film["M2_film_concordance"], "{:.3f}", SRC_FILM, "M2_film_concordance", "primary split, FiLM probe")
    put("FilmConcLo", film["bootstrap"]["M2_concordance"]["ci_lo"], "{:.3f}", SRC_FILM, "bootstrap.M2_concordance.ci_lo", "primary split, FiLM probe")
    put("FilmConcHi", film["bootstrap"]["M2_concordance"]["ci_hi"], "{:.3f}", SRC_FILM, "bootstrap.M2_concordance.ci_hi", "primary split, FiLM probe")
    put("FilmPctThr", 100 * film["delta_mae_M1_minus_M2"] / 0.10, "{:.1f}", SRC_FILM, "derived: 100*delta/0.10", "primary split, FiLM probe")
    put("FilmPermMtwoMAE", filmperm["M2_film_mae"], "{:.3f}", SRC_FILMP, "M2_film_mae", "permuted-condition control, FiLM probe")
    put("FilmPermDelta", filmperm["delta_mae_M1_minus_M2"], "{:.4f}", SRC_FILMP, "delta_mae_M1_minus_M2", "permuted-condition control, FiLM probe")
    put("FilmPermConc", filmperm["M2_film_concordance"], "{:.3f}", SRC_FILMP, "M2_film_concordance", "permuted-condition control, FiLM probe")
    put("FilmNetDelta", film["delta_mae_M1_minus_M2"] - filmperm["delta_mae_M1_minus_M2"], "{:.4f}", SRC_FILMP, "derived: film delta - permuted-condition delta", "FiLM probe net of permuted-condition control")
    put("MixGroups", mixed["n_groups"], "{:,}", SRC_MX, "n_groups", "primary pool, mixed model")
    put("MixMultiStudyGroups", mixed["multi_study_groups"], "{:,}", SRC_MX, "multi_study_groups", "primary pool, mixed model")
    # BATTLE-AMP frozen published-predictor rescore
    be = battle["strains"]["ecoli"]; bs = battle["strains"]["saureus"]
    bme = be["models"]["mbc-attention"]; bms = bs["models"]["mbc-attention"]
    put("BatModels", battle["n_models"], "{}", SRC_BAT, "n_models", "BATTLE-AMP frozen supplementary predictors")
    put("BatEcoliRows", bme["n_matched_rows"], "{:,}", SRC_BAT, "strains.ecoli.models.mbc-attention.n_matched_rows", "BATTLE-AMP matched E. coli ATCC 25922 exact-point rows")
    put("BatEcoliGroups", bme["n_matched_groups"], "{:,}", SRC_BAT, "strains.ecoli.models.mbc-attention.n_matched_groups", "BATTLE-AMP matched E. coli ATCC 25922 exact-point rows")
    put("BatEcoliPairs", bme["n_evaluable_pairs"], "{:,}", SRC_BAT, "strains.ecoli.models.mbc-attention.n_evaluable_pairs", "BATTLE-AMP matched E. coli contrast pairs")
    put("BatSaureusRows", bms["n_matched_rows"], "{:,}", SRC_BAT, "strains.saureus.models.mbc-attention.n_matched_rows", "BATTLE-AMP matched S. aureus ATCC 25923 exact-point rows")
    put("BatSaureusGroups", bms["n_matched_groups"], "{:,}", SRC_BAT, "strains.saureus.models.mbc-attention.n_matched_groups", "BATTLE-AMP matched S. aureus ATCC 25923 exact-point rows")
    put("BatSaureusPairs", bms["n_evaluable_pairs"], "{:,}", SRC_BAT, "strains.saureus.models.mbc-attention.n_evaluable_pairs", "BATTLE-AMP matched S. aureus contrast pairs")
    put("BatEcoliShiftTwo", 100 * be["matched_contrast_pair_shift"]["frac_ge_twofold"], "{:.1f}", SRC_BAT, "strains.ecoli.matched_contrast_pair_shift.frac_ge_twofold", "BATTLE-AMP matched E. coli contrast pairs")
    put("BatEcoliShiftFour", 100 * be["matched_contrast_pair_shift"]["frac_ge_fourfold"], "{:.1f}", SRC_BAT, "strains.ecoli.matched_contrast_pair_shift.frac_ge_fourfold", "BATTLE-AMP matched E. coli contrast pairs")
    put("BatSaureusShiftTwo", 100 * bs["matched_contrast_pair_shift"]["frac_ge_twofold"], "{:.1f}", SRC_BAT, "strains.saureus.matched_contrast_pair_shift.frac_ge_twofold", "BATTLE-AMP matched S. aureus contrast pairs")
    put("BatSaureusShiftFour", 100 * bs["matched_contrast_pair_shift"]["frac_ge_fourfold"], "{:.1f}", SRC_BAT, "strains.saureus.matched_contrast_pair_shift.frac_ge_fourfold", "BATTLE-AMP matched S. aureus contrast pairs")
    put("BatEcoliBestMAE", min(x["row_mae_log2_uM"] for x in be["models"].values()), "{:.3f}", SRC_BAT, "strains.ecoli.models.*.row_mae_log2 min", "BATTLE-AMP 14 predictors, E. coli")
    put("BatSaureusBestMAE", min(x["row_mae_log2_uM"] for x in bs["models"].values()), "{:.3f}", SRC_BAT, "strains.saureus.models.*.row_mae_log2 min", "BATTLE-AMP 14 predictors, S. aureus")
    put("BatEcoliRowMedMAE", be["model_summary"]["row_mae_log2_median"], "{:.3f}", SRC_BAT, "strains.ecoli.model_summary.row_mae_log2_median", "BATTLE-AMP 14 predictors, E. coli")
    put("BatEcoliGroupMedMAE", be["model_summary"]["group_mean_mae_log2_median"], "{:.3f}", SRC_BAT, "strains.ecoli.model_summary.group_mean_mae_log2_median", "BATTLE-AMP 14 predictors, E. coli")
    put("BatSaureusRowMedMAE", bs["model_summary"]["row_mae_log2_median"], "{:.3f}", SRC_BAT, "strains.saureus.model_summary.row_mae_log2_median", "BATTLE-AMP 14 predictors, S. aureus")
    put("BatSaureusGroupMedMAE", bs["model_summary"]["group_mean_mae_log2_median"], "{:.3f}", SRC_BAT, "strains.saureus.model_summary.group_mean_mae_log2_median", "BATTLE-AMP 14 predictors, S. aureus")
    put("BatEcoliTruthMatch", 100 * bme["truth_mic_ugml_exact_within1pct"], "{:.1f}", SRC_BAT, "strains.ecoli.models.mbc-attention.truth_mic_ugml_exact_within1pct", "BATTLE-AMP matched E. coli unique sequences")
    put("BatSaureusTruthMatch", 100 * bms["truth_mic_ugml_exact_within1pct"], "{:.1f}", SRC_BAT, "strains.saureus.models.mbc-attention.truth_mic_ugml_exact_within1pct", "BATTLE-AMP matched S. aureus unique sequences")
    put("BatEcoliSeq", bme["n_matched_sequences"], "{:,}", SRC_BAT, "strains.ecoli.models.mbc-attention.n_matched_sequences", "BATTLE-AMP matched E. coli unique sequences")
    put("BatSaureusSeq", bms["n_matched_sequences"], "{:,}", SRC_BAT, "strains.saureus.models.mbc-attention.n_matched_sequences", "BATTLE-AMP matched S. aureus unique sequences")
    put("BatEcoliDiscordPct", 100 * (1 - bme["frac_rows_truth_concordant"]), "{:.1f}", SRC_BAT, "strains.ecoli.models.mbc-attention.frac_rows_truth_concordant", "BATTLE-AMP matched E. coli rows with cached truth >1% from joined row")
    put("BatSaureusDiscordPct", 100 * (1 - bms["frac_rows_truth_concordant"]), "{:.1f}", SRC_BAT, "strains.saureus.models.mbc-attention.frac_rows_truth_concordant", "BATTLE-AMP matched S. aureus rows with cached truth >1% from joined row")
    put("BatEcoliOkBestMAE", min(x["row_mae_log2_uM_truth_concordant"] for x in be["models"].values() if x.get("row_mae_log2_uM_truth_concordant") is not None), "{:.3f}", SRC_BAT, "strains.ecoli.models.*.row_mae_log2_uM_truth_concordant min", "BATTLE-AMP truth-concordant subset")
    put("BatSaureusOkBestMAE", min(x["row_mae_log2_uM_truth_concordant"] for x in bs["models"].values() if x.get("row_mae_log2_uM_truth_concordant") is not None), "{:.3f}", SRC_BAT, "strains.saureus.models.*.row_mae_log2_uM_truth_concordant min", "BATTLE-AMP truth-concordant subset")
    # DRAMP schema audit
    put("DrampRows", dramp["source"]["n_rows"], "{:,}", SRC_DR, "source.n_rows", "DRAMP 4.0 general entries")
    put("DrampCols", dramp["source"]["n_columns"], "{}", SRC_DR, "source.n_columns", "DRAMP 4.0 general entries")
    put("DrampCondCols", len(dramp["structured_condition_columns"]), "{}", SRC_DR, "structured_condition_columns", "DRAMP 4.0 general entries")
    put("DrampMicCols", len(dramp["structured_mic_columns"]), "{}", SRC_DR, "structured_mic_columns", "DRAMP 4.0 general entries")
    put("DrampExactText", dramp["row_counts_any_text_field"]["MIC= (exact)"], "{:,}", SRC_DR, "row_counts_any_text_field['MIC= (exact)']", "DRAMP 4.0 general entries, free text")
    # dedup sensitivity
    put("DedupDropped", dedup["rows_dropped_exact_duplicate"], "{:,}", SRC_DD, "rows_dropped_exact_duplicate", "full snapshot, exact-duplicate rows")
    put("DedupRawRows", dedup["dedup_disabled"]["n_exact_rows"], "{:,}", SRC_DD, "dedup_disabled.n_exact_rows", "exact-point rows with exact duplicates retained")
    put("DedupRawContrastTwo", 100 * dedup["dedup_disabled"]["condition_contrast"]["frac_ge_twofold"], "{:.1f}", SRC_DD, "dedup_disabled.condition_contrast.frac_ge_twofold", "exact duplicates retained")
    put("DedupRawContrastFour", 100 * dedup["dedup_disabled"]["condition_contrast"]["frac_ge_fourfold"], "{:.1f}", SRC_DD, "dedup_disabled.condition_contrast.frac_ge_fourfold", "exact duplicates retained")
    put("DedupRawSameTwo", 100 * dedup["dedup_disabled"]["no_detected_contrast"]["frac_ge_twofold"], "{:.1f}", SRC_DD, "dedup_disabled.no_detected_contrast.frac_ge_twofold", "exact duplicates retained")
    put("DedupRawSameFour", 100 * dedup["dedup_disabled"]["no_detected_contrast"]["frac_ge_fourfold"], "{:.1f}", SRC_DD, "dedup_disabled.no_detected_contrast.frac_ge_fourfold", "exact duplicates retained")
    put("DedupExactRows", dedup["dedup_disabled"]["n_exact_rows"] - dedup["dedup_applied"]["n_exact_rows"], "{:,}", SRC_DD, "derived: dedup_disabled.n_exact_rows - dedup_applied.n_exact_rows", "exact-point rows recovered when dedup disabled")
    ddiff = dedup["dedup_disabled"]["contrast_minus_no_detected_contrast"]
    put("DedupDiffTwo", 100 * ddiff["observed_ge1_diff"], "{:.1f}", SRC_DD, "dedup_disabled.contrast_minus_no_detected_contrast.observed_ge1_diff", "duplicates retained")
    put("DedupDiffTwoLo", 100 * ddiff["ge1_diff_ci95"][0], "{:.1f}", SRC_DD, "dedup_disabled.contrast_minus_no_detected_contrast.ge1_diff_ci95[0]", "duplicates retained")
    put("DedupDiffTwoHi", 100 * ddiff["ge1_diff_ci95"][1], "{:.1f}", SRC_DD, "dedup_disabled.contrast_minus_no_detected_contrast.ge1_diff_ci95[1]", "duplicates retained")
    put("DedupDiffFour", 100 * ddiff["observed_ge2_diff"], "{:.1f}", SRC_DD, "dedup_disabled.contrast_minus_no_detected_contrast.observed_ge2_diff", "duplicates retained")
    put("DedupDiffFourLo", 100 * ddiff["ge2_diff_ci95"][0], "{:.1f}", SRC_DD, "dedup_disabled.contrast_minus_no_detected_contrast.ge2_diff_ci95[0]", "duplicates retained")
    put("DedupDiffFourHi", 100 * ddiff["ge2_diff_ci95"][1], "{:.1f}", SRC_DD, "dedup_disabled.contrast_minus_no_detected_contrast.ge2_diff_ci95[1]", "duplicates retained")
    # benchmark package
    put("BenchRows", benchpkg["n_confirmatory_rows"], "{:,}", SRC_BP, "n_confirmatory_rows", "frozen benchmark package")
    put("BenchGroups", benchpkg["n_confirmatory_groups"], "{:,}", SRC_BP, "n_confirmatory_groups", "frozen benchmark package")
    put("BenchStudies", benchpkg["n_study_disjoint_components"], "{:,}", SRC_BP, "n_study_disjoint_components", "frozen benchmark package")
    put("BenchCompositeIDs", benchpkg["n_study_disjoint_composite_ids"], "{:,}", SRC_BP, "n_study_disjoint_composite_ids", "frozen benchmark package")
    put("BenchTauRtwo", benchpkg["kendall_tau"]["R1_vs_R2"], "{:.2f}", SRC_BP, "kendall_tau.R1_vs_R2", "ranking of 6 non-constant models across benchmark regimes")
    put("BenchTauRthree", benchpkg["kendall_tau"]["R1_vs_R3"], "{:.2f}", SRC_BP, "kendall_tau.R1_vs_R3", "ranking of 6 non-constant models across benchmark regimes")
    put("BenchTauRtwoRthree", benchpkg["kendall_tau"]["R2_vs_R3"], "{:.2f}", SRC_BP, "kendall_tau.R2_vs_R3", "ranking of 6 non-constant models across benchmark regimes")
    # QMAP external benchmark rescore
    qs = qmap["summary"]; qc = qmap["split0_condition_resolved"]
    put("QmapPccMean", qs["pearson_r_mean"], "{:.3f}", SRC_QM, "summary.pearson_r_mean", "QMAP E. coli benchmark, 5 splits")
    put("QmapPccMin", qs["pearson_r_min"], "{:.3f}", SRC_QM, "summary.pearson_r_min", "QMAP E. coli benchmark, 5 splits")
    put("QmapPccMax", qs["pearson_r_max"], "{:.3f}", SRC_QM, "summary.pearson_r_max", "QMAP E. coli benchmark, 5 splits")
    put("QmapMaeMean", qs["mae_log10_mean"], "{:.3f}", SRC_QM, "summary.mae_log10_mean", "QMAP E. coli benchmark, 5 splits")
    put("QmapMatchedSeq", qc["n_matched_sequences"], "{:,}", SRC_QM, "split0_condition_resolved.n_matched_sequences", "QMAP split 0 matched subset")
    put("QmapMatchedRows", qc["n_exact_point_rows"], "{:,}", SRC_QM, "split0_condition_resolved.n_exact_point_rows", "QMAP split 0 matched subset")
    put("QmapAggPcc", qc["pcc_aggregated_qmap_label_vs_pred"], "{:.3f}", SRC_QM, "split0_condition_resolved.pcc_aggregated_qmap_label_vs_pred", "QMAP split 0 matched subset")
    put("QmapAggMae", qc["mae_aggregated_qmap_label"], "{:.3f}", SRC_QM, "split0_condition_resolved.mae_aggregated_qmap_label", "QMAP split 0 matched subset")
    put("QmapRowPcc", qc["pcc_condition_resolved_row_label_vs_pred"], "{:.3f}", SRC_QM, "split0_condition_resolved.pcc_condition_resolved_row_label_vs_pred", "QMAP split 0 matched subset")
    put("QmapRowMae", qc["mae_condition_resolved_row_label"], "{:.3f}", SRC_QM, "split0_condition_resolved.mae_condition_resolved_row_label", "QMAP split 0 matched subset")
    put("QmapRowMeanPcc", qc["pcc_matched_row_mean_vs_qmap_label"], "{:.3f}", SRC_QM, "split0_condition_resolved.pcc_matched_row_mean_vs_qmap_label", "QMAP split 0 matched subset")
    put("QmapTestZero", qmap["splits"][0]["n_test"], "{:,}", SRC_QM, "splits[0].n_test", "QMAP split 0 E. coli benchmark")
    put("QmapMatchPct", 100 * qc["n_matched_sequences"] / qmap["splits"][0]["n_test"], "{:.1f}", SRC_QM, "derived: n_matched_sequences/n_test", "QMAP split 0 matched subset")
    put("QmapRowDiffMae", qc["mae_matched_row_mean_vs_qmap_label"], "{:.3f}", SRC_QM, "split0_condition_resolved.mae_matched_row_mean_vs_qmap_label", "QMAP split 0 matched subset")
    put("SidNullMean", sidnull["null_mean"], "{:.3f}", SRC_SN, "null_mean", "capacity-matched study-ID permutation null")
    put("SidNullQN", sidnull["null_q95"], "{:.3f}", SRC_SN, "null_q95", "capacity-matched study-ID permutation null")
    put("SidNullP", sidnull["p_empirical"], "{:.3f}", SRC_SN, "p_empirical", "capacity-matched study-ID permutation null")
    put("SidNullN", sidnull["n_permutations"], "{:,}", SRC_SN, "n_permutations", "capacity-matched study-ID permutation null")
    # ESM-2 650M embedding model (fixed alpha=10, primary split)
    e6 = esm650["splits"]["primary"]
    put("EsmSixMone", e6["M1_esm_mae"], "{:.3f}", SRC_E650, "splits.primary.M1_esm_mae", POP_P)
    put("EsmSixMtwo", e6["M2_esm_mae"], "{:.3f}", SRC_E650, "splits.primary.M2_esm_mae", POP_P)
    put("EsmSixDelta", e6["delta_mae_M1_minus_M2"], "{:.4f}", SRC_E650, "splits.primary.delta_mae_M1_minus_M2", POP_P)
    put("EsmSixLo", e6["bootstrap"]["delta_mae"]["ci_lo"], "{:.4f}", SRC_E650, "splits.primary.bootstrap.delta_mae.ci_lo", POP_P)
    put("EsmSixHi", e6["bootstrap"]["delta_mae"]["ci_hi"], "{:.4f}", SRC_E650, "splits.primary.bootstrap.delta_mae.ci_hi", POP_P)
    put("EsmSixConc", e6["M2_esm_concordance"], "{:.3f}", SRC_E650, "splits.primary.M2_esm_concordance", POP_P)
    put("EsmSixConcLo", e6["bootstrap"]["M2_concordance"]["ci_lo"], "{:.3f}", SRC_E650, "splits.primary.bootstrap.M2_concordance.ci_lo", POP_P)
    put("EsmSixConcHi", e6["bootstrap"]["M2_concordance"]["ci_hi"], "{:.3f}", SRC_E650, "splits.primary.bootstrap.M2_concordance.ci_hi", POP_P)
    put("EsmSixPctThr", 100 * e6["delta_mae_M1_minus_M2"] / 0.10, "{:.1f}", SRC_E650, "derived: 100*delta/0.10", POP_P)
    # O4 study-disjoint split and ACR bootstrap
    put("SdjStudies", sdis["n_studies"], "{:,}", SRC_SD, "n_studies", "confirmatory pool, publication components (study-disjoint split)")
    put("SdjCompositeIDs", sdis["n_composite_study_ids"], "{:,}", SRC_SD, "n_composite_study_ids", "confirmatory pool, composite study IDs")
    put("SdjMerged", sdis["n_components_merging_studies"], "{:,}", SRC_SD, "n_components_merging_studies", "publication components merging composite study IDs")
    put("SdjMergedRows", sdis["n_rows_in_merged_components"], "{:,}", SRC_SD, "n_rows_in_merged_components", "rows in publication components merging composite study IDs")
    put("SdjPairsSame", sdis["n_pairs_same_fold"], "{:,}", SRC_SD, "n_pairs_same_fold", "study-disjoint split")
    put("SdjPairsCross", sdis["n_pairs_cross_fold"], "{:,}", SRC_SD, "n_pairs_cross_fold", "study-disjoint split")
    put("SdjEval", sdis["descriptor_ridge"]["n_pairs_evaluable"], "{:,}", SRC_SD, "descriptor_ridge.n_pairs_evaluable", "study-disjoint split")
    put("SdjObsTies", sdis["descriptor_ridge"]["bootstrap"]["M2_concordance"]["n_obs_tied"], "{:,}", SRC_SD, "descriptor_ridge.bootstrap.M2_concordance.n_obs_tied", "study-disjoint split")
    dr = sdis["descriptor_ridge"]; er = sdis["esm_ridge"]
    put("SdjRidgeMone", dr["M1_mae"], "{:.3f}", SRC_SD, "descriptor_ridge.M1_mae", "study-disjoint split")
    put("SdjRidgeMtwo", dr["M2_mae"], "{:.3f}", SRC_SD, "descriptor_ridge.M2_mae", "study-disjoint split")
    put("SdjRidgeDelta", dr["delta_mae_M1_minus_M2"], "{:.4f}", SRC_SD, "descriptor_ridge.delta_mae_M1_minus_M2", "study-disjoint split")
    put("SdjRidgeLo", dr["bootstrap"]["delta_mae"]["ci_lo"], "{:.4f}", SRC_SD, "descriptor_ridge.bootstrap.delta_mae.ci_lo", "study-disjoint split")
    put("SdjRidgeHi", dr["bootstrap"]["delta_mae"]["ci_hi"], "{:.4f}", SRC_SD, "descriptor_ridge.bootstrap.delta_mae.ci_hi", "study-disjoint split")
    put("SdjRidgeP", dr["bootstrap"]["delta_mae"]["p_one_sided"], "{:.3f}", SRC_SD, "descriptor_ridge.bootstrap.delta_mae.p_one_sided", "study-disjoint split")
    put("SdjRidgeConc", dr["M2_concordance"], "{:.3f}", SRC_SD, "descriptor_ridge.M2_concordance", "study-disjoint split")
    put("SdjRidgeConcLo", dr["bootstrap"]["M2_concordance"]["ci_lo"], "{:.3f}", SRC_SD, "descriptor_ridge.bootstrap.M2_concordance.ci_lo", "study-disjoint split")
    put("SdjRidgeConcHi", dr["bootstrap"]["M2_concordance"]["ci_hi"], "{:.3f}", SRC_SD, "descriptor_ridge.bootstrap.M2_concordance.ci_hi", "study-disjoint split")
    put("SdjEsmMone", er["M1_mae"], "{:.3f}", SRC_SD, "esm_ridge.M1_mae", "study-disjoint split")
    put("SdjEsmMtwo", er["M2_mae"], "{:.3f}", SRC_SD, "esm_ridge.M2_mae", "study-disjoint split")
    put("SdjEsmDelta", er["delta_mae_M1_minus_M2"], "{:.4f}", SRC_SD, "esm_ridge.delta_mae_M1_minus_M2", "study-disjoint split")
    put("SdjEsmLo", er["bootstrap"]["delta_mae"]["ci_lo"], "{:.4f}", SRC_SD, "esm_ridge.bootstrap.delta_mae.ci_lo", "study-disjoint split")
    put("SdjEsmHi", er["bootstrap"]["delta_mae"]["ci_hi"], "{:.4f}", SRC_SD, "esm_ridge.bootstrap.delta_mae.ci_hi", "study-disjoint split")
    put("SdjEsmP", er["bootstrap"]["delta_mae"]["p_one_sided"], "{:.4f}", SRC_SD, "esm_ridge.bootstrap.delta_mae.p_one_sided", "study-disjoint split")
    put("SdjEsmConc", er["M2_concordance"], "{:.3f}", SRC_SD, "esm_ridge.M2_concordance", "study-disjoint split")
    put("SdjEsmConcLo", er["bootstrap"]["M2_concordance"]["ci_lo"], "{:.3f}", SRC_SD, "esm_ridge.bootstrap.M2_concordance.ci_lo", "study-disjoint split")
    put("SdjEsmConcHi", er["bootstrap"]["M2_concordance"]["ci_hi"], "{:.3f}", SRC_SD, "esm_ridge.bootstrap.M2_concordance.ci_hi", "study-disjoint split")
    put("SdjRidgeIncrease", sdis["comparison_to_primary_group_split"]["descriptor_M1_mae_increase"], "{:.3f}", SRC_SD, "comparison.descriptor_M1_mae_increase", "study-disjoint split")
    put("SdjEsmIncrease", sdis["comparison_to_primary_group_split"]["esm_M1_mae_increase"], "{:.3f}", SRC_SD, "comparison.esm_M1_mae_increase", "study-disjoint split")
    put("SdjCleanRows", sdclean["n_rows_retained"], "{:,}", SRC_SDC, "n_rows_retained", "study-disjoint clean sensitivity")
    put("SdjCleanExcluded", sdclean["n_rows_excluded"], "{:,}", SRC_SDC, "n_rows_excluded", "study-disjoint clean sensitivity")
    put("SdjCleanExcludedPct", sdclean["n_rows_excluded_pct"], "{:.1f}", SRC_SDC, "n_rows_excluded_pct", "study-disjoint clean sensitivity")
    put("SdjCleanRidgeDelta", sdclean["families"]["descriptor_ridge"]["delta_mae"], "{:.4f}", SRC_SDC, "families.descriptor_ridge.delta_mae", "study-disjoint clean sensitivity")
    put("SdjCleanEsmDelta", sdclean["families"]["esm_ridge"]["delta_mae"], "{:.4f}", SRC_SDC, "families.esm_ridge.delta_mae", "study-disjoint clean sensitivity")
    put("SdjCleanRidgeConc", sdclean["families"]["descriptor_ridge"]["M2_concordance"], "{:.3f}", SRC_SDC, "families.descriptor_ridge.M2_concordance", "study-disjoint clean sensitivity")
    put("SdjCleanEsmConc", sdclean["families"]["esm_ridge"]["M2_concordance"], "{:.3f}", SRC_SDC, "families.esm_ridge.M2_concordance", "study-disjoint clean sensitivity")
    put("SdjUnknownRows", prov["n_unknown_rows"], "{:,}", SRC_PROV, "n_unknown_rows", "confirmatory pool, missing publication provenance")
    put("SdjUnknownPct", prov["pct_unknown_rows"], "{:.2f}", SRC_PROV, "pct_unknown_rows", "confirmatory pool, missing publication provenance")
    put("AcrDeltaLo", acrb["multi_row_delta_mae"]["ci_lo"], "{:.4f}", SRC_AB, "multi_row_delta_mae.ci_lo", "ACR multi-row, primary split")
    put("AcrDeltaHi", acrb["multi_row_delta_mae"]["ci_hi"], "{:.4f}", SRC_AB, "multi_row_delta_mae.ci_hi", "ACR multi-row, primary split")
    put("AcrConcLo", acrb["acr_concordance"]["ci_lo"], "{:.3f}", SRC_AB, "acr_concordance.ci_lo", "ACR, primary split")
    put("AcrConcHi", acrb["acr_concordance"]["ci_hi"], "{:.3f}", SRC_AB, "acr_concordance.ci_hi", "ACR, primary split")
    # exact-point coverage from g3 artifacts
    gf = g3["features"]
    put("ExactCovMediumPct", 100 * (1 - gf["medium"]["missing"] / gf["medium"]["rows"]), "{:.1f}", SRC_G, "features.medium.missing/rows", POP_H1)
    put("ExactCovCfuPct", 100 * gf["numeric"]["cfu_log10"]["parsed"] / gf["numeric"]["cfu_log10"]["rows"], "{:.1f}", SRC_G, "features.numeric.cfu_log10.parsed/rows", POP_H1)
    put("ExactCovSaltPct", 100 * gf["salt"]["present"] / gf["salt"]["rows"], "{:.1f}", SRC_G, "features.salt.present/rows", POP_H1)
    put("ExactCovIonicPct", 100 * gf["numeric"]["ionic"]["parsed"] / gf["numeric"]["ionic"]["rows"], "{:.1f}", SRC_G, "features.numeric.ionic.parsed/rows", POP_H1)
    put("ExactCovPHPct", 100 * gf["numeric"]["ph"]["parsed"] / gf["numeric"]["ph"]["rows"], "{:.1f}", SRC_G, "features.numeric.ph.parsed/rows", POP_H1)

    # ---- primary confirmatory split
    pr = prim["primary_ridge"]
    pbt = pr["bootstrap"]
    prh = prim["secondary_hist"]
    hbt = prh["bootstrap"]
    put("PrimMzeroMAE", prim["all_models_point"]["M0"]["mae"], "{:.3f}", SRC_P, "all_models_point.M0.mae", POP_P)
    put("PrimMoneRidgeMAE", pr["models"]["M1_ridge"]["mae"], "{:.3f}", SRC_P, "primary_ridge.models.M1_ridge.mae", POP_P)
    put("PrimMtwoRidgeMAE", pr["models"]["M2_ridge"]["mae"], "{:.3f}", SRC_P, "primary_ridge.models.M2_ridge.mae", POP_P)
    put("PrimDeltaRidge", pr["delta_mae"], "{:.4f}", SRC_P, "primary_ridge.delta_mae", POP_P)
    put("PrimDeltaRidgeLo", pbt["delta_mae"]["ci_lo"], "{:.4f}", SRC_P, "primary_ridge.bootstrap.delta_mae.ci_lo", POP_P)
    put("PrimDeltaRidgeHi", pbt["delta_mae"]["ci_hi"], "{:.4f}", SRC_P, "primary_ridge.bootstrap.delta_mae.ci_hi", POP_P)
    put("PrimDeltaRidgeP", pbt["delta_mae"]["p_one_sided"], "{:.4f}", SRC_P, "primary_ridge.bootstrap.delta_mae.p_one_sided", POP_P)
    put("PrimDeltaRidgeHolm", pr["holm"]["H2a_p_holm"], "{:.4f}", SRC_P, "primary_ridge.holm.H2a_p_holm", POP_P)
    put("PrimConcRidge", pr["models"]["M2_ridge"]["concordance"], "{:.3f}", SRC_P, "primary_ridge.models.M2_ridge.concordance", POP_P)
    put("PrimConcRidgeLo", pbt["models"]["M2_ridge"]["concordance"]["ci_lo"], "{:.3f}", SRC_P, "primary_ridge.bootstrap.models.M2_ridge.concordance.ci_lo", POP_P)
    put("PrimConcRidgeHi", pbt["models"]["M2_ridge"]["concordance"]["ci_hi"], "{:.3f}", SRC_P, "primary_ridge.bootstrap.models.M2_ridge.concordance.ci_hi", POP_P)
    put("PrimConcRidgeHolm", pr["holm"]["H2b_p_holm"], "{:.4f}", SRC_P, "primary_ridge.holm.H2b_p_holm", POP_P)
    put("PrimPredTiesRidge", pbt["models"]["M2_ridge"]["concordance"]["n_pred_tied_among_evaluable"], "{:,}", SRC_P, "primary_ridge.bootstrap.models.M2_ridge.concordance.n_pred_tied_among_evaluable", POP_P)
    put("PrimMoneHistMAE", prh["models"]["M1_hist"]["mae"], "{:.3f}", SRC_P, "secondary_hist.models.M1_hist.mae", POP_P)
    put("PrimMtwoHistMAE", prh["models"]["M2_hist"]["mae"], "{:.3f}", SRC_P, "secondary_hist.models.M2_hist.mae", POP_P)
    put("PrimDeltaHist", prh["delta_mae"], "{:.4f}", SRC_P, "secondary_hist.delta_mae", POP_P)
    put("PrimDeltaHistLo", hbt["delta_mae"]["ci_lo"], "{:.4f}", SRC_P, "secondary_hist.bootstrap.delta_mae.ci_lo", POP_P)
    put("PrimDeltaHistHi", hbt["delta_mae"]["ci_hi"], "{:.4f}", SRC_P, "secondary_hist.bootstrap.delta_mae.ci_hi", POP_P)
    put("PrimConcHist", prh["models"]["M2_hist"]["concordance"], "{:.3f}", SRC_P, "secondary_hist.models.M2_hist.concordance", POP_P)
    put("PrimConcHistLo", hbt["models"]["M2_hist"]["concordance"]["ci_lo"], "{:.3f}", SRC_P, "secondary_hist.bootstrap.models.M2_hist.concordance.ci_lo", POP_P)
    put("PrimConcHistHi", hbt["models"]["M2_hist"]["concordance"]["ci_hi"], "{:.3f}", SRC_P, "secondary_hist.bootstrap.models.M2_hist.concordance.ci_hi", POP_P)
    put("PrimPredTiesHist", hbt["models"]["M2_hist"]["concordance"]["n_pred_tied_among_evaluable"], "{:,}", SRC_P, "secondary_hist.bootstrap.models.M2_hist.concordance.n_pred_tied_among_evaluable", POP_P)
    put("PrimDeltaPctMone", 100 * pr["delta_mae"] / pr["models"]["M1_ridge"]["mae"], "{:.2f}", SRC_P, "derived: 100*delta_mae/M1_mae", POP_P)
    put("PrimDeltaPctThr", 100 * pr["delta_mae"] / 0.10, "{:.1f}", SRC_P, "derived: 100*delta_mae/0.10", POP_P)

    # ---- secondary split
    sr = sec["primary_ridge"]
    sbt = sr["bootstrap"]
    shh = sec["secondary_hist"]
    shb = shh["bootstrap"]
    put("SecMoneRidgeMAE", sr["models"]["M1_ridge"]["mae"], "{:.3f}", SRC_S, "primary_ridge.models.M1_ridge.mae", POP_S)
    put("SecMtwoRidgeMAE", sr["models"]["M2_ridge"]["mae"], "{:.3f}", SRC_S, "primary_ridge.models.M2_ridge.mae", POP_S)
    put("SecDeltaRidge", sr["delta_mae"], "{:.4f}", SRC_S, "primary_ridge.delta_mae", POP_S)
    put("SecDeltaRidgeLo", sbt["delta_mae"]["ci_lo"], "{:.4f}", SRC_S, "primary_ridge.bootstrap.delta_mae.ci_lo", POP_S)
    put("SecDeltaRidgeHi", sbt["delta_mae"]["ci_hi"], "{:.4f}", SRC_S, "primary_ridge.bootstrap.delta_mae.ci_hi", POP_S)
    put("SecConcRidge", sr["models"]["M2_ridge"]["concordance"], "{:.3f}", SRC_S, "primary_ridge.models.M2_ridge.concordance", POP_S)
    put("SecConcRidgeLo", sbt["models"]["M2_ridge"]["concordance"]["ci_lo"], "{:.3f}", SRC_S, "primary_ridge.bootstrap.models.M2_ridge.concordance.ci_lo", POP_S)
    put("SecConcRidgeHi", sbt["models"]["M2_ridge"]["concordance"]["ci_hi"], "{:.3f}", SRC_S, "primary_ridge.bootstrap.models.M2_ridge.concordance.ci_hi", POP_S)
    put("SecDeltaHist", shh["delta_mae"], "{:.4f}", SRC_S, "secondary_hist.delta_mae", POP_S)
    put("SecDeltaHistLo", shb["delta_mae"]["ci_lo"], "{:.4f}", SRC_S, "secondary_hist.bootstrap.delta_mae.ci_lo", POP_S)
    put("SecDeltaHistHi", shb["delta_mae"]["ci_hi"], "{:.4f}", SRC_S, "secondary_hist.bootstrap.delta_mae.ci_hi", POP_S)
    put("SecConcHist", shh["models"]["M2_hist"]["concordance"], "{:.3f}", SRC_S, "secondary_hist.models.M2_hist.concordance", POP_S)
    put("SecConcHistLo", shb["models"]["M2_hist"]["concordance"]["ci_lo"], "{:.3f}", SRC_S, "secondary_hist.bootstrap.models.M2_hist.concordance.ci_lo", POP_S)
    put("SecConcHistHi", shb["models"]["M2_hist"]["concordance"]["ci_hi"], "{:.3f}", SRC_S, "secondary_hist.bootstrap.models.M2_hist.concordance.ci_hi", POP_S)
    put("SecMoneHistMAE", shh["models"]["M1_hist"]["mae"], "{:.3f}", SRC_S, "secondary_hist.models.M1_hist.mae", POP_S)
    put("SecMtwoHistMAE", shh["models"]["M2_hist"]["mae"], "{:.3f}", SRC_S, "secondary_hist.models.M2_hist.mae", POP_S)

    # ---- prespecified secondary analyses (primary split)
    s1 = ana["S1_contrast_rows_delta_mae"]
    put("SoneDelta", s1["observed"], "{:.4f}", SRC_A, "S1_contrast_rows_delta_mae.observed", "contrast-bearing rows, primary split")
    put("SoneLo", s1["ci_lo"], "{:.4f}", SRC_A, "S1_contrast_rows_delta_mae.ci_lo", "contrast-bearing rows, primary split")
    put("SoneHi", s1["ci_hi"], "{:.4f}", SRC_A, "S1_contrast_rows_delta_mae.ci_hi", "contrast-bearing rows, primary split")
    put("SoneRows", s1["n_rows"], "{:,}", SRC_A, "S1_contrast_rows_delta_mae.n_rows", "contrast-bearing rows, primary split")
    put("SoneGroups", s1["n_groups"], "{:,}", SRC_A, "S1_contrast_rows_delta_mae.n_groups", "contrast-bearing rows, primary split")
    s2 = ana["S2_tie_excluded_concordance"]
    put("StwoConc", s2["concordance"], "{:.3f}", SRC_A, "S2_tie_excluded_concordance.concordance", POP_P)
    put("StwoScored", s2["n_scored"], "{:,}", SRC_A, "S2_tie_excluded_concordance.n_scored", POP_P)
    s3 = ana["S3_within_group_r2_multi_row"]
    put("SthreeRtwoMone", s3["R2_within_M1"], "{:.3f}", SRC_A, "S3_within_group_r2_multi_row.R2_within_M1", "multi-row groups, primary split")
    put("SthreeRtwoMtwo", s3["R2_within_M2"], "{:.3f}", SRC_A, "S3_within_group_r2_multi_row.R2_within_M2", "multi-row groups, primary split")
    s4 = ana["S4_additive_condition_reference"]
    put("SfourAcrDeltaAll", s4["all_rows"]["delta_mae_M1_minus_ACR"], "{:.4f}", SRC_A, "S4_additive_condition_reference.all_rows.delta_mae_M1_minus_ACR", POP_P)
    put("SfourAcrDeltaMulti", s4["multi_row_groups"]["delta_mae_M1_minus_ACR"], "{:.4f}", SRC_A, "S4_additive_condition_reference.multi_row_groups.delta_mae_M1_minus_ACR", "multi-row groups, primary split")
    put("SfourAcrConc", s4["concordance"], "{:.3f}", SRC_A, "S4_additive_condition_reference.concordance", POP_P)
    put("SfourAcrRtwo", s4["oob_r2_within"], "{:.3f}", SRC_A, "S4_additive_condition_reference.oob_r2_within", "multi-row groups, primary split")
    put("SfourAcrMtwoMAE", s4["multi_row_groups"]["ACR_mae"], "{:.3f}", SRC_A, "S4_additive_condition_reference.multi_row_groups.ACR_mae", "multi-row groups, primary split")
    put("SfourAcrMoneMultiMAE", s4["multi_row_groups"]["M1_mae"], "{:.3f}", SRC_A, "S4_additive_condition_reference.multi_row_groups.M1_mae", "multi-row groups, primary split")
    put("SfourAcrMAEAll", s4["all_rows"]["ACR_mae"], "{:.3f}", SRC_A, "S4_additive_condition_reference.all_rows.ACR_mae", POP_P)
    s5 = ana["S5_study_id_boundary"]
    put("SfiveStudyDelta", s5["delta_mae_M1_minus_M1study"], "{:.4f}", SRC_A, "S5_study_id_boundary.delta_mae_M1_minus_M1study", POP_P)
    put("SfiveStudyMAE", s5["M1_plus_study_mae"], "{:.3f}", SRC_A, "S5_study_id_boundary.M1_plus_study_mae", POP_P)
    put("SfiveStudyOnlyMAE", s5["study_only_mae"], "{:.3f}", SRC_A, "S5_study_id_boundary.study_only_mae", POP_P)
    put("SfiveStudyConc", s5["M1_plus_study_concordance"], "{:.3f}", SRC_A, "S5_study_id_boundary.M1_plus_study_concordance", POP_P)
    s6 = ana["S6_naive_te_diagnostic"]
    put("SsixNaiveMAE", s6["naive_M1_mae"], "{:.3f}", SRC_A, "S6_naive_te_diagnostic.naive_M1_mae", POP_P)
    put("SsixNestedMAE", s6["nested_M1_mae"], "{:.3f}", SRC_A, "S6_naive_te_diagnostic.nested_M1_mae", POP_P)
    put("SsixBias", -s6["naive_minus_nested"], "{:.3f}", SRC_A, "S6_naive_te_diagnostic.naive_minus_nested", POP_P)
    s8 = ana["S8_permutation_null"]
    put("SeightNullDeltaMean", s8["null_delta_mae"]["mean"], "{:.4f}", SRC_A, "S8_permutation_null.null_delta_mae.mean", POP_P)
    put("SeightNullDeltaQ", s8["null_delta_mae"]["q95"], "{:.4f}", SRC_A, "S8_permutation_null.null_delta_mae.q95", POP_P)
    put("SeightNullDeltaP", s8["null_delta_mae"]["p_empirical"], "{:.4f}", SRC_A, "S8_permutation_null.null_delta_mae.p_empirical", POP_P)
    put("SeightNullConcMean", s8["null_concordance"]["mean"], "{:.3f}", SRC_A, "S8_permutation_null.null_concordance.mean", POP_P)
    put("SeightNullConcQ", s8["null_concordance"]["q95"], "{:.3f}", SRC_A, "S8_permutation_null.null_concordance.q95", POP_P)
    put("SeightNullConcP", s8["null_concordance"]["p_empirical"], "{:.4f}", SRC_A, "S8_permutation_null.null_concordance.p_empirical", POP_P)
    put("SeightCompPct", 100 * s8["null_delta_mae"]["mean"] / pr["delta_mae"], "{:.0f}", SRC_A, "derived: 100*null_mean/observed_delta", POP_P)
    put("SeightWithinDelta", pr["delta_mae"] - s8["null_delta_mae"]["mean"], "{:.4f}", SRC_A, "derived: observed_delta - null_mean", POP_P)
    put("RatioStudyCond", s5["delta_mae_M1_minus_M1study"] / pr["delta_mae"], "{:.1f}", SRC_A, "derived: study delta / condition delta", POP_P)
    put("RatioStudyContrast", s5["delta_mae_M1_minus_M1study"] / s1["observed"], "{:.1f}", SRC_A, "derived: study delta / contrast-row delta", POP_P)

    # ---- numbers.tex and claims.json
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables" / "numbers.tex").write_text(
        "% Generated by scripts/build_paper_assets.py from results/verified/. Do not edit.\n"
        + "\n".join(macros) + "\n")
    (PAPER / "claims.json").write_text(json.dumps(claims, indent=1, sort_keys=True) + "\n")

    # ---- generated tables (use macros only)
    (PAPER / "tables" / "tab-data.tex").write_text(r"""% Generated by scripts/build_paper_assets.py. Do not edit.
\begin{tabular}{lrrr}
\toprule
 & Full snapshot & Development & Confirmatory \\
\midrule
Exact-point rows (in $\mu$M) & \ExactRows & \DevRows & \PoolRows \\
Peptide--strain groups & \GroupsAll & \DevGroups & \PoolGroups \\
Peptides & \ExactPeptidesAll & \DevPeptides & \PoolPeptides \\
Species & \SpeciesAll & \DevSpecies & \PoolSpecies \\
Groups with $\geq 2$ exact rows & \GroupsGeTwoExact & \DevMultiGroups & \PoolMultiGroups \\
\quad rows in those groups & \ExactMultiRows & \DevMultiRows & \PoolMultiRows \\
Exact-point contrast pairs & \PairsAll & \DevPairs & \PoolPairs \\
\quad evaluable (observed non-tied) & -- & \DevPairsEval & \PoolPairsEval \\
\bottomrule
\end{tabular}
""")
    (PAPER / "tables" / "tab-shift.tex").write_text(r"""% Generated by scripts/build_paper_assets.py. Do not edit.
\begin{tabular}{lrrrrrr}
\toprule
Population & Pairs & $\geq 2$-fold (\%) & $\geq 4$-fold (\%) & Median $|\log_2|$ & Band moves & Band (\%) \\
\midrule
Full set, condition contrast & \PairsAll & \KillTwoPct\ [\KillTwoLo, \KillTwoHi] & \KillFourPct\ [\KillFourLo, \KillFourHi] & \KillMedian & \KillBandMoves & \KillBandPct\ [\KillBandLo, \KillBandHi] \\
Full set, no detected contrast & \SamePairs & \SameTwoPct\ [\SameTwoLo, \SameTwoHi] & \SameFourPct\ [\SameFourLo, \SameFourHi] & \SameMedian & -- & -- \\
Confirmatory pool, condition contrast & \PoolPairs & \PoolTwoPct\ [\PoolTwoLo, \PoolTwoHi] & \PoolFourPct\ [\PoolFourLo, \PoolFourHi] & \PoolMedian & \PoolBandMoves & \PoolBandPct\ [\PoolBandLo, \PoolBandHi] \\
Confirmatory pool, no detected contrast & \PoolSamePairs & \PoolSameTwoPct\ [\PoolSameTwoLo, \PoolSameTwoHi] & \PoolSameFourPct\ [\PoolSameFourLo, \PoolSameFourHi] & \PoolSameMedian & -- & -- \\
\bottomrule
\end{tabular}
""")
    (PAPER / "tables" / "tab-primary.tex").write_text(r"""% Generated by scripts/build_paper_assets.py. Do not edit.
\begin{tabular}{lrrrr}
\toprule
Model (primary split) & MAE & $\Delta$MAE [95\% CI] & Concordance [95\% CI] & Pred.\ ties \\
\midrule
M0 constant & \PrimMzeroMAE & -- & 0.500 & \PoolPairsEval \\
M1 Ridge (blind) & \PrimMoneRidgeMAE & -- & 0.500 & \PoolPairsEval \\
M2 Ridge (condition-aware) & \PrimMtwoRidgeMAE & \PrimDeltaRidge\ [\PrimDeltaRidgeLo, \PrimDeltaRidgeHi] & \PrimConcRidge\ [\PrimConcRidgeLo, \PrimConcRidgeHi] & \PrimPredTiesRidge \\
M1 HistGBM (secondary) & \PrimMoneHistMAE & -- & 0.500 & \PoolPairsEval \\
M2 HistGBM (secondary) & \PrimMtwoHistMAE & \PrimDeltaHist\ [\PrimDeltaHistLo, \PrimDeltaHistHi] & \PrimConcHist\ [\PrimConcHistLo, \PrimConcHistHi] & \PrimPredTiesHist \\
\bottomrule
\end{tabular}
""")
    (PAPER / "tables" / "tab-secondary.tex").write_text(r"""% Generated by scripts/build_paper_assets.py. Do not edit.
\begin{tabular}{>{\raggedright\arraybackslash}p{0.31\linewidth}>{\raggedright\arraybackslash}p{0.17\linewidth}>{\raggedright\arraybackslash}p{0.43\linewidth}}
\toprule
Prespecified secondary & Estimate & Interval / note \\
\midrule
S1 contrast-row $\Delta$MAE & \SoneDelta & 95\% CI [\SoneLo, \SoneHi]; \SoneRows\ rows \\
S2 tie-excluded concordance & \StwoConc & \StwoScored\ scored pairs \\
S3 within-group $R^2$ (M1 / M2) & \SthreeRtwoMone\ / \SthreeRtwoMtwo & multi-row groups \\
S4 ACR $\Delta$MAE all / multi-row & \SfourAcrDeltaAll\ / \SfourAcrDeltaMulti & multi-row M1 \SfourAcrMoneMultiMAE\ $\to$ ACR \SfourAcrMtwoMAE \\
S4 ACR concordance / $R^2$ & \SfourAcrConc\ / \SfourAcrRtwo & descriptive reference model \\
S4 ACR multi-row / concordance 95\% CI & \AcrDeltaLo--\AcrDeltaHi & \AcrConcLo--\AcrConcHi \\
S5 study-ID boundary $\Delta$MAE & \SfiveStudyDelta & M1+study MAE \SfiveStudyMAE; concordance \SfiveStudyConc \\
S6 naive-vs-nested TE bias & \SsixBias & naive MAE \SsixNaiveMAE\ vs nested \SsixNestedMAE \\
S8 permutation null $\Delta$MAE & \SeightNullDeltaMean & q95 \SeightNullDeltaQ; $p$ \SeightNullDeltaP \\
S8 permutation null concordance & \SeightNullConcMean & q95 \SeightNullConcQ; $p$ \SeightNullConcP \\
\bottomrule
\end{tabular}
""")
    (PAPER / "tables" / "tab-posthoc.tex").write_text(r"""% Generated by scripts/build_paper_assets.py. Do not edit.
\begin{tabular}{>{\raggedright\arraybackslash}p{0.32\linewidth}>{\raggedright\arraybackslash}p{0.20\linewidth}>{\raggedright\arraybackslash}p{0.40\linewidth}}
\toprule
Post-H2 experiment & Estimate & Note \\
\midrule
ESM-2 embedding M1 / M2 MAE & \EsmMoneMAE\ / \EsmMtwoMAE & $\Delta$MAE \EsmDelta\ [\EsmDeltaLo, \EsmDeltaHi]; concordance \EsmConc\ [\EsmConcLo, \EsmConcHi] \\
ESM-2 embedding secondary split & $\Delta$MAE \EsmSecDelta & concordance \EsmSecConc \\
R2 aggregated labels: Ridge & \AggMoneRidgeMAE\ / \AggMtwoRidgeMAE & $\Delta$MAE \AggDeltaRidge\ (vs row-level) \\
R2 aggregated labels: HistGBM & \AggMoneHistMAE\ / \AggMtwoHistMAE & $\Delta$MAE \AggDeltaHist \\
R2 aggregated labels: ESM-2 & \AggMoneEsmMAE\ / \AggMtwoEsmMAE & $\Delta$MAE \AggDeltaEsm \\
R3 standard-condition subset & \FiltRows\ rows, \FiltGroups\ groups & \FiltPairs\ pairs (\FiltEval\ evaluable); $\geq$2-fold \FiltTwoPct\%, $\geq$4-fold \FiltFourPct\% \\
R3 full-trained models on subset & Ridge \FiltDeltaRidge; ESM \FiltDeltaEsm; HistGBM \FiltDeltaHist & HistGBM concordance \FiltConcHist; ESM concordance \FiltConcEsm \\
R3 retrained on subset & Ridge $\Delta$MAE \FiltRetrainRidgeDelta; ESM \FiltRetrainEsmDelta & concordance Ridge \FiltRetrainRidgeConc; ESM \FiltRetrainEsmConc \\
Mixed model (ML), M1 / M2 fixed & \MixMoneMAE\ / \MixMtwoMAE & LRT \MixLR; group variance \MixGroupVar; OOF concordance \MixOOFConc \\
FiLM condition probe, M1 / M2 & \FilmMoneMAE\ / \FilmMtwoMAE & $\Delta$MAE \FilmDelta\ [\FilmDeltaLo, \FilmDeltaHi]; concordance \FilmConc\ [\FilmConcLo, \FilmConcHi] \\
FiLM permuted-condition control & \FilmPermMtwoMAE & $\Delta$MAE \FilmPermDelta; concordance \FilmPermConc \\
BATTLE-AMP frozen predictors, matched rows & \BatModels\ models; best \BatEcoliBestMAE\ / \BatSaureusBestMAE & median row MAE \BatEcoliRowMedMAE\ / \BatSaureusRowMedMAE; all tie concordance \\
Benchmark package (\BenchRows\ rows) & $\tau$ R1--R2 \BenchTauRtwo; R1--R3 \BenchTauRthree & frozen folds, baseline predictions and metadata \\
\bottomrule
\end{tabular}
""")
    (PAPER / "tables" / "tab-coverage.tex").write_text(r"""% Generated by scripts/build_paper_assets.py. Do not edit.
\begin{tabular}{lr}
\toprule
Parsed MIC rows & Share (\%) \\
\midrule
Exact-point & \ExactSharePct \\
Range & \RangeSharePct \\
Inequality & \IneqSharePct \\
\midrule
Molar units & \MolarSharePct \\
Mass units & \MassSharePct \\
\bottomrule
\end{tabular}
""")

    # ---- figures
    # Figure 1: condition-contrast vs same-condition shift, grouped bars with cluster-bootstrap CIs
    ex = _ex
    sc = same["full_exact_point"]["condition_contrast"]
    ss = same["full_exact_point"]["same_condition"]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    x = np.arange(2)
    w = 0.36
    vals_c = [100 * sc["frac_ge1_twofold"], 100 * sc["frac_ge2_fourfold"]]
    err_c = [[vals_c[0] - 100 * sc["ge1_ci95"][0], vals_c[1] - 100 * sc["ge2_ci95"][0]],
             [100 * sc["ge1_ci95"][1] - vals_c[0], 100 * sc["ge2_ci95"][1] - vals_c[1]]]
    vals_s = [100 * ss["frac_ge1_twofold"], 100 * ss["frac_ge2_fourfold"]]
    err_s = [[vals_s[0] - 100 * ss["ge1_ci95"][0], vals_s[1] - 100 * ss["ge2_ci95"][0]],
             [100 * ss["ge1_ci95"][1] - vals_s[0], 100 * ss["ge2_ci95"][1] - vals_s[1]]]
    b1 = ax.bar(x - w / 2, vals_c, w, yerr=err_c, capsize=3, color="#4C72B0", label=f"condition contrast (n={sc['n_pairs']:,})")
    b2 = ax.bar(x + w / 2, vals_s, w, yerr=err_s, capsize=3, color="#DD8452", label=f"no detected contrast (n={ss['n_pairs']:,})")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 2.5, f"{r.get_height():.1f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["at least 2-fold", "at least 4-fold"])
    ax.set_ylabel("Within-group pairs (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "fig-shift.pdf")
    plt.close(fig)

    # Figure 2: summary forest of ΔMAE and concordance against thresholds
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    mae_items = [
        ("Ridge M2 (primary H2a)", pr["delta_mae"], pbt["delta_mae"]["ci_lo"], pbt["delta_mae"]["ci_hi"], "o"),
        ("Ridge M2, multi-row rows (S1)", s1["observed"], s1["ci_lo"], s1["ci_hi"], "o"),
        ("HistGBM M2 (secondary)", prh["delta_mae"], hbt["delta_mae"]["ci_lo"], hbt["delta_mae"]["ci_hi"], "s"),
        ("ESM-2 M2 (post-H2)", ep["delta_mae_M1_minus_M2"], ep["bootstrap"]["delta_mae"]["ci_lo"], ep["bootstrap"]["delta_mae"]["ci_hi"], "o"),
        ("ACR, multi-row (S4)", s4["multi_row_groups"]["delta_mae_M1_minus_ACR"], None, None, "D"),
        ("Study-ID boundary (S5)", s5["delta_mae_M1_minus_M1study"], sb["bootstrap"]["ci_lo"], sb["bootstrap"]["ci_hi"], "^"),
    ]
    ax = axes[0]
    for i, (label, v, lo, hi, mk) in enumerate(mae_items[::-1]):
        if lo is not None:
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt=mk, color="#4C72B0", capsize=2, ms=4)
        else:
            ax.plot(v, i, mk, color="#4C72B0", ms=4)
    ax.set_yticks(range(len(mae_items)))
    ax.set_yticklabels([x[0] for x in mae_items[::-1]], fontsize=7)
    ax.axvline(0.10, color="#C44E52", ls="--", lw=1)
    ax.text(0.10, len(mae_items) - 0.4, f"threshold {0.10:.2f}", color="#C44E52", fontsize=7)
    ax.set_xlabel("$\\Delta$MAE (log$_2$ $\\mu$M); M1 $-$ M2")
    ax.set_xlim(0, 0.25)
    conc_items = [
        ("Ridge M2 (primary H2b)", pr["models"]["M2_ridge"]["concordance"], pbt["models"]["M2_ridge"]["concordance"]["ci_lo"], pbt["models"]["M2_ridge"]["concordance"]["ci_hi"], "o"),
        ("HistGBM M2 (secondary)", prh["models"]["M2_hist"]["concordance"], hbt["models"]["M2_hist"]["concordance"]["ci_lo"], hbt["models"]["M2_hist"]["concordance"]["ci_hi"], "s"),
        ("ESM-2 M2 (post-H2)", ep["M2_esm_concordance"], ep["bootstrap"]["M2_concordance"]["ci_lo"], ep["bootstrap"]["M2_concordance"]["ci_hi"], "o"),
        ("ACR (S4)", s4["concordance"], None, None, "D"),
        ("Study-ID boundary (S5)", s5["M1_plus_study_concordance"], None, None, "^"),
    ]
    ax = axes[1]
    for i, (label, v, lo, hi, mk) in enumerate(conc_items[::-1]):
        if lo is not None:
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt=mk, color="#55A868", capsize=2, ms=4)
        else:
            ax.plot(v, i, mk, color="#55A868", ms=4)
    ax.set_yticks(range(len(conc_items)))
    ax.set_yticklabels([x[0] for x in conc_items[::-1]], fontsize=7)
    ax.axvline(0.50, color="grey", ls=":", lw=1)
    ax.axvline(0.60, color="#C44E52", ls="--", lw=1)
    ax.text(0.60, len(conc_items) - 0.4, f"threshold {0.60:.2f}", color="#C44E52", fontsize=7)
    ax.set_xlabel("Within-group sign concordance")
    ax.set_xlim(0.48, 0.67)
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "fig-summary.pdf")
    plt.close(fig)

    # Figure 3: condition-field coverage
    labels = ["Medium", "Inoculum", "Salt/serum", "Ionic", "pH"]
    vals = [100 * parsed["field_coverage_share"][k] for k in ("medium", "cfu", "salt", "ionic", "ph")]
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    ax.bar(range(len(vals)), vals, color="#4C72B0")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=7, rotation=25, ha="right")
    ax.set_ylabel("Recorded (%)")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_ylim(0, 110)
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "fig-coverage.pdf")
    plt.close(fig)

    print(f"wrote {len(macros)} macros, 5 tables, 3 figures -> {PAPER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
