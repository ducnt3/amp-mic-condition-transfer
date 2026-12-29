"""Harness checks for the frozen parse, features, splits, metrics and dev pipeline."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amp_mic_condition_transfer.data import DEFAULT_CACHE, load_rows
from amp_mic_condition_transfer.evaluate import cluster_bootstrap, concordance, contrast_pairs, h2_decision, holm
from amp_mic_condition_transfer.features import (
    build_vocab,
    load_vocab,
    parse_cfu_log10,
    parse_ionic,
    parse_ph,
    peptide_descriptors,
)
from amp_mic_condition_transfer.models import strain_target_encoding
from amp_mic_condition_transfer.pipeline import run_dev_pilot
from amp_mic_condition_transfer.splits import assign_group_folds, dev_partition


def test_snapshot_counts_match_frozen_kill_test():
    if not DEFAULT_CACHE.exists():
        pytest.skip("parsed snapshot cache not built")
    df = load_rows()
    assert len(df) == 133456
    assert int(df["exact_point"].sum()) == 96604
    ex = df[df["exact_point"]].reset_index(drop=True)
    assert ex["group_key"].nunique() == 86105
    vc = ex["group_key"].value_counts()
    assert int((vc >= 2).sum()) == 6486
    pairs = contrast_pairs(ex)
    assert len(pairs) == 6831
    gk = ex.loc[np.unique(pairs), "group_key"].nunique()
    assert gk == 2411
    assert (ex["study_id"] == "unknown").mean() < 0.001


def test_vocab_file_matches_build():
    df = load_rows() if DEFAULT_CACHE.exists() else None
    if df is None:
        pytest.skip("no snapshot cache")
    assert build_vocab(df) == load_vocab()


def test_condition_parsers():
    assert parse_cfu_log10("5E5") == pytest.approx(5.0 + math.log10(5.0))
    assert parse_cfu_log10("5E5-1E6") == pytest.approx(
        (5.0 + math.log10(5.0) + 6.0 + math.log10(1.0)) / 2.0
    )
    for bad in ("", "5±3E5", "1E5/2", "approx"):
        assert math.isnan(parse_cfu_log10(bad))
    assert parse_ionic("150") == 150.0
    assert parse_ionic("140 + 0.0025") == pytest.approx(140.0025)
    for bad in ("", ".", "150/2", "200-300"):
        assert math.isnan(parse_ionic(bad))
    assert parse_ph("7.2") == 7.2
    assert parse_ph("8-9") == 8.5
    for bad in ("", "6/8", "neutral"):
        assert math.isnan(parse_ph(bad))


def test_peptide_descriptors_terminals_and_nonstandard():
    free = peptide_descriptors("KR", "FREE", "FREE", 300.0)
    ace = peptide_descriptors("KR", "ACE", "FREE", 342.0)
    amd = peptide_descriptors("KR", "FREE", "AMD", 299.0)
    assert ace["pep_net_charge_ph7"] < free["pep_net_charge_ph7"] < amd["pep_net_charge_ph7"]
    assert free["pep_length"] == 2.0
    assert free["pep_gravy"] == pytest.approx((-3.9 - 4.5) / 2)
    assert free["pep_aromatic_fraction"] == 0.0
    # X is a nonstandard letter: length counts raw sequence symbols, composition skips it
    x = peptide_descriptors("KXR", "FREE", "FREE", 400.0)
    assert x["pep_length"] == 3.0
    assert x["pep_gravy"] == pytest.approx((-3.9 - 4.5) / 2)
    only_x = peptide_descriptors("XXX", "FREE", "FREE", None)
    assert math.isnan(only_x["pep_gravy"])


def test_fold_and_dev_partition_determinism_and_group_purity():
    groups = np.array([f"g{i % 500}" for i in range(6000)])
    a = assign_group_folds(groups, seed=20261229, n_folds=5)
    b = assign_group_folds(groups, seed=20261229, n_folds=5)
    assert np.array_equal(a, b)
    for g in np.unique(groups):
        assert len(set(a[groups == g])) == 1
    sizes = np.bincount(a, minlength=5)
    assert sizes.min() >= sizes.max() - 1
    dev1 = dev_partition(groups, seed=20261230)
    dev2 = dev_partition(groups, seed=20261230)
    assert np.array_equal(dev1, dev2)
    # whole groups only, roughly 20%
    for g in np.unique(groups):
        assert len(set(dev1[groups == g])) == 1
    frac = sum(1 for g in np.unique(groups) if dev1[groups == g][0]) / len(np.unique(groups))
    assert 0.19 <= frac <= 0.21


def test_target_encoding_uses_fit_rows_only_and_falls_back_to_species():
    y = np.array([1.0, 3.0, 5.0, 7.0])
    strain = np.array(["s1", "s1", "s2", "s2"])
    species = np.array(["spA", "spA", "spA", "spA"])
    out_apply = strain_target_encoding(strain, species, y, np.array(["s1", "s2", "new"]),
                                       np.array(["spA", "spA", "spA"]), k=0.0)
    assert out_apply[0] == pytest.approx(2.0)
    assert out_apply[1] == pytest.approx(6.0)
    assert out_apply[2] == pytest.approx(4.0)  # unseen strain -> species mean
    # changing labels of a strain not in the fit set cannot affect its encoding
    y2 = y.copy()
    y2[2] += 100.0
    out2 = strain_target_encoding(strain, species, y2, np.array(["s1"]), np.array(["spA"]), k=0.0)
    assert out2[0] == pytest.approx(out_apply[0])


def test_concordance_tie_rules():
    y = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 1.0])
    # pairs: (0,1) obs 1, pred 0 -> tie=0.5; (2,3) obs 1, pred 1 -> 1; (4,5) obs tie -> excluded
    pairs = np.array([[0, 1], [2, 3], [4, 5]])
    pred = np.array([1.0, 1.0, 1.0, 2.0, 1.0, 1.0])
    value, n_eval = concordance(y, pred, pairs)
    assert n_eval == 2
    assert value == pytest.approx((0.5 + 1.0) / 2)
    # tolerance: tiny float jitter counts as a predicted tie
    pred_jitter = np.array([1.0, 1.0 + 1e-12, 1.0, 2.0, 1.0, 1.0])
    assert concordance(y, pred_jitter, pairs)[0] == pytest.approx(value)
    # a constant prediction gives 0.5 by construction
    assert concordance(y, np.ones_like(y), pairs) == (0.5, 2)


def test_bootstrap_determinism_and_m1_is_chance():
    rng = np.random.default_rng(0)
    n = 120
    groups = np.repeat(np.array([f"g{i}" for i in range(40)]), 3)
    y = rng.normal(2.0, 2.0, n)
    p1 = np.repeat(rng.normal(2.0, 1.0, 40), 3)  # constant within group
    p2 = p1 + rng.normal(0, 0.2, n)
    # create a few contrast pairs inside groups
    pairs = np.array([[i, i + 1] for i in range(0, n, 3)])
    a = cluster_bootstrap(groups, y, {"M1": p1, "M2": p2}, pairs, draws=200, seed=20261229)
    b = cluster_bootstrap(groups, y, {"M1": p1, "M2": p2}, pairs, draws=200, seed=20261229)
    assert a == b
    assert a["models"]["M1"]["concordance"]["observed"] == 0.5
    assert a["draws"] == 200
    assert a["delta_mae"]["p_one_sided"] >= 1.0 / 201.0 - 1e-12


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_dev_pipeline_smoke_and_determinism(tmp_path):
    if not DEFAULT_CACHE.exists():
        pytest.skip("parsed snapshot cache not built")
    a = run_dev_pilot(tmp_path / "a", do_bootstrap=False)
    b = run_dev_pilot(tmp_path / "b", do_bootstrap=False)
    assert a["predictions_sha256"] == b["predictions_sha256"]
    assert a["n_dev_rows"] == 19326
    assert a["models"]["M1"]["concordance"] == 0.5
    assert 0.5 < a["models"]["M2"]["concordance"] < 1.0
    assert math.isfinite(a["delta_mae"])
    assert (tmp_path / "a" / "dev_predictions.csv").is_file()
    assert (tmp_path / "a" / "dev_metrics.json").is_file()


def test_confirmatory_named_pair_and_decision_rule():
    rng = np.random.default_rng(1)
    n = 90
    groups = np.repeat(np.array([f"g{i}" for i in range(30)]), 3)
    y = rng.normal(2.0, 2.0, n)
    p1 = np.repeat(rng.normal(2.0, 1.0, 30), 3)
    p2 = p1 + rng.normal(0, 0.5, n)
    pairs = np.array([[i, i + 1] for i in range(0, n, 3)])
    a = cluster_bootstrap(groups, y, {"M1_ridge": p1, "M2_ridge": p2}, pairs, draws=100, seed=20261229)
    assert "delta_mae" in a and "concordance_M2_vs_chance" in a
    assert a["delta_mae"]["observed"] == pytest.approx(
        float(np.mean(np.abs(y - p1)) - np.mean(np.abs(y - p2))))
    # effect-size threshold + Holm: a large effect with tiny p passes; same effect without significance fails
    ok = h2_decision(0.12, 0.0005, 0.08, 0.65, 0.0005, 0.58)
    assert ok["status"] == "COMPLETE" and ok["H2a_pass"] and ok["H2b_pass"] and ok["H2_pass"]
    small = h2_decision(0.08, 0.0005, 0.05, 0.65, 0.0005, 0.58)
    assert not small["H2a_pass"] and small["H2b_pass"] and not small["H2_pass"]
    # Holm boundary: with equal p = 0.03 the smaller-rank p*2 = 0.06 > 0.05 -> neither significant
    ns = h2_decision(0.12, 0.03, 0.01, 0.65, 0.03, 0.55)
    assert not ns["H2a_pass"] and not ns["H2b_pass"]
    inc = h2_decision(0.12, None, None, 0.65, 0.001, 0.58)
    assert inc["status"] == "INCOMPLETE" and not inc["H2a_pass"] and not inc["H2b_pass"]


def test_h1_descriptive_exact_twofold_ratio():
    from amp_mic_condition_transfer.secondary import h1_descriptive
    rows = pd.DataFrame({
        "group_key": ["g1", "g1", "g2", "g2"],
        "medium": ["mhb", "lbb", "mhb", "lbb"],
        "salt": ["", "", "", ""], "cfu": ["", "", "", ""], "ph": [None, None, None, None],
        "ionic": ["", "", "", ""],
        "mic_uM": [0.1, 0.2, 0.1, 0.4], "mic_ugml": [0.1, 0.2, 0.1, 0.4],
    })
    out = h1_descriptive(rows, draws=50, seed=1)
    assert out["n_pairs"] == 2
    assert out["frac_ge1_twofold"] == pytest.approx(1.0)
    assert out["frac_ge2_fourfold"] == pytest.approx(0.5)
