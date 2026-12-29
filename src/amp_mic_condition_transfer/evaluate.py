"""Metrics: MAE, within-group pairwise concordance, cluster bootstrap, Holm."""
from __future__ import annotations

import numpy as np
import pandas as pd

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261229
MAE_THRESHOLD = 0.10
CONCORDANCE_THRESHOLD = 0.60
ALPHA = 0.05
_PAIRED_MODEL_NAMES = (("M1", "M2"), ("M1_ridge", "M2_ridge"), ("M1_hist", "M2_hist"))


def paired_model_names(preds) -> tuple[str, str] | None:
    """Return the (condition-blind, condition-aware) pair present in a prediction dict."""
    names = set(preds)
    for blind, aware in _PAIRED_MODEL_NAMES:
        if blind in names and aware in names:
            return blind, aware
    return None


def h2_decision(delta_mae, delta_p, delta_ci_lo, concordance, conc_p, conc_ci_lo,
                mae_threshold: float = MAE_THRESHOLD,
                conc_threshold: float = CONCORDANCE_THRESHOLD,
                alpha: float = ALPHA) -> dict:
    """Prespecified H2 decision rule: effect-size threshold, 95% CI lower bound above the null,
    and Holm-adjusted one-sided bootstrap p < alpha."""
    values = [delta_mae, delta_p, delta_ci_lo, concordance, conc_p, conc_ci_lo]
    if any(v is None or not np.isfinite(v) for v in values):
        return {"status": "INCOMPLETE", "H2a_pass": False, "H2b_pass": False, "H2_pass": False}
    adj = holm([float(delta_p), float(conc_p)])
    h2a_pass = bool(delta_mae >= mae_threshold and delta_ci_lo > 0.0 and adj[0] < alpha)
    h2b_pass = bool(concordance >= conc_threshold and conc_ci_lo > 0.5 and adj[1] < alpha)
    return {
        "status": "COMPLETE",
        "delta_mae": float(delta_mae),
        "delta_ci_lo": None if delta_ci_lo is None else float(delta_ci_lo),
        "delta_p_one_sided": float(delta_p),
        "delta_p_holm": float(adj[0]),
        "delta_mae_ge_threshold": bool(delta_mae >= mae_threshold),
        "delta_ci_excludes_null": bool(delta_ci_lo > 0.0),
        "delta_significant_holm": bool(adj[0] < alpha),
        "concordance": float(concordance),
        "conc_ci_lo": None if conc_ci_lo is None else float(conc_ci_lo),
        "conc_p_one_sided": float(conc_p),
        "conc_p_holm": float(adj[1]),
        "concordance_ge_threshold": bool(concordance >= conc_threshold),
        "conc_ci_excludes_null": bool(conc_ci_lo > 0.5),
        "conc_significant_holm": bool(adj[1] < alpha),
        "H2a_pass": h2a_pass,
        "H2b_pass": h2b_pass,
        "H2_pass": bool(h2a_pass and h2b_pass),
    }


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def _differs(a_med, b_med, a_salt, b_salt, a_cfu, b_cfu, a_ph, b_ph, a_ion, b_ion) -> bool:
    def both_diff(x, y):
        return bool(x) and bool(y) and x != y

    if both_diff(a_med, b_med) or both_diff(a_salt, b_salt) or both_diff(a_cfu, b_cfu) or both_diff(a_ion, b_ion):
        return True
    if a_ph is not None and b_ph is not None:
        if not (isinstance(a_ph, float) and np.isnan(a_ph)) and not (isinstance(b_ph, float) and np.isnan(b_ph)):
            if abs(float(a_ph) - float(b_ph)) >= 0.5:
                return True
    return False


def contrast_pairs(df: pd.DataFrame) -> np.ndarray:
    """Unordered within-group contrast pairs under the frozen kill-test field rules
    (both rows non-empty and unequal; pH differs by >= 0.5). Rows are positional."""
    cols = ["group_key", "medium", "salt", "cfu", "ph", "ionic"]
    d = df[cols].reset_index(drop=True)
    pairs = []
    for _gk, g in d.groupby("group_key", sort=False):
        idx = g.index.to_numpy()
        rows = g.to_dict("records")
        for i in range(len(idx)):
            ri = rows[i]
            for j in range(i + 1, len(idx)):
                rj = rows[j]
                if _differs(
                    ri["medium"], rj["medium"], ri["salt"], rj["salt"], ri["cfu"], rj["cfu"],
                    ri["ph"], rj["ph"], ri["ionic"], rj["ionic"],
                ):
                    pairs.append((int(idx[i]), int(idx[j])))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


PRED_TIE_TOL = 1e-9


def concordance(y_true: np.ndarray, y_pred: np.ndarray, pairs: np.ndarray,
                tol: float = PRED_TIE_TOL) -> tuple[float, int]:
    """Pairwise sign concordance on observed non-tied pairs.

    Observed ties (y_j == y_i) carry no sign and are excluded. A predicted tie
    (|pred_j - pred_i| <= tol log2 uM) counts as 0.5 (half credit), the same convention
    as AUC/Gini ties; this makes the condition-blind model (constant within a group)
    equal to 0.5 by construction rather than undefined. Returns (value, n_evaluable)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(pairs) == 0:
        return float("nan"), 0
    dt = y_true[pairs[:, 1]] - y_true[pairs[:, 0]]
    dp = y_pred[pairs[:, 1]] - y_pred[pairs[:, 0]]
    keep = dt != 0
    if keep.sum() == 0:
        return float("nan"), 0
    tied = np.abs(dp) <= tol
    score = np.where(tied, 0.5, (np.sign(dt) == np.sign(dp)).astype(np.float64))
    return float(score[keep].mean()), int(keep.sum())


def _pair_arrays(y_true: np.ndarray, y_pred: np.ndarray, pairs: np.ndarray,
                 tol: float = PRED_TIE_TOL):
    if len(pairs) == 0:
        z = np.zeros(0)
        return np.zeros(0, dtype=np.int64), z, np.zeros(0, dtype=bool), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    dt = y_true[pairs[:, 1]] - y_true[pairs[:, 0]]
    dp = y_pred[pairs[:, 1]] - y_pred[pairs[:, 0]]
    tied = np.abs(dp) <= tol
    score = np.where(tied, 0.5, (np.sign(dt) == np.sign(dp)).astype(np.float64))
    keep = dt != 0
    return pairs[:, 0], score, keep, tied, (dt == 0)


def cluster_bootstrap(
    groups: np.ndarray,
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    pairs: np.ndarray,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """One shared cluster bootstrap over peptide-strain groups (resample groups with replacement).

    Per draw: MAE of each model on sampled rows, delta_mae = MAE(M1) - MAE(M2), and concordance
    of each model on evaluable contrast pairs whose group was sampled.
    """
    groups = np.asarray(groups)
    uniq, g_inv = np.unique(groups, return_inverse=True)
    n_groups = len(uniq)
    y_true = np.asarray(y_true, dtype=np.float64)
    n_rows_g = np.bincount(g_inv, minlength=n_groups).astype(np.float64)
    sums = {name: np.bincount(g_inv, weights=np.abs(y_true - np.asarray(p)), minlength=n_groups)
            for name, p in preds.items()}

    pair_g = g_inv[pairs[:, 0]] if len(pairs) else np.zeros(0, dtype=np.int64)
    pair_stats = {}
    pair_meta = {}
    for name, p in preds.items():
        _g, score, keep, tied, obs_tied = _pair_arrays(y_true, p, pairs)
        pg = pair_g[keep] if len(pairs) else np.zeros(0, dtype=np.int64)
        pair_stats[name] = (
            np.bincount(pg, minlength=n_groups).astype(np.float64) if len(pg) else np.zeros(n_groups),
            np.bincount(pg, weights=score[keep], minlength=n_groups) if len(pg) else np.zeros(n_groups),
        )
        pair_meta[name] = {"n_pred_tied_among_evaluable": int((tied & keep).sum()),
                           "n_obs_tied": int(obs_tied.sum())}
    all_pair_g = pair_g

    rng = np.random.default_rng(seed)
    out_draws = {name: np.empty(draws) for name in preds}
    conc_draws = {name: np.empty(draws) for name in preds}
    npairs_draws = np.empty(draws)
    chunk = 250
    done = 0
    pvals = np.full(n_groups, 1.0 / n_groups)
    while done < draws:
        n = min(chunk, draws - done)
        counts = rng.multinomial(n_groups, pvals, size=n).astype(np.float64)
        nr = counts @ n_rows_g
        nr_safe = np.where(nr > 0, nr, 1.0)
        for name in preds:
            out_draws[name][done:done + n] = (counts @ sums[name]) / nr_safe
            npairs = counts @ pair_stats[name][0]
            nps = np.where(npairs > 0, npairs, 1.0)
            cd = (counts @ pair_stats[name][1]) / nps
            cd[npairs == 0] = np.nan
            conc_draws[name][done:done + n] = cd
        npairs_all = counts @ np.bincount(all_pair_g, minlength=n_groups) if len(all_pair_g) else np.zeros(n)
        npairs_draws[done:done + n] = npairs_all
        done += n

    def summarize(arr, obs, null):
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            out = {"observed": float(obs) if obs is not None else None, "ci_lo": None, "ci_hi": None, "n_draws": 0}
            if null is not None:
                out["p_one_sided"] = None
            return out
        lo, hi = np.quantile(finite, [0.025, 0.975])
        out = {"observed": float(obs), "ci_lo": float(lo), "ci_hi": float(hi), "n_draws": int(len(finite))}
        if null is not None:
            out["p_one_sided"] = float((1.0 + float(np.sum(finite <= null))) / (len(finite) + 1.0))
        return out

    n_eval_total = int(_pair_arrays(y_true, np.zeros_like(y_true), pairs)[2].sum()) if len(pairs) else 0
    res = {"n_groups": int(n_groups), "n_rows": int(len(y_true)), "n_pairs": int(len(pairs)),
           "n_pairs_evaluable": n_eval_total, "draws": int(draws), "seed": int(seed),
           "pred_tie_tol_log2": PRED_TIE_TOL, "tie_rule": "observed ties excluded; predicted ties count 0.5",
           "models": {}}
    for name, p in preds.items():
        p_arr = np.asarray(p, dtype=np.float64)
        conc, n_eval = concordance(y_true, p_arr, pairs)
        res["models"][name] = {
            "mae": summarize(out_draws[name], float(np.mean(np.abs(y_true - p_arr))), None),
            "concordance": {**summarize(conc_draws[name], conc, 0.5), "n_evaluable": int(n_eval),
                            **pair_meta[name]},
        }
    pair = paired_model_names(preds)
    if pair is not None:
        m1, m2 = pair
        dmae_draws = out_draws[m1] - out_draws[m2]
        obs_dmae = float(np.mean(np.abs(y_true - preds[m1])) - np.mean(np.abs(y_true - preds[m2])))
        res["delta_mae"] = summarize(dmae_draws, obs_dmae, 0.0)
        # A condition-blind model is constant within a peptide-strain group by construction, so its
        # within-group pairwise differences are all zero (ties, no evaluable pairs). H2b is M2
        # concordance against chance 0.5, not a paired difference against M1.
        c2, _ = concordance(y_true, preds[m2], pairs)
        res["concordance_M2_vs_chance"] = summarize(conc_draws[m2] - 0.5, c2 - 0.5, 0.0)
    return res


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as input)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvalues[i])
        running = max(running, val)
        adj[i] = running
    return adj
