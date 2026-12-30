#!/usr/bin/env python3
"""Same-condition-spread concordance reference with cluster-bootstrap CI and sigma sensitivity (post-freeze)."""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import load_rows
from amp_mic_condition_transfer.evaluate import _differs, contrast_pairs
from amp_mic_condition_transfer.features import load_vocab
from amp_mic_condition_transfer.models import BaseFeatures
from amp_mic_condition_transfer.splits import dev_partition

OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "noise-ceiling-concordance.json"


def main():
    t0 = time.time()
    df = load_rows()
    ex = df[df["exact_point"]].reset_index(drop=True)
    recs = ex[["group_key", "medium", "salt", "cfu", "ph", "ionic", "mic_uM"]].to_dict("records")
    idx = ex.groupby("group_key", sort=False).indices
    # group-keyed same-condition squared differences
    diff_sq = {}
    diff_n = {}
    diff_vals = []
    for g, pos in idx.items():
        if len(pos) < 2:
            continue
        for i in range(len(pos)):
            a = recs[pos[i]]
            for j in range(i + 1, len(pos)):
                b = recs[pos[j]]
                if not _differs(a["medium"], b["medium"], a["salt"], b["salt"], a["cfu"], b["cfu"],
                                a["ph"], b["ph"], a["ionic"], b["ionic"]):
                    d = float(np.log2(a["mic_uM"] / b["mic_uM"]))
                    diff_vals.append(d)
                    diff_sq[g] = diff_sq.get(g, 0.0) + d * d
                    diff_n[g] = diff_n.get(g, 0) + 1
    sigma = float(np.sqrt(np.mean(np.square(diff_vals)) / 2.0))

    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, load_vocab())
    pairs = contrast_pairs(base.rows)
    y = base.y
    dt = y[pairs[:, 1]] - y[pairs[:, 0]]
    keep = dt != 0
    p = pairs[keep]
    dy = np.abs(dt[keep])
    phi = norm.cdf(dy / (sigma * np.sqrt(2.0)))
    ceil = float(np.mean(phi))
    garr = base.group
    # per-group phi sums and counts for evaluable contrast pairs
    glist = np.unique(garr)
    gidx = {g: i for i, g in enumerate(glist)}
    pg = np.array([gidx[g] for g in garr[p[:, 0]]])
    n_g = len(glist)
    phi_sum = np.bincount(pg, weights=phi, minlength=n_g)
    phi_cnt = np.bincount(pg, minlength=n_g).astype(float)
    sq_arr = np.array([diff_sq.get(g, 0.0) for g in glist])
    n_arr = np.array([diff_n.get(g, 0) for g in glist], dtype=float)

    rng = np.random.default_rng(20261229)
    draws = 2000
    sig_bs = np.empty(draws)
    ceil_bs = np.empty(draws)
    done = 0
    while done < draws:
        k = min(200, draws - done)
        w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g), size=k).astype(float)
        sig_bs[done:done + k] = np.sqrt((w @ sq_arr) / (2.0 * (w @ n_arr)))
        ceil_bs[done:done + k] = (w @ phi_sum) / (w @ phi_cnt)
        done += k
    out = {
        "description": "same-condition-spread concordance reference: probability a sign of an observed contrast pair is preserved under independent Gaussian perturbation with variance estimated from same-condition pair differences; cluster bootstrap resamples peptide-strain groups and propagates both sigma and the contrast-pair mix (assumption-based, not an i.i.d. measurement-error bound)",
        "sigma_same_log2": sigma,
        "sigma_ci95": [float(np.quantile(sig_bs, 0.025)), float(np.quantile(sig_bs, 0.975))],
        "n_same_condition_diffs": int(len(diff_vals)),
        "n_contrast_pairs_evaluable": int(keep.sum()),
        "ceiling_concordance": ceil,
        "ceiling_ci95": [float(np.quantile(ceil_bs, 0.025)), float(np.quantile(ceil_bs, 0.975))],
        "sigma_sensitivity": {
            "sigma_minus25_ceiling": float(np.mean(norm.cdf(dy / (0.75 * sigma * np.sqrt(2.0))))),
            "sigma_plus25_ceiling": float(np.mean(norm.cdf(dy / (1.25 * sigma * np.sqrt(2.0))))),
        },
        "M2_ridge_concordance": 0.5393027284538762,
        "M2_ridge_fraction_of_ceiling": 0.5393027284538762 / ceil,
        "M2_hist_concordance": 0.6294932871372889,
        "M2_hist_fraction_of_ceiling": 0.6294932871372889 / ceil,
        "ACR_concordance": 0.634365526201819,
        "ACR_fraction_of_ceiling": 0.634365526201819 / ceil,
        "bootstrap": {"draws": draws, "seed": 20261229, "cluster": "peptide-strain group"},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
