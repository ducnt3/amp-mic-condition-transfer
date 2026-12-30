#!/usr/bin/env python3
"""In-sample linear condition oracle reference (post-freeze reviewer request: MAE attainability)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.evaluate import mae  # noqa: E402
from amp_mic_condition_transfer.features import load_vocab  # noqa: E402
from amp_mic_condition_transfer.models import BaseFeatures, strain_target_encoding  # noqa: E402
from amp_mic_condition_transfer.splits import dev_partition  # noqa: E402

OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "oracle-condition-reference.json"


def main():
    ex = load_rows(); ex = ex[ex["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    b = BaseFeatures(pool, load_vocab())
    te = strain_target_encoding(b.strain, b.species, b.y, b.strain, b.species)
    def pred(cols):
        X = b.X[cols].to_numpy(float); med = np.nanmedian(X, axis=0); med = np.where(np.isnan(med), 0.0, med)
        ind = np.where(np.isnan(X)); X[ind] = med[ind[1]]
        X = np.column_stack([te, X]); sc = StandardScaler().fit(X); Xs = sc.transform(X)
        m = Ridge(alpha=10.0, solver="cholesky").fit(Xs, b.y)
        return m.predict(Xs)
    p1 = pred(list(b.blind_cols)); p2 = pred(list(b.cond_cols))
    out = {"description": "in-sample linear oracle reference: Ridge M1/M2 fitted and evaluated on the full confirmatory pool (oracle uses all pool labels including target encoding; optimistic linear reference, not a formal ceiling for nonlinear models)",
           "alpha": 10.0, "M1_oracle_mae": mae(b.y, p1), "M2_oracle_mae": mae(b.y, p2),
           "delta_mae_M1_minus_M2": mae(b.y, p1) - mae(b.y, p2), "n_rows": int(b.n)}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
