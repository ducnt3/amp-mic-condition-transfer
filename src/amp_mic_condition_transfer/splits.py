"""Deterministic grouped fold assignment."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 20261229
DEV_SEED = 20261230
DEV_FRAC = 0.20
N_FOLDS = 5


def dev_partition(groups: pd.Series | np.ndarray, seed: int = DEV_SEED, frac: float = DEV_FRAC) -> np.ndarray:
    """Boolean mask: True for rows whose group is in the development partition.
    Unique group keys are sorted, shuffled with `seed`, and the first round(frac * n) go to dev."""
    g = np.asarray(groups)
    unique = sorted(set(g.tolist()))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique))
    n_dev = int(round(frac * len(unique)))
    dev_groups = {unique[i] for i in perm[:n_dev]}
    return np.array([k in dev_groups for k in g], dtype=bool)


def assign_group_folds(groups: pd.Series | np.ndarray, seed: int = SEED, n_folds: int = N_FOLDS) -> np.ndarray:
    """Balanced group-k-fold: sorted unique groups are shuffled with `seed`, then each
    group is assigned to the fold with the fewest rows so far (tie -> lowest fold)."""
    g = np.asarray(groups)
    unique = sorted(set(g.tolist()))
    counts = pd.Series(g).value_counts().to_dict()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique))
    totals = [0] * n_folds
    fold_of = {}
    for idx in perm:
        key = unique[idx]
        f = int(np.argmin(totals))
        fold_of[key] = f
        totals[f] += int(counts[key])
    return np.array([fold_of[k] for k in g], dtype=np.int64)
