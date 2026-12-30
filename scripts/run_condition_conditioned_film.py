#!/usr/bin/env python3
"""Post-freeze interaction-capable condition model: FiLM-conditioned neural probe on frozen ESM-2 8M embeddings.

Explicit sequence x condition interaction: a peptide representation (frozen ESM-2 mean embedding plus
descriptor/species/train-only strain encoding) is modulated by condition metadata through learned
feature-wise scale and shift (FiLM), and condition features also enter a direct branch. Compared with
an otherwise identical condition-blind probe on the frozen primary 5-fold peptide-strain split.
This is not full transformer fine-tuning; it is a deterministic CPU neural probe that adds explicit
condition modulation while retaining the frozen embedding baseline.
Outputs results/verified/confirmatory-2026-12-29/film-models-metrics.json and local predictions.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "src"))
from amp_mic_condition_transfer.data import load_rows  # noqa: E402
from amp_mic_condition_transfer.evaluate import BOOTSTRAP_SEED, cluster_bootstrap, concordance, contrast_pairs, mae  # noqa: E402
from amp_mic_condition_transfer.features import load_vocab  # noqa: E402
from amp_mic_condition_transfer.models import TE_SMOOTHING, BaseFeatures, strain_target_encoding  # noqa: E402
from amp_mic_condition_transfer.splits import SEED, assign_group_folds, dev_partition  # noqa: E402

OUT = PROJ / "results" / "verified" / "confirmatory-2026-12-29" / "film-models-metrics.json"
RUN = PROJ / "results" / "runs" / "film-models"
EMB = PROJ / "data" / "cache" / "esm2_8m_peptide_embeddings.parquet"
N_FOLDS = 5
EPOCHS = 35
BATCH = 512
HIDDEN = 128
torch.set_num_threads(4)


class Probe(nn.Module):
    def __init__(self, n_base, n_cond, hidden=HIDDEN, conditioned=True):
        super().__init__()
        self.conditioned = conditioned
        self.base = nn.Sequential(nn.Linear(n_base, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.cond = nn.Sequential(nn.Linear(n_cond, hidden), nn.ReLU())
        self.film = nn.Linear(n_cond, hidden * 2)
        self.direct = nn.Linear(n_cond, hidden) if conditioned else None
        self.head = nn.Linear(hidden, 1)

    def forward(self, xb, xc=None):
        h = self.base(xb)
        if self.conditioned:
            hc = self.cond(xc)
            gamma_beta = self.film(xc)
            gamma, beta = gamma_beta[:, :HIDDEN], gamma_beta[:, HIDDEN:]
            h = torch.relu(h * (1.0 + gamma) + beta + self.direct(xc))
        return self.head(h).squeeze(-1)


def impute_scale(A_tr, A_va):
    med = np.nanmedian(A_tr, axis=0); med = np.where(np.isnan(med), 0.0, med)
    ind = np.where(np.isnan(A_tr)); A_tr[ind] = med[ind[1]]
    ind = np.where(np.isnan(A_va)); A_va[ind] = med[ind[1]]
    sc = StandardScaler().fit(A_tr)
    return sc.transform(A_tr).astype(np.float32), sc.transform(A_va).astype(np.float32)


def train_predict(Xb_tr, Xc_tr, y_tr, Xb_va, Xc_va, conditioned, seed):
    torch.manual_seed(seed)
    model = Probe(Xb_tr.shape[1], Xc_tr.shape[1] if conditioned else 0, conditioned=conditioned)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    ymean, ystd = float(y_tr.mean()), float(y_tr.std() or 1.0)
    yt = torch.tensor((y_tr - ymean) / ystd, dtype=torch.float32)
    xb = torch.tensor(Xb_tr); xc = torch.tensor(Xc_tr) if conditioned else None
    n = len(yt); rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            opt.zero_grad()
            pred = model(xb[idx], xc[idx] if conditioned else None)
            loss = loss_fn(pred, yt[idx])
            loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pb = torch.tensor(Xb_va); pc = torch.tensor(Xc_va) if conditioned else None
        out = model(pb, pc if conditioned else None).numpy()
    return out * ystd + ymean, float(loss_fn(model(xb, xc if conditioned else None), yt).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--permute-condition", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--run-out", default=str(RUN))
    args = ap.parse_args()
    t0 = time.time()
    df = load_rows(); ex = df[df["exact_point"]].reset_index(drop=True)
    pool = ex[~dev_partition(ex["group_key"])].reset_index(drop=True)
    base = BaseFeatures(pool, load_vocab())
    emb = pd.read_parquet(EMB).set_index("peptide_key")
    E = emb.reindex(base.rows["peptide_key"].to_numpy()).to_numpy(dtype=np.float64)
    if np.isnan(E).any():
        raise RuntimeError("missing ESM embedding")
    fold = assign_group_folds(base.group, seed=SEED, n_folds=N_FOLDS)
    p_blind = np.full(base.n, np.nan); p_cond = np.full(base.n, np.nan)
    blind_cols = list(base.blind_cols)
    cond_cols = [c for c in base.cond_cols if c not in base.blind_cols]
    cond_X = base.X[cond_cols].copy()
    if args.permute_condition:
        rng = np.random.default_rng(20261231)
        vals = cond_X.to_numpy(dtype=float)
        for _g, pos in base.rows.groupby("group_key", sort=False).indices.items():
            vals[pos] = vals[rng.permutation(pos)]
        cond_X = pd.DataFrame(vals, columns=cond_cols)
    out_folds = []
    for f in range(N_FOLDS):
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        te_tr = strain_target_encoding(base.strain[tr], base.species[tr], base.y[tr], base.strain[tr], base.species[tr], k=TE_SMOOTHING)
        te_va = strain_target_encoding(base.strain[tr], base.species[tr], base.y[tr], base.strain[va], base.species[va], k=TE_SMOOTHING)
        Btr = base.X.iloc[tr][blind_cols].to_numpy(float); Bva = base.X.iloc[va][blind_cols].to_numpy(float)
        Ctr = cond_X.iloc[tr].to_numpy(float); Cva = cond_X.iloc[va].to_numpy(float)
        Btr = np.column_stack([te_tr, Btr, E[tr]]); Bva = np.column_stack([te_va, Bva, E[va]])
        Btr, Bva = impute_scale(Btr, Bva)
        Ctr, Cva = impute_scale(Ctr, Cva)
        pb, lb = train_predict(Btr, Ctr, base.y[tr], Bva, Cva, conditioned=False, seed=SEED + f)
        pc, lc = train_predict(Btr, Ctr, base.y[tr], Bva, Cva, conditioned=True, seed=SEED + f)
        p_blind[va] = pb; p_cond[va] = pc
        out_folds.append({"fold": f, "blind_train_mse_scaled": lb, "cond_train_mse_scaled": lc})
        print("fold", f, "blind", round(mae(base.y[va], pb), 3), "cond", round(mae(base.y[va], pc), 3), flush=True)
    pairs = contrast_pairs(base.rows)
    boot = cluster_bootstrap(base.group, base.y, {"M1": p_blind, "M2": p_cond}, pairs, draws=2000, seed=BOOTSTRAP_SEED)
    c2, n_eval = concordance(base.y, p_cond, pairs)
    res = {
        "description": "post-freeze interaction-capable condition model: FiLM-conditioned neural probe on frozen ESM-2 8M embeddings with explicit condition scale/shift modulation; exploratory, not preregistered",
        "permuted_condition": bool(args.permute_condition),
        "architecture": "base MLP on ESM-2 embedding + descriptor/species/train-only strain encoding; condition branch modulates hidden units via FiLM (gamma, beta) plus direct condition branch",
        "n_rows": int(base.n), "n_groups": int(pd.Series(base.group).nunique()), "n_folds": N_FOLDS,
        "epochs": EPOCHS, "batch_size": BATCH, "hidden": HIDDEN, "threads": 4,
        "M1_film_mae": mae(base.y, p_blind), "M2_film_mae": mae(base.y, p_cond),
        "delta_mae_M1_minus_M2": mae(base.y, p_blind) - mae(base.y, p_cond),
        "M2_film_concordance": c2, "M2_film_n_evaluable": int(n_eval),
        "bootstrap": {"delta_mae": boot["delta_mae"], "M2_concordance": boot["models"]["M2"]["concordance"]},
        "folds": out_folds, "runtime_seconds": round(time.time() - t0, 1),
    }
    outdir = Path(args.run_out); outpath = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True); outpath.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"group_key": base.group, "peptide_key": base.peptide, "species": base.species,
                  "y": base.y, "fold": fold, "pred_M1_film": p_blind, "pred_M2_film": p_cond}).to_csv(outdir / "predictions.csv", index=False)
    outpath.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res, indent=1)[:3500])


if __name__ == "__main__":
    main()
