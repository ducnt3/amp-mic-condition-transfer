#!/usr/bin/env python3
"""Post-H2 within-group/study fixed-effects condition estimator (two-way demeaning; exploratory)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
PROJ=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(PROJ/'src'))
from amp_mic_condition_transfer.data import load_rows
from amp_mic_condition_transfer.features import load_vocab
from amp_mic_condition_transfer.models import BaseFeatures
from amp_mic_condition_transfer.splits import SEED, assign_group_folds, dev_partition
from amp_mic_condition_transfer.evaluate import contrast_pairs, concordance, mae
from amp_mic_condition_transfer.secondary import _impute_scale, ACR_ALPHA_GRID, bootstrap_subset_delta
from amp_mic_condition_transfer.evaluate import BOOTSTRAP_SEED
OUT=PROJ/'results/verified/confirmatory-2026-12-29/within-group-fe.json'
def twoway_demean(vals, g1, g2, iters=10):
    v=vals.astype(float).copy()
    for _ in range(iters):
        for g in (g1,g2):
            df=pd.DataFrame({'v':v,'g':g}); m=df.groupby('g')['v'].transform('mean').to_numpy(); v=v-m
    return v
def main():
    t0=time.time(); df=load_rows(); vocab=load_vocab(); ex=df[df['exact_point']].reset_index(drop=True)
    pool=ex[~dev_partition(ex['group_key'])].reset_index(drop=True); base=BaseFeatures(pool,vocab)
    fold=assign_group_folds(base.group,seed=SEED,n_folds=5); pred=pd.read_csv(PROJ/'results/runs/confirmatory-primary/predictions.csv'); p1=pred['pred_M1_ridge'].to_numpy(float)
    ccols=[c for c in base.cond_cols if c not in base.blind_cols]; Xc=base.X[ccols].to_numpy(float); n=len(base.y)
    feat=np.full(n,np.nan); y_dem=np.full(n,np.nan); alphas=[]
    for f in range(5):
        tr,va=np.where(fold!=f)[0],np.where(fold==f)[0]
        ytr=twoway_demean(base.y[tr],base.group[tr],base.study[tr])
        Xtr=np.column_stack([twoway_demean(Xc[tr,j],base.group[tr],base.study[tr]) for j in range(Xc.shape[1])])
        yva=base.y[va]-pd.Series(base.y[va]).groupby(base.group[va]).transform('mean').to_numpy()
        inner=assign_group_folds(base.group[tr],seed=SEED,n_folds=5); best=None; bm=1e18
        for alpha in ACR_ALPHA_GRID:
            errs=[]
            for k in range(5):
                itr,iva=inner!=k,inner==k
                A,B=_impute_scale(Xtr[itr].copy(),Xtr[iva].copy())
                m=Ridge(alpha=alpha,solver='cholesky',fit_intercept=True).fit(A,ytr[itr]); errs.append(float(np.mean((ytr[iva]-m.predict(B))**2)))
            mse=np.mean(errs)
            if mse<bm: bm=mse; best=alpha
        alphas.append(float(best)); A,B=_impute_scale(Xtr.copy(),Xc[va].copy()); m=Ridge(alpha=best,solver='cholesky',fit_intercept=True).fit(A,ytr); pv=m.predict(B)
        pv=pv-pd.Series(pv).groupby(base.group[va]).transform('mean').to_numpy(); feat[va]=pv; y_dem[va]=yva
    model_pred=p1+feat; pairs=contrast_pairs(base.rows); vc=pd.Series(base.group).value_counts(); multi=np.isin(base.group,vc[vc>=2].index)
    boot=bootstrap_subset_delta(base.group,base.y,p1,model_pred,multi,draws=2000,seed=BOOTSTRAP_SEED)
    out={'description':'post-H2 two-way within-group/study fixed-effects additive condition estimator (group and study demeaning; validation group-centred); exploratory, not preregistered',
         'oob_r2_within_demeaned':float(1-((y_dem-feat)**2).sum()/(y_dem**2).sum()),'alphas':alphas,
         'acr_style_multirow_delta_mae':boot,'all_rows_delta_mae':mae(base.y,p1)-mae(base.y,model_pred),
         'concordance':concordance(base.y,model_pred,pairs)[0],'n_evaluable':concordance(base.y,model_pred,pairs)[1],'runtime_seconds':round(time.time()-t0,1)}
    OUT.write_text(json.dumps(out,indent=1,sort_keys=True)+'\n'); print(json.dumps(out,indent=1))
if __name__=='__main__': main()
