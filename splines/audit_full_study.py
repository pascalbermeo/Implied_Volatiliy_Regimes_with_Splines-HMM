"""Independently reconcile full-study dates, artifacts, predictions, and features."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from splines.run_splines import ROOT, sha256_file, write_json
from splines.extract_features import FEATURE_NAMES
from splines.run_full_study import check_handoff


def audit(folder):
    folder=Path(folder)
    meta=json.loads((folder/'run.json').read_text())
    if meta['status'] not in ('complete','complete_with_failures'):
        raise ValueError('Study is unfinished.')
    for name,digest in meta['artifacts'].items():
        assert sha256_file(folder/name)==digest,name
    for name,digest in meta['input_hashes'].items():
        assert sha256_file(ROOT/'data/processed'/name)==digest,name
    expected=pd.read_csv(ROOT/'data/processed/quality/daily_summary.csv',parse_dates=['date']).sort_values('date')
    features=pd.read_parquet(folder/'daily_features.parquet')
    check_handoff(features,expected)
    fits=np.load(folder/'surface_fits.npz',allow_pickle=False)
    np.testing.assert_array_equal(fits['dates'],features.date.dt.strftime('%Y-%m-%d').to_numpy())
    index={str(date):i for i,date in enumerate(fits['dates'])}
    spec=json.loads((folder/'frozen_spec.json').read_text())
    assert sha256_file(folder/'frozen_spec.json')==meta['frozen_spec_sha256']
    bx=BSpline(fits['knots_x'],np.eye(spec['config']['n_basis_x']),int(fits['degree']),extrapolate=False)
    bt=BSpline(fits['knots_t'],np.eye(spec['config']['n_basis_t']),int(fits['degree']),extrapolate=False)
    def predict(coef,x,t):
        return np.einsum('ij,jk,ik->i',bx(np.clip(x,-.3,.3)),coef,bt(np.clip(t,7/365,1)))
    count=0; max_error=0.; accum={split:dict(n=0,sse=0.,sae=0.) for split in ('development','validation','evaluation')}
    for path in sorted((folder/'months').glob('*/heldout_predictions.parquet')):
        frame=pd.read_parquet(path)
        assert not frame.duplicated(['secid','date','optionid']).any()
        for date,day in frame.groupby('date'):
            coef=fits['score_coefficients'][index[date.strftime('%Y-%m-%d')]]
            reconstructed=predict(coef,day.log_moneyness.to_numpy(),day.maturity_years.to_numpy())
            np.testing.assert_allclose(reconstructed,day.predicted_iv,rtol=1e-12,atol=1e-12)
            max_error=max(max_error,float(np.max(np.abs(reconstructed-day.predicted_iv))))
        error=frame.predicted_iv-frame.implied_volatility
        if len(frame):
            bucket=accum[str(frame.split.iloc[0])]
            bucket['n']+=len(frame);bucket['sse']+=float((error**2).sum());bucket['sae']+=float(error.abs().sum())
        count+=len(frame)
    # Reconstruct feature values directly from four anchor predictions, independent of extraction code.
    largest_feature_error=0.
    for i,row in enumerate(features.itertuples()):
        if row.fit_status!='ok': continue
        a,b,c,d=predict(fits['feature_coefficients'][i],np.array([-.05,0,.05,0]),np.array([30,30,30,90])/365)
        values=np.array([b,(a-b)/.05,(a-2*b+c)/.05**2,(d-b)/(60/365)])
        saved=np.array([getattr(row,key) for key in FEATURE_NAMES])
        np.testing.assert_allclose(values,saved,rtol=1e-10,atol=1e-10)
        largest_feature_error=max(largest_feature_error,float(np.max(np.abs(values-saved))))
    metrics=pd.read_csv(folder/'split_metrics.csv').set_index('split')
    for split,values in accum.items():
        assert metrics.loc[split,'n_heldout']==values['n']
        np.testing.assert_allclose(metrics.loc[split,'pooled_rmse'],np.sqrt(values['sse']/values['n']),rtol=1e-12)
        np.testing.assert_allclose(metrics.loc[split,'pooled_mae'],values['sae']/values['n'],rtol=1e-12)
    # Full validation run must reproduce the previously locked model's assessed coefficients.
    comparison=np.load(ROOT/'results/splines/comparison_v1/validation/surface_fits.npz',allow_pickle=False)
    positions=[index[str(d)] for d in comparison['dates']]
    for key,old in [('score_coefficients','selected_score'),('feature_coefficients','selected_full')]:
        np.testing.assert_allclose(fits[key][positions],comparison[old],rtol=1e-12,atol=1e-12)
    for name in ('daily_features.parquet','fit_diagnostics.csv'):
        assert sha256_file(ROOT/'results/splines'/name)==meta['artifacts'][name]
    result=dict(status='passed',n_dates=len(features),n_predictions_reconstructed=count,
                maximum_prediction_difference=max_error,maximum_feature_difference=largest_feature_error,
                all_input_and_artifact_hashes_verified=True,canonical_handoff_matches=True,
                validation_reproduces_locked_model=True,
                run_sha256=sha256_file(folder/'run.json'),audit_script_sha256=sha256_file(Path(__file__)))
    write_json(folder/'audit.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    audit(ROOT/'results/splines/full_study_v1')
