"""Check frozen evaluation fits, missing-date retention, aggregation, and handoff protection."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from splines.fit_surfaces import holdout_mask
from splines.run_splines import ROOT, _run_month, sha256_file, write_json
from splines.run_full_study import validate_spec, check_handoff, error_totals, aggregate_metrics, publish_handoff


class FullStudyTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((ROOT/'results/splines/frozen_spec.json').read_text())

    def test_rejects_unfrozen_or_inconsistent_spec(self):
        spec=deepcopy(self.spec); spec['status']='provisional'
        with self.assertRaises(ValueError): validate_spec(spec)
        spec=deepcopy(self.spec); spec['knots_t'][4] += .001
        with self.assertRaises(AssertionError): validate_spec(spec)

    def test_evaluation_preserves_frozen_fit_and_missing_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); inputs=root/'input'
            (inputs/'options').mkdir(parents=True); (inputs/'quality').mkdir()
            x,t=np.meshgrid(np.linspace(-.3,.3,45),np.array([7,14,30,60,90,180,270,365])/365)
            frame=pd.DataFrame(dict(secid=1,date=pd.Timestamp('2025-01-02'),optionid=np.arange(x.size),
                                    split='evaluation',fit_eligible=True,log_moneyness=x.ravel(),maturity_years=t.ravel(),
                                    implied_volatility=(.2-.1*x+.5*x*x+.05*t).ravel()))
            frame.to_parquet(inputs/'options/2025-01.parquet',index=False)
            expected=pd.DataFrame(dict(date=pd.to_datetime(['2025-01-02','2025-01-03']),month='2025-01',
                                       split='evaluation',fit_eligible_rows=[len(frame),0]))
            expected.to_csv(inputs/'quality/daily_summary.csv',index=False)
            config=validate_spec(self.spec)
            with redirect_stdout(io.StringIO()):
                _run_month('2025-01',root/'first',inputs,config,study_spec=self.spec,verbose=False)
            before=pd.read_parquet(root/'first/heldout_predictions.parquet')
            mask=holdout_mask(frame,seed=self.spec['holdout_seed'])
            frame.loc[mask,'implied_volatility'] += .1
            frame.to_parquet(inputs/'options/2025-01.parquet',index=False)
            with redirect_stdout(io.StringIO()):
                _run_month('2025-01',root/'second',inputs,config,study_spec=self.spec,verbose=False)
            after=pd.read_parquet(root/'second/heldout_predictions.parquet')
            np.testing.assert_array_equal(before.predicted_iv,after.predicted_iv)
            features=pd.read_parquet(root/'first/daily_features.parquet')
            check_handoff(features,expected)
            self.assertEqual(features.fit_status.tolist(),['ok','no_eligible_data'])
            diag=pd.read_csv(root/'first/fit_diagnostics.csv')
            totals=pd.DataFrame([dict(month='2025-01',split='evaluation',**error_totals(before))])
            metrics=aggregate_metrics(totals,diag,features)[2]
            self.assertEqual(metrics['n_dates'],2); self.assertEqual(metrics['n_score_ok'],1)
            self.assertAlmostEqual(metrics['pooled_rmse'],np.sqrt(np.mean((before.predicted_iv-before.implied_volatility)**2)))
            meta=json.loads((root/'first/run.json').read_text())
            self.assertEqual(meta['config'],self.spec['config'])
            self.assertIn('evaluation',json.loads((root/'first/summary.json').read_text())['assessment'])
            changed=features.copy(); changed.loc[1,'atm_level']=.2
            with self.assertRaises(ValueError): check_handoff(changed,expected)

    def test_publish_rejects_tampered_and_existing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); run=root/'run'; run.mkdir()
            for name in ('daily_features.parquet','fit_diagnostics.csv'):
                (run/name).write_bytes(b'original')
            meta=dict(status='complete',run_id='test',frozen_spec_sha256='spec',
                      artifacts={p.name:sha256_file(p) for p in run.iterdir()})
            write_json(run/'run.json',meta)
            (run/'daily_features.parquet').write_bytes(b'changed')
            with self.assertRaises(ValueError): publish_handoff(run,root/'published')
            (run/'daily_features.parquet').write_bytes(b'original')
            publish_handoff(run,root/'published')
            with self.assertRaises(FileExistsError): publish_handoff(run,root/'published')


if __name__=='__main__': unittest.main()
