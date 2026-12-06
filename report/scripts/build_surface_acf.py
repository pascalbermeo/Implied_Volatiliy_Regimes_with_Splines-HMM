"""Prepare report surface views and residual diagnostics without fitting models.

Run from the repository root: python report/scripts/build_surface_acf.py
Requires the repository's Python dependencies and PyMuPDF (for vector PDF layout).
"""
import hashlib
import json
from pathlib import Path
import sys

import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from hmm.check_state_counts import acf, forecast_pseudo_residuals as hmm_residuals
from hmm.gaussian_hmm import HMMParams
from msvar.check_states import forecast_pseudo_residuals as msvar_residuals
from msvar.model import MSVARParams

OUT = ROOT / 'report/figures'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def surface_views():
    """Reuse the original vector artwork; remove the clipped label and add padding."""
    sources = [ROOT / 'results/splines/surface_pictures' / name for name in
               ['surface_comparison.pdf', 'surface_slices.pdf']]
    surface = fitz.open(sources[0])
    slices = fitz.open(sources[1])
    # The first z-axis label is outside its original media box. Remove only that
    # damaged text and replace it inside a new margin, retaining every plotted path.
    page = surface[0]
    page.add_redact_annot(fitz.Rect(0, 161, 9, 247), fill=False)
    page.apply_redactions(images=0, graphics=0)
    # Remove the global slices title while keeping the two panel titles.
    slices[0].add_redact_annot(fitz.Rect(0, 0, 872.4, 22), fill=False)
    slices[0].apply_redactions(images=0, graphics=0)
    composed = fitz.open()
    page = composed.new_page(width=1172, height=856)
    page.show_pdf_page(fitz.Rect(34, 0, 1163, 352), surface, 0,
                       clip=fitz.Rect(0, 25, 1129, 377))
    page.insert_text((14, 225), 'Implied volatility (%)', fontsize=12, rotate=90)
    page.show_pdf_page(fitz.Rect(0, 382, 1172, 847), slices, 0,
                       clip=fitz.Rect(0, 22, 872.4, 368.4))
    composed.save(OUT / 'surface_examples.pdf', garbage=4, deflate=True)
    return {
        'source_pdfs': {str(p.relative_to(ROOT)): sha256(p) for p in sources},
        'dates': ['2017-06-15', '2020-03-16', '2024-06-14'],
        'candidate_id': 'short9_x1e-06_t1e-06', 'fit_role': 'all_eligible',
        'method': 'Vector PDF composition of saved plots; clipped first z-axis label replaced. No fitting or data changes.',
        'caption_notes': 'Illustrative dates, not regime averages; identical IV scale; observed quote dots; unsupported regions omitted.'
    }


def residual_plot():
    """Recompute one-step pseudo-residuals using frozen development parameters."""
    paths = {
        'features': ROOT / 'results/splines/daily_features.parquet',
        'hmm_spec': ROOT / 'results/hmm/frozen_spec.json',
        'msvar_spec': ROOT / 'results/msvar/frozen_spec.json',
    }
    hspec = json.loads(paths['hmm_spec'].read_text())
    mspec = json.loads(paths['msvar_spec'].read_text())
    assert hspec['transform'] == mspec['transform']
    assert sha256(paths['features']) == hspec['input']['features_sha256']
    assert sha256(paths['features']) == mspec['input']['features_sha256']
    features = pd.read_parquet(paths['features'])
    dev = features.loc[features['split'].eq('development')].copy()
    values = dev[hspec['feature_order']].to_numpy().copy()
    values[:, 0] = np.log(values[:, 0])
    scaling = hspec['transform']['standardization']
    values = (values - np.array(scaling['mean'])) / np.array(scaling['std'])
    hp = hspec['model']['parameters_standardized']
    mp = mspec['model']['parameters_standardized']
    hmm = HMMParams(**{key: np.array(hp[key]) for key in
                       ['start', 'transition', 'means', 'covariances']})
    msvar = MSVARParams(**{key: np.array(mp[key]) for key in
                           ['start', 'transition', 'intercepts', 'ar', 'covariances']})
    residuals = {'Gaussian HMM': hmm_residuals(values, hmm),
                 'MS-VAR': msvar_residuals(values, msvar)}
    # Check the reused routines against saved selected-lag diagnostics.
    for label, summary_path, candidate in [
        ('Gaussian HMM', 'results/hmm/k_checks_v1/pseudo_residuals.csv', 'K3_full'),
        ('MS-VAR', 'results/msvar/checks_v1/pseudo_residuals.csv', 'K3_msih'),
    ]:
        summary = pd.read_csv(ROOT / summary_path).set_index(['candidate_id', 'feature'])
        for j, feature in enumerate(hspec['feature_order']):
            for lag in [1, 5, 21]:
                expected = summary.loc[(candidate, feature), f'acf_lag{lag}']
                np.testing.assert_allclose(acf(residuals[label][:, j], lag), expected, atol=1e-10)
        paths[label + '_saved_diagnostics'] = ROOT / summary_path
    titles = ['Log ATM level', 'Downside skew', 'Curvature', 'Term slope']
    colors = {'Gaussian HMM': '#24638e', 'MS-VAR': '#c55a26'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(7, 2.8), sharex=True, sharey=True)
    lags = list(range(1, 31))
    records = {}
    for j, ax in enumerate(axes.flat):
        n = int(np.isfinite(residuals['MS-VAR'][:, j]).sum())
        band = 1.96 / np.sqrt(n)
        ax.axhspan(-band, band, color='#e4e4e4', zorder=0)
        ax.axhline(0, color='#777777', linewidth=.6)
        records[hspec['feature_order'][j]] = {}
        for label, r in residuals.items():
            curve = [acf(r[:, j], lag) for lag in lags]
            ax.plot(lags, curve, color=colors[label], linewidth=1.4, label=label)
            records[hspec['feature_order'][j]][label] = {
                'n_residuals': int(np.isfinite(r[:, j]).sum()),
                'acf_by_lag': dict(zip(map(str, lags), curve)),
            }
        ax.set(title=titles[j], xlim=(1, 30), ylim=(-.25, 1.0),
               xticks=[1, 5, 10, 20, 30], yticks=[-.2, 0, .5, 1])
        ax.grid(axis='y', alpha=.16, linewidth=.6)
    for ax in axes[-1]:
        ax.set_xlabel('Lag (trading dates)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Autocorrelation')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False,
               bbox_to_anchor=(.54, 1.015))
    fig.subplots_adjust(left=.085, right=.99, bottom=.15, top=.82, hspace=.65, wspace=.15)
    fig.savefig(OUT / 'residual_acf.pdf', metadata={'CreationDate': None})
    plt.close(fig)
    return {
        'sources': {str(p.relative_to(ROOT)): sha256(p) for p in paths.values()},
        'model_ids': {'Gaussian HMM': 'frozen K3_full (hmm_v2)', 'MS-VAR': 'frozen K3_msih (msvar_v1)'},
        'period': 'development, 2015-09 through 2023-12',
        'method': 'Existing model-specific predictive-CDF pseudo-residual routines; frozen parameters and scaling; original date sequence retained; no fitting.',
        'grey_band': 'Approximate iid +/-1.96/sqrt(2094) reference band, not a formal model adequacy test.',
        'diagnostics': records,
    }


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    provenance = {'surface_examples': surface_views(), 'residual_acf': residual_plot()}
    provenance['artifacts'] = {name: sha256(OUT / name) for name in
                               ['surface_examples.pdf', 'residual_acf.pdf']}
    (OUT / 'surface_acf_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print('Wrote surface_examples.pdf, residual_acf.pdf, and provenance.')


if __name__ == '__main__':
    main()
