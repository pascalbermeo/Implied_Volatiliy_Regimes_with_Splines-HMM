"""Development checks for the MSIH-VAR(1) candidates (Phase 3).

Reads a run from msvar/run_msvar.py and writes, using development dates only:
- criteria.csv: log-likelihood, AIC/BIC, posterior certainty, spectral radius;
- pseudo_residuals.csv plus QQ and ACF figures: one-step forecast
  pseudo-residuals per feature, from the mixture predictive distribution
  sum_k P(s_t=k | y_<t) N(c_k + A y_{t-1}, Sigma_k). Lag-1 autocorrelation is
  the protocol's diagnostic, compared with the Gaussian HMM's 0.86-0.94;
- optima.csv: distinct optima and the share of starts reaching the best, by strategy;
- profiles.csv: per regime, long-run level, shock volatility, durations, plus
  development returns and realized volatility on its Viterbi days;
- episodes.csv and nesting.csv: Viterbi episodes, and how K + 1 regimes split K regimes.

    python msvar/check_states.py --run-dir results/msvar/msvar_v1 --output-dir results/msvar/checks_v1
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmm.check_state_counts import acf, ljung_box, plot_acf, plot_residual_diagnostics
from hmm.fit_hmm import FEATURE_COLUMNS, ROOT
from msvar.model import emission_rows, load_models, posteriors, predicted_probabilities, viterbi
from msvar.run_msvar import TRAIN_SPLIT, load_inputs

SAME_OPTIMUM_TOL = 1.0


def forecast_pseudo_residuals(X, params):
    """Phi^-1 of each feature's one-step predictive CDF; NaN where no emission."""
    valid = emission_rows(X)
    out = np.full(X.shape, np.nan)
    idx = np.flatnonzero(valid)
    pred = predicted_probabilities(X, params)[idx]  # (n, K)
    lag = X[idx - 1]
    sd = np.sqrt(np.stack([np.diag(c) for c in params.covariances]))  # (K, d)
    means = params.intercepts[None] + (lag @ params.ar.T)[:, None, :]  # (n, K, d)
    z = (X[idx][:, None, :] - means) / sd[None]
    cdf = np.clip(np.einsum("nk,nkd->nd", pred, norm.cdf(z)), 1e-12, 1 - 1e-12)
    out[idx] = norm.ppf(cdf)
    return out


def residual_rows(cid, K, residuals):
    rows = []
    for j, name in enumerate(FEATURE_COLUMNS):
        r = residuals[:, j]
        obs = r[~np.isnan(r)]
        c = obs - obs.mean()
        skew = float(np.mean(c**3) / obs.std() ** 3)
        kurt = float(np.mean(c**4) / obs.std() ** 4 - 3)
        rows.append({
            "candidate_id": cid, "n_states": K, "feature": name,
            "mean": float(obs.mean()), "sd": float(obs.std(ddof=1)), "skew": skew, "excess_kurtosis": kurt,
            "share_abs_gt_3": float((np.abs(obs) > 3).mean()),
            "acf_lag1": acf(r, 1), "acf_lag5": acf(r, 5), "acf_lag21": acf(r, 21),
            "acf_sq_lag1": acf(r**2, 1), "ljung_box_q10": ljung_box(r, 10),
        })
    return rows


def optima_rows(fits):
    rows = []
    for cid, group in fits.groupby("candidate_id", sort=False):
        best = group["loglik"].max()
        lls = np.sort(group["loglik"].to_numpy())[::-1]
        row = {"candidate_id": cid, "inits": len(group),
               "distinct_optima": 1 + int((np.diff(lls) < -SAME_OPTIMUM_TOL).sum()),
               "share_reaching_best": float((best - group["loglik"] < SAME_OPTIMUM_TOL).mean()),
               "loglik_spread": float(best - group["loglik"].min())}
        strategy = group["init"].str.split(":").str[0]
        for s, part in group.groupby(strategy):
            row[f"share_reaching_best_{s}"] = float((best - part["loglik"] < SAME_OPTIMUM_TOL).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def run(run_dir, output_dir):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty; choose a new --output-dir.")
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, X, scaler = load_inputs()
    dev = frame["split"].eq(TRAIN_SPLIT).to_numpy()
    X_dev, dates = X[dev], frame.loc[dev, "date"].reset_index(drop=True)
    models = load_models(run_dir / "models.npz")
    order = sorted(models, key=lambda c: models[c].n_states)
    candidates = pd.read_csv(run_dir / "candidates.csv").set_index("candidate_id")

    underlying = pd.read_parquet(ROOT / "data/processed/underlying_daily.parquet")
    underlying = underlying.loc[underlying["date"] <= dates.max(), ["date", "log_return", "realized_volatility_21d"]]
    features = frame.loc[dev, ["date", *FEATURE_COLUMNS]].reset_index(drop=True)

    criteria, residual_summary, residuals_by_K, episode_rows, profile_rows, paths = [], [], {}, [], [], {}
    for cid in order:
        p = models[cid]
        K = p.n_states
        gamma, _, ll = posteriors(X_dev, p)
        valid = emission_rows(X_dev)
        criteria.append({"candidate_id": cid, "n_states": K, "train_loglik": ll,
                         "aic": candidates.loc[cid, "aic"], "bic": candidates.loc[cid, "bic"],
                         "mean_max_posterior": float(gamma[valid].max(axis=1).mean()),
                         "spectral_radius_A": candidates.loc[cid, "spectral_radius_A"]})
        residuals_by_K[K] = forecast_pseudo_residuals(X_dev, p)
        residual_summary.extend(residual_rows(cid, K, residuals_by_K[K]))
        path = viterbi(X_dev, p)
        paths[K] = path
        d = features.assign(state=path).merge(underlying, on="date", how="left")
        g = d.groupby("state")
        for k in range(K):
            part = d[d.state == k]
            profile_rows.append({
                "candidate_id": cid, "state": k, "share_dev": float((path == k).mean()),
                **{f"mean_{c}": float(part[c].mean()) for c in FEATURE_COLUMNS},
                "realized_vol_21d": float(part["realized_volatility_21d"].mean()),
                "return_ann_pct": float(part["log_return"].mean() * 252 * 100),
                "return_vol_ann_pct": float(part["log_return"].std() * np.sqrt(252) * 100),
                "worst_day_pct": float(part["log_return"].min() * 100),
            })
        runs = d.assign(run=d.state.ne(d.state.shift()).cumsum()).groupby("run").agg(
            state=("state", "first"), start=("date", "first"), end=("date", "last"), days=("state", "size"),
            atm=("atm_level", "mean"))
        episode_rows.append(runs.assign(candidate_id=cid))

    pd.DataFrame(criteria).to_csv(output_dir / "criteria.csv", index=False)
    pd.DataFrame(residual_summary).to_csv(output_dir / "pseudo_residuals.csv", index=False)
    optima_rows(pd.read_csv(run_dir / "fits.csv")).to_csv(output_dir / "optima.csv", index=False)
    state_profiles = pd.read_csv(run_dir / "state_profiles.csv")
    pd.DataFrame(profile_rows).merge(state_profiles, on=["candidate_id", "state"]).to_csv(output_dir / "profiles.csv", index=False)
    pd.concat(episode_rows, ignore_index=True).to_csv(output_dir / "episodes.csv", index=False)
    nest = []
    Ks = sorted(paths)
    for a, b in zip(Ks[:-1], Ks[1:]):
        if a == 1:
            continue
        table = pd.crosstab(paths[b], paths[a], normalize="index")
        for s, shares in table.iterrows():
            nest.append({"from_K": a, "to_K": b, "state_in_K_plus_1": int(s), "main_parent": int(shares.idxmax()),
                         "share_from_main_parent": float(shares.max()), "n_dates": int((paths[b] == s).sum())})
    pd.DataFrame(nest).to_csv(output_dir / "nesting.csv", index=False)
    plot_residual_diagnostics({K: residuals_by_K[K] for K in Ks if K > 1}, output_dir / "pseudo_residual_qq")
    plot_acf(residuals_by_K, output_dir / "pseudo_residual_acf")
    (output_dir / "run.json").write_text(json.dumps({
        "source_run": str(run_dir.resolve().relative_to(ROOT)) if run_dir.resolve().is_relative_to(ROOT) else str(run_dir),
        "data_used": "development split only (2015-09 to 2023-12)",
        "pseudo_residual": "Phi^-1 of the one-step mixture predictive CDF per feature",
    }, indent=2) + "\n")
    print(f"Outputs in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default=str(ROOT / "results/msvar/msvar_v1"))
    parser.add_argument("--output-dir", default=str(ROOT / "results/msvar/checks_v1"))
    args = parser.parse_args()
    run(args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()
