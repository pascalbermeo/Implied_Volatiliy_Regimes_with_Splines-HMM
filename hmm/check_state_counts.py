"""Development-only checks for choosing the number of HMM states.

Implements steps 2-4 of the pragmatic procedure in Pohle et al. (2017,
JABES 22:270-293) for full-covariance candidates K = 1..5:

- criteria:        BIC and two ICL variants (classification-penalized BIC).
- pseudo-residuals: one-step forecast pseudo-residuals per feature, checked
                    for normality and serial correlation (Zucchini et al.).
- seed stability:  many EM restarts per K; how often the best optimum is
                    reached and whether alternative optima define the same
                    regimes.
- interpretation:  state means in feature units, durations, separation, and
                    how states of K+1 split states of K.

Everything uses development dates (2015-09 to 2023-12) only. The saved
candidate parameters come from an existing HMM run (fitted on development
only); the seed study refits on development only. No 2024 or 2025
observation is read into any computation.

    python hmm/check_state_counts.py --run-dir results/hmm/hmm_v2 \
        --output-dir results/hmm/k_checks_v1
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.special import logsumexp
from scipy.stats import norm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmm.fit_hmm import (
    FEATURE_COLUMNS,
    FEATURES_PATH,
    ROOT,
    TRAIN_SPLIT,
    expected_durations,
    init_label,
    initializations,
    load_features,
    load_models,
    order_states,
    prepare,
    sha256_file,
)
from hmm.gaussian_hmm import (
    INIT_STRATEGIES,
    baum_welch,
    emission_log_density,
    forward,
    backward,
    n_free_parameters,
    viterbi,
)
from hmm.state_matching import adjusted_rand, match_states

STATE_COUNTS = (1, 2, 3, 4, 5)
COVARIANCE = "full"
ACF_LAGS = (1, 5, 21)
LJUNG_BOX_LAGS = 10
SAME_OPTIMUM_TOL = 1.0  # log-likelihood units


# ---------------------------------------------------------------- criteria


def pairwise_log_posteriors(X, params):
    """Smoothed log P(s_t) and per-step log P(s_{t-1}=i, s_t=j | y), plus log-likelihood."""
    log_b = emission_log_density(X, params)
    log_alpha, log_c = forward(log_b, params)
    log_beta = backward(log_b, params, log_c)
    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        log_A = np.log(params.transition)
    log_xi = (
        log_alpha[:-1, :, None]
        + log_A[None]
        + (log_b[1:] + log_beta[1:])[:, None, :]
        - log_c[1:, None, None]
    )
    return log_gamma, log_xi, float(log_c.sum())


def path_entropy(log_gamma, log_xi):
    """Exact entropy H(S_1..S_T | y) of the posterior over state paths.

    Uses the chain rule H = H(S_1|y) + sum_t H(S_t | S_{t-1}, y), with
    conditional transition posteriors xi_t(i,j) / gamma_{t-1}(i).
    """
    gamma = np.exp(log_gamma)
    first = -np.sum(gamma[0] * np.where(gamma[0] > 0, log_gamma[0], 0.0))
    xi = np.exp(log_xi)
    with np.errstate(invalid="ignore"):  # -inf - -inf where xi is exactly zero
        log_cond = log_xi - log_gamma[:-1, :, None]
        rest = -np.sum(np.where(xi > 0, xi * log_cond, 0.0))
    return float(first + rest)


def viterbi_complete_loglik(X, params, path):
    """log p(y, s*) for the Viterbi path s*: the classification likelihood."""
    log_b = emission_log_density(X, params)
    with np.errstate(divide="ignore"):
        log_A = np.log(params.transition)
        log_start = np.log(params.start)
    total = log_start[path[0]] + log_b[0, path[0]]
    total += log_A[path[:-1], path[1:]].sum()
    total += log_b[np.arange(1, len(path)), path[1:]].sum()
    return float(total)


def criteria_row(K, X, params, n_obs):
    """BIC, ICL (Viterbi classification likelihood), ICL (BIC + 2 x path entropy)."""
    log_gamma, log_xi, ll = pairwise_log_posteriors(X, params)
    p = n_free_parameters(K, X.shape[1], COVARIANCE)
    path = viterbi(X, params)
    entropy = path_entropy(log_gamma, log_xi)
    gamma = np.exp(log_gamma)
    observed = ~np.isnan(X).any(axis=1)
    max_post = gamma[observed].max(axis=1)
    bic = -2 * ll + p * np.log(n_obs)
    return {
        "candidate_id": f"K{K}_{COVARIANCE}",
        "n_states": K,
        "n_parameters": p,
        "train_loglik": ll,
        "bic": bic,
        "path_entropy": entropy,
        "icl_entropy": bic + 2 * entropy,
        "icl_viterbi": -2 * viterbi_complete_loglik(X, params, path) + p * np.log(n_obs),
        "mean_max_posterior": float(max_post.mean()),
        "share_dates_max_posterior_below_0.9": float((max_post < 0.9).mean()),
    }


# -------------------------------------------------------- pseudo-residuals


def forecast_pseudo_residuals(X, params):
    """One-step forecast pseudo-residuals, one column per feature.

    r_tj = Phi^{-1}( sum_k P(s_t=k | y_1..y_{t-1}) Phi((y_tj - mu_kj) / sd_kj) ).
    Under a correct model each column is iid N(0, 1). Missing dates are NaN.
    """
    log_b = emission_log_density(X, params)
    log_alpha, _ = forward(log_b, params)
    alpha = np.exp(log_alpha)
    predicted = np.vstack([params.start, alpha[:-1] @ params.transition])
    sd = np.sqrt(np.stack([np.diag(c) for c in params.covariances]))  # (K, d)
    z = (X[:, None, :] - params.means[None]) / sd[None]  # (T, K, d)
    cdf = np.einsum("tk,tkd->td", predicted, norm.cdf(z))
    cdf = np.clip(cdf, 1e-12, 1 - 1e-12)
    return norm.ppf(cdf)


def acf(x, lag):
    """Sample autocorrelation at one lag, ignoring NaN pairs."""
    a, b = x[:-lag], x[lag:]
    keep = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(a[keep], b[keep])[0, 1])


def ljung_box(x, lags):
    """Ljung-Box Q statistic over the first `lags` autocorrelations."""
    n = int((~np.isnan(x)).sum())
    return float(n * (n + 2) * sum(acf(x, k) ** 2 / (n - k) for k in range(1, lags + 1)))


def residual_rows(K, residuals):
    """Normality and serial-correlation summaries for each feature."""
    rows = []
    for j, name in enumerate(FEATURE_COLUMNS):
        r = residuals[:, j]
        r_obs = r[~np.isnan(r)]
        centered = r_obs - r_obs.mean()
        skew = float(np.mean(centered**3) / np.std(r_obs) ** 3)
        kurt = float(np.mean(centered**4) / np.std(r_obs) ** 4 - 3)
        row = {
            "candidate_id": f"K{K}_{COVARIANCE}",
            "n_states": K,
            "feature": name,
            "mean": float(r_obs.mean()),
            "sd": float(r_obs.std(ddof=1)),
            "skew": skew,
            "excess_kurtosis": kurt,
            "jarque_bera": float(len(r_obs) / 6 * (skew**2 + kurt**2 / 4)),
            "share_abs_gt_3": float((np.abs(r_obs) > 3).mean()),
        }
        for lag in ACF_LAGS:
            row[f"acf_lag{lag}"] = acf(r, lag)
        row["acf_sq_lag1"] = acf(r**2, 1)
        row[f"ljung_box_q{LJUNG_BOX_LAGS}"] = ljung_box(r, LJUNG_BOX_LAGS)
        rows.append(row)
    return rows


# ----------------------------------------------------------- seed stability


def seed_study(K, X, n_seeds, max_iter, tol, init_strategies=("kmeans++",)):
    """Refit from many initializations; compare each optimum with the best one."""
    fits = []
    for strategy, seed in initializations(list(range(n_seeds)), list(init_strategies), K):
        params, history, converged = baum_welch(
            X, K, COVARIANCE, seed=seed, max_iter=max_iter, tol=tol, init_strategy=strategy
        )
        fits.append((float(history[-1]), (strategy, seed), order_states(params), bool(converged)))
    best_ll, best_init, best, _ = max(fits, key=lambda f: f[0])
    best_path = viterbi(X, best)

    rows = []
    for ll, (strategy, seed), params, converged in fits:
        path = viterbi(X, params)
        perm = match_states(best.means, params.means)
        mean_gap = np.abs(params.means[perm] - best.means).max()
        relabeled = np.argsort(perm)[path]  # map other labels onto best labels
        rows.append({
            "candidate_id": f"K{K}_{COVARIANCE}",
            "n_states": K,
            "strategy": strategy,
            "seed": seed,
            "converged": converged,
            "train_loglik": ll,
            "gap_to_best": best_ll - ll,
            "same_optimum": best_ll - ll < SAME_OPTIMUM_TOL,
            "max_abs_mean_diff_std_units": float(mean_gap),
            "viterbi_agreement_with_best": float((relabeled == best_path).mean()),
            "adjusted_rand_with_best": adjusted_rand(path, best_path),
        })
    return pd.DataFrame(rows), init_label(*best_init)


def summarize_seeds(seed_fits):
    """One row per K: optimum frequency and how different the alternatives are."""
    rows = []
    for cid, group in seed_fits.groupby("candidate_id", sort=False):
        others = group[~group["same_optimum"]]
        # distinct optima: cluster sorted log-likelihoods by the tolerance
        lls = np.sort(group["train_loglik"].to_numpy())[::-1]
        distinct = 1 + int((np.diff(lls) < -SAME_OPTIMUM_TOL).sum())
        rows.append({
            "candidate_id": cid,
            "n_states": int(group["n_states"].iloc[0]),
            "seeds": len(group),
            "share_reaching_best": float(group["same_optimum"].mean()),
            "distinct_optima": distinct,
            "loglik_spread": float(group["gap_to_best"].max()),
            "median_gap_other_optima": float(others["gap_to_best"].median()) if len(others) else 0.0,
            "min_ari_other_optima": float(others["adjusted_rand_with_best"].min()) if len(others) else 1.0,
            "median_ari_other_optima": float(others["adjusted_rand_with_best"].median()) if len(others) else 1.0,
            "min_viterbi_agreement": float(group["viterbi_agreement_with_best"].min()),
        })
        for strategy, part in group.groupby("strategy", sort=False):
            rows[-1][f"share_reaching_best_{strategy}"] = float(part["same_optimum"].mean())
    return pd.DataFrame(rows)


# ----------------------------------------------------------- interpretation


def state_profile_rows(K, X, params, scaler, log_atm):
    """Feature-unit means, durations, occupancy, and nearest-neighbour separation."""
    mean = np.array(scaler["mean"])
    std = np.array(scaler["std"])
    raw = params.means * std + mean
    if log_atm:
        raw[:, 0] = np.exp(raw[:, 0])
    path = viterbi(X, params)
    observed = ~np.isnan(X).any(axis=1)
    durations = expected_durations(np.diag(params.transition))
    runs = pd.Series(path).ne(pd.Series(path).shift()).cumsum()
    run_table = pd.DataFrame({"state": path, "run": runs}).groupby("run").agg(state=("state", "first"), length=("state", "size"))

    rows = []
    for k in range(K):
        separation = np.inf
        for other in range(K):
            if other == k:
                continue
            pooled = (params.covariances[k] + params.covariances[other]) / 2
            diff = params.means[k] - params.means[other]
            separation = min(separation, float(np.sqrt(diff @ np.linalg.solve(pooled, diff))))
        lengths = run_table.loc[run_table["state"] == k, "length"]
        row = {"candidate_id": f"K{K}_{COVARIANCE}", "n_states": K, "state": k}
        row.update(dict(zip(FEATURE_COLUMNS, raw[k])))
        row.update({
            "expected_duration_days": float(durations[k]),
            "viterbi_share": float((path[observed] == k).mean()),
            "episodes": int(len(lengths)),
            "median_episode_days": float(lengths.median()) if len(lengths) else np.nan,
            "min_mahalanobis_to_other_state": separation if K > 1 else np.nan,
        })
        rows.append(row)
    return rows


def nesting_table(X, models):
    """Share of each K+1 state's dates that came from each K state (Viterbi)."""
    rows = []
    for K in STATE_COUNTS[1:-1]:
        small = viterbi(X, models[K])
        large = viterbi(X, models[K + 1])
        table = pd.crosstab(large, small, normalize="index")
        for state_large, shares in table.iterrows():
            rows.append({
                "from_K": K,
                "to_K": K + 1,
                "state_in_K_plus_1": int(state_large),
                "main_parent_state_in_K": int(shares.idxmax()),
                "share_from_main_parent": float(shares.max()),
                "n_dates": int((large == state_large).sum()),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures


def plot_residual_diagnostics(residuals_by_K, path):
    """QQ plots (rows: K, columns: features) and residual ACF by lag."""
    Ks = sorted(residuals_by_K)
    fig, axes = plt.subplots(len(Ks), len(FEATURE_COLUMNS), figsize=(13, 2.6 * len(Ks)), squeeze=False)
    for i, K in enumerate(Ks):
        for j, name in enumerate(FEATURE_COLUMNS):
            ax = axes[i, j]
            r = residuals_by_K[K][:, j]
            r = np.sort(r[~np.isnan(r)])
            q = norm.ppf((np.arange(1, len(r) + 1) - 0.5) / len(r))
            ax.plot(q, r, ".", ms=2, color="#3b6ea5")
            ax.plot([-4, 4], [-4, 4], color="#999999", lw=0.8)
            ax.set_xlim(-4, 4)
            ax.set_ylim(-6, 6)
            if i == 0:
                ax.set_title(name, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"K = {K}\nsample quantile", fontsize=9)
            if i == len(Ks) - 1:
                ax.set_xlabel("normal quantile", fontsize=9)
    fig.suptitle("One-step forecast pseudo-residuals, development 2015-09 to 2023-12", fontsize=11)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_acf(residuals_by_K, path, max_lag=30):
    """Autocorrelation of pseudo-residuals for each feature, one line per K."""
    fig, axes = plt.subplots(1, len(FEATURE_COLUMNS), figsize=(13, 3.2), sharey=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(residuals_by_K)))
    for j, name in enumerate(FEATURE_COLUMNS):
        ax = axes[j]
        for color, K in zip(colors, sorted(residuals_by_K)):
            r = residuals_by_K[K][:, j]
            values = [acf(r, lag) for lag in range(1, max_lag + 1)]
            ax.plot(range(1, max_lag + 1), values, color=color, lw=1.4, label=f"K = {K}")
        n = int((~np.isnan(residuals_by_K[1][:, j])).sum())
        band = 1.96 / np.sqrt(n)
        ax.axhspan(-band, band, color="#dddddd")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("lag (trading days)", fontsize=9)
    axes[0].set_ylabel("autocorrelation")
    axes[-1].legend(fontsize=8, frameon=False)
    fig.suptitle("Serial correlation left in pseudo-residuals (grey: iid 95% band)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


# -------------------------------------------------------------------- main


def run(run_dir, output_dir, n_seeds, max_iter, tol, init_strategies=None):
    run_dir = Path(run_dir)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty; choose a new --output-dir.")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_run = json.loads((run_dir / "run.json").read_text())
    if init_strategies is None:
        init_strategies = source_run["training"].get("init_strategies", ["kmeans++"])
    log_atm = bool(source_run["transform"]["log_atm_level"])
    frame = load_features(FEATURES_PATH)
    if sha256_file(FEATURES_PATH) != source_run["input"]["features_sha256"]:
        raise ValueError("Feature table differs from the one used by the HMM run.")
    X_all, scaler = prepare(frame, log_atm=log_atm)
    dev = frame["split"].eq(TRAIN_SPLIT).to_numpy()
    X = X_all[dev]  # development only from here on
    n_obs = int((~np.isnan(X).any(axis=1)).sum())

    saved = load_models(run_dir / "models.npz")
    models = {K: saved[f"K{K}_{COVARIANCE}"] for K in STATE_COUNTS}

    criteria = pd.DataFrame([criteria_row(K, X, models[K], n_obs) for K in STATE_COUNTS])
    for column in ["bic", "icl_entropy", "icl_viterbi"]:
        criteria[f"{column}_change_vs_previous_K"] = criteria[column].diff()
    criteria.to_csv(output_dir / "criteria.csv", index=False)

    residuals_by_K = {K: forecast_pseudo_residuals(X, models[K]) for K in STATE_COUNTS}
    residual_summary = pd.DataFrame([row for K in STATE_COUNTS for row in residual_rows(K, residuals_by_K[K])])
    residual_summary.to_csv(output_dir / "pseudo_residuals.csv", index=False)
    plot_residual_diagnostics({K: residuals_by_K[K] for K in (2, 3, 4, 5)}, output_dir / "pseudo_residual_qq")
    plot_acf(residuals_by_K, output_dir / "pseudo_residual_acf")

    profiles = pd.DataFrame([
        row for K in STATE_COUNTS for row in state_profile_rows(K, X, models[K], scaler, log_atm)
    ])
    profiles.to_csv(output_dir / "state_profiles.csv", index=False)
    nesting_table(X, models).to_csv(output_dir / "nesting.csv", index=False)

    seed_frames = []
    best_seeds = {}
    for K in STATE_COUNTS[1:]:
        fits, best_seeds[K] = seed_study(K, X, n_seeds, max_iter, tol, init_strategies)
        seed_frames.append(fits)
        print(f"K{K}: {len(fits)} fits done; best init {best_seeds[K]}")
    seed_fits = pd.concat(seed_frames, ignore_index=True)
    seed_fits.to_csv(output_dir / "seed_fits.csv", index=False)
    seed_summary = summarize_seeds(seed_fits)
    seed_summary["saved_model_loglik"] = [
        criteria.set_index("n_states").loc[K, "train_loglik"] for K in seed_summary["n_states"]
    ]
    seed_summary["best_seed_loglik"] = seed_fits.groupby("n_states")["train_loglik"].max().to_numpy()
    seed_summary.to_csv(output_dir / "seed_stability.csv", index=False)

    (output_dir / "run.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Development-only checks for the number of states (Pohle et al. 2017, steps 2-4).",
        "source_hmm_run": str(run_dir.relative_to(ROOT)) if run_dir.is_absolute() else str(run_dir),
        "source_hmm_run_id": source_run["run_id"],
        "features_sha256": source_run["input"]["features_sha256"],
        "data_used": "development split only (2015-09 to 2023-12); no 2024 or 2025 observations",
        "n_development_observations": n_obs,
        "covariance_type": COVARIANCE,
        "state_counts": list(STATE_COUNTS),
        "log_atm_level": log_atm,
        "standardization": scaler,
        "seed_study": {"seeds_per_random_strategy": n_seeds, "init_strategies": list(init_strategies),
                       "best_init_per_K": best_seeds, "max_iter": max_iter, "tol": tol,
                       "same_optimum_tolerance_loglik": SAME_OPTIMUM_TOL},
        "definitions": {
            "icl_viterbi": "-2 log p(y, s*) + p log n with s* the Viterbi path",
            "icl_entropy": "BIC + 2 H(S | y), exact posterior path entropy",
            "pseudo_residual": "Phi^-1 of the one-step predictive marginal CDF of each feature",
        },
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }, indent=2) + "\n")
    print(f"Outputs in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default=str(ROOT / "results/hmm/hmm_v2"))
    parser.add_argument("--output-dir", default=str(ROOT / "results/hmm/k_checks_v1"))
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--init-strategies", nargs="+", default=None, choices=list(INIT_STRATEGIES),
                        help="initializations for the restart study (default: those of --run-dir)")
    args = parser.parse_args()
    run(args.run_dir, args.output_dir, args.seeds, args.max_iter, args.tol, args.init_strategies)


if __name__ == "__main__":
    main()
