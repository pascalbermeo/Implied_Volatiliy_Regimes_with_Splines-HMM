"""Render the report's 2025 evaluation figures from saved model outputs.

Run from any directory with the repository's Python environment. This script
does not fit models or change the saved results. The plotted HMM is the primary
K=3 development-plus-validation refit; the MS-VAR uses development parameters.
"""

from pathlib import Path
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPORT = Path(__file__).resolve().parents[1]
ROOT = REPORT.parent
FIGURES = REPORT / "figures"
COLORS = ["#276585", "#BC8B2D", "#B44948"]
SOURCES = {
    "daily_scores": "results/evaluation/comparison/eval_v1/daily_scores_2025.csv",
    "msvar_states": "results/evaluation/msvar/eval_v1/dated_regimes.parquet",
    "hmm_rv": "results/evaluation/gaussian_hmm/eval_v1/forward_rv_by_state.csv",
    "msvar_rv": "results/evaluation/msvar/eval_v1/forward_rv_by_state.csv",
}


def style_axes(axis):
    """Use light guides and omit borders that do not encode information."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(length=3)


def score_series(scores, family, model, parameter_set):
    selected = scores.loc[
        scores["family"].eq(family)
        & scores["model"].eq(model)
        & scores["parameter_set"].eq(parameter_set)
    ]
    return selected.set_index("date")["predictive_loglik"].sort_index()


def plot_scores_and_probabilities(scores, states):
    """Pair scores by date and display the frozen MS-VAR's April filtering."""
    msvar = score_series(scores, "MS-VAR", "MS-VAR K3", "no_refit")
    comparators = {
        "Gaussian HMM K=3 (refit)": score_series(
            scores, "Gaussian HMM", "HMM K3", "refit_dev_val"
        ),
        "VAR(1) (no refit)": score_series(scores, "MS-VAR", "VAR(1)", "no_refit"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), layout="constrained")
    summaries = {}
    for (label, comparator), color in zip(comparators.items(), COLORS[:2]):
        if not msvar.index.equals(comparator.index) or len(msvar) != 165:
            raise ValueError("The comparison must contain the same 165 evaluation dates.")
        differences = msvar - comparator
        axes[0].plot(differences.index, differences.cumsum(), label=label, color=color, lw=1.6)
        summaries[label] = {
            "n_dates": len(differences),
            "mean_daily_difference": float(differences.mean()),
            "cumulative_difference": float(differences.sum()),
            "msvar_winning_dates": int(differences.gt(0).sum()),
        }
    axes[0].axhline(0, color="#666666", lw=0.6)
    axes[0].set_title("(a) MS-VAR predictive-score advantage", loc="left", fontsize=9)
    axes[0].set_ylabel("Cumulative log-density difference")
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7]))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0].set_xlabel("2025 evaluation dates")
    axes[0].legend(frameon=False, fontsize=7.3, loc="upper left")

    april = states.loc[
        states["candidate_id"].eq("K3_msih")
        & states["parameter_set"].eq("no_refit")
        & states["date"].between("2025-04-01", "2025-04-30")
    ].sort_values("date")
    if april["date"].duplicated().any():
        raise ValueError("Repeated dates in the MS-VAR April filter.")
    probability_columns = [f"filtered_p{state}" for state in range(3)]
    if not np.allclose(april[probability_columns].sum(axis=1), 1):
        raise ValueError("Filtered probabilities do not sum to one.")
    for state, (name, color) in enumerate(zip(["Calm", "Turbulent", "Crisis"], COLORS)):
        axes[1].plot(april["date"], april[f"filtered_p{state}"], color=color, label=name, lw=1.5)
    crisis = april.loc[april["filtered_state"].eq(2)]
    axes[1].scatter(crisis["date"], crisis["filtered_p2"], s=17, color=COLORS[2], zorder=3)
    axes[1].set_title("(b) MS-VAR filtered probabilities", loc="left", fontsize=9)
    axes[1].set_ylabel("Probability")
    axes[1].set_ylim(-0.025, 1.15)
    axes[1].set_yticks([0, 0.5, 1])
    axes[1].xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 10, 20, 30]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d"))
    axes[1].set_xlim(pd.Timestamp("2025-04-01"), pd.Timestamp("2025-04-30"))
    axes[1].set_xlabel("April 2025")
    axes[1].legend(frameon=False, fontsize=7.3, loc="upper center", ncol=3,
                   columnspacing=0.8, handlelength=1.6)
    for axis in axes:
        style_axes(axis)
    fig.savefig(FIGURES / "evaluation_scores.pdf")
    plt.close(fig)
    return {
        "paired_scores": summaries,
        "april_crisis_dates": crisis["date"].dt.strftime("%Y-%m-%d").tolist(),
        "probabilities": "Filtered, MS-VAR K3_msih, development parameters (no_refit)",
    }


def plot_forward_rv(hmm_rv, msvar_rv):
    """Compare state means with the saved trading-grid HAC standard errors."""
    hmm = hmm_rv.loc[
        hmm_rv["model"].eq("K3_full")
        & hmm_rv["parameter_set"].eq("refit_dev_val")
        & hmm_rv["period"].eq("evaluation")
    ].sort_values("state")
    msvar = msvar_rv.loc[
        msvar_rv["parameter_set"].eq("no_refit")
        & msvar_rv["period"].eq("evaluation")
    ].sort_values("state")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.50), sharey=True, layout="constrained")
    panels = [
        (hmm, "mean", "newey_west_se", "n_dates", "Gaussian HMM K=3 (refit)",
         ["Calm", "Elevated", "Stressed"]),
        (msvar, "mean_forward_rv", "hac_se", "n_dates_with_full_window",
         "MS-VAR K=3 (no refit)", ["Calm", "Turbulent", "Crisis"]),
    ]
    summaries = {}
    for axis, (table, mean_col, se_col, count_col, title, names) in zip(axes, panels):
        if len(table) != 3 or table[count_col].sum() != 144:
            raise ValueError("Expected three states and 144 complete 2025 forward windows.")
        means = table[mean_col].to_numpy() * 100
        errors = table[se_col].to_numpy() * 100 * 1.96
        counts = table[count_col].to_numpy(dtype=int)
        for state, color in enumerate(COLORS):
            axis.errorbar(state, means[state], yerr=errors[state], color=color,
                          fmt="o", markersize=5.5, capsize=4, elinewidth=1.5)
            axis.annotate(f"{means[state]:.1f}%", (state, means[state]),
                          xytext=(8, 0), textcoords="offset points", va="center", fontsize=8)
        axis.set_xticks(range(3), [f"{name}\n(n={count})" for name, count in zip(names, counts)])
        axis.set_title(title, loc="left", fontsize=9)
        axis.set_xlim(-0.45, 2.75)
        axis.set_ylim(0, 40)
        axis.set_yticks([0, 10, 20, 30, 40])
        style_axes(axis)
        summaries[title] = [
            {"state": int(state), "name": name, "mean_percent": float(mean),
             "newey_west_se_percent": float(se), "n_dates": int(count)}
            for state, name, mean, se, count in zip(
                table["state"], names, means, table[se_col].to_numpy() * 100, counts
            )
        ]
    axes[0].set_ylabel("Annualized forward 21-day RV (%)")
    fig.savefig(FIGURES / "forward_rv_2025.pdf")
    plt.close(fig)
    return summaries


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    scores = pd.read_csv(ROOT / SOURCES["daily_scores"], parse_dates=["date"])
    states = pd.read_parquet(ROOT / SOURCES["msvar_states"])
    states["date"] = pd.to_datetime(states["date"])
    hmm_rv = pd.read_csv(ROOT / SOURCES["hmm_rv"])
    msvar_rv = pd.read_csv(ROOT / SOURCES["msvar_rv"])
    provenance = {
        "input_commit": "f723064ce2c25890153a5ed51e63a38f68de2922",
        "inputs": {
            name: {"path": path, "sha256": hashlib.sha256((ROOT / path).read_bytes()).hexdigest()}
            for name, path in SOURCES.items()
        },
        "evaluation_scores": plot_scores_and_probabilities(scores, states),
        "forward_rv_2025": plot_forward_rv(hmm_rv, msvar_rv),
        "forward_rv_method": "sqrt(252) times sample SD of returns t+1 through t+21; complete windows only",
        "interval_method": "Saved state-mean estimate +/- 1.96 Newey-West SE, Bartlett lag 21 on the trading-date grid",
        "interpretation": "The six MS-VAR crisis dates belong to one episode and their forward windows overlap; the intervals do not establish independent replication or causality.",
        "models_refitted": False,
    }
    (FIGURES / "evaluation_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
