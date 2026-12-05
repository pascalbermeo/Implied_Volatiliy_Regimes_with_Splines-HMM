"""Figures for the MS-VAR evaluation (written under <run>/figures/ as PNG and PDF).

- regime_timeline: ATM IV over the window, shaded by the primary K3's Viterbi
  regime (retrospective), with filtered probabilities below (real time);
- target_filtered_probabilities: filtered regime probabilities in the target split;
- forward_rv_by_state: mean forward 21-day realized volatility by filtered
  state, with HAC 95% intervals;
- cumulative_loglik_difference: running sum of daily K3 - VAR(1) predictive
  log-likelihood in the target split, per parameter set.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.msvar.evaluate_msvar import FOCAL, PARAMETER_SETS, PRIMARY, REFERENCE

COLORS = {"calm": "#4c78a8", "turbulent": "#f58518", "crisis": "#e45756"}


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def regime_timeline(inputs, dated, path):
    names = inputs.spec["model"]["state_names"]
    part = dated[dated["candidate_id"].eq(FOCAL) & dated["parameter_set"].eq(PRIMARY)] \
        .merge(inputs.frame[["date", "atm_level"]], on="date")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(13, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    top.plot(part["date"], part["atm_level"] * 100, color="black", lw=0.7)
    for k, name in enumerate(names):
        mask = part["viterbi_state"].eq(k).to_numpy()
        top.fill_between(part["date"], 0, 1, where=mask, color=COLORS.get(name, "grey"), alpha=0.25,
                         transform=top.get_xaxis_transform(), label=f"{name} (Viterbi, retrospective)")
    top.set_ylabel("30-day ATM IV (%)")
    top.legend(loc="upper left", fontsize=8, frameon=False)
    probs = np.column_stack([part[f"filtered_p{k}"] for k in range(len(names))]).T
    bottom.stackplot(part["date"], probs, colors=[COLORS.get(n, "grey") for n in names], alpha=0.8)
    bottom.set_ylabel("filtered P (real time)")
    bottom.set_ylim(0, 1)
    split_start = part.loc[part["split"].eq(inputs.target_split), "date"].min()
    for ax in (top, bottom):
        ax.axvline(split_start, color="grey", ls="--", lw=0.8)
    fig.suptitle(f"MS-VAR K3 regimes, window to end of {inputs.target_split}", fontsize=11)
    _save(fig, path)


def target_probabilities(inputs, dated, path):
    names = inputs.spec["model"]["state_names"]
    part = dated[dated["candidate_id"].eq(FOCAL) & dated["parameter_set"].eq(PRIMARY)
                 & dated["split"].eq(inputs.target_split)]
    fig, ax = plt.subplots(figsize=(11, 3))
    probs = np.column_stack([part[f"filtered_p{k}"] for k in range(len(names))]).T
    ax.stackplot(part["date"], probs, colors=[COLORS.get(n, "grey") for n in names], labels=names, alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_ylabel("filtered probability")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    ax.set_title(f"Filtered regime probabilities, {inputs.target_split} (primary parameters)", fontsize=10)
    _save(fig, path)


def forward_rv(table, path):
    part = table[table["parameter_set"].eq(PRIMARY)]
    periods = list(part["period"].unique())
    fig, axes = plt.subplots(1, len(periods), figsize=(5 * len(periods), 3.5), squeeze=False)
    for ax, period in zip(axes[0], periods):
        sub = part[part["period"].eq(period)]
        x = np.arange(len(sub))
        ax.bar(x, sub["mean_forward_rv"] * 100, yerr=1.96 * sub["hac_se"] * 100,
               color=[COLORS.get(n, "grey") for n in sub["state_name"]], capsize=4)
        ax.set_xticks(x, sub["state_name"])
        ax.set_ylabel("forward 21-day RV (%)")
        ax.set_title(f"{period} (filtered state at t)", fontsize=10)
    _save(fig, path)


def cumulative_difference(inputs, dated, path):
    rows = dated[dated["split"].eq(inputs.target_split) & dated["emission"]]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for label in PARAMETER_SETS:
        a = rows[rows["candidate_id"].eq(FOCAL) & rows["parameter_set"].eq(label)].set_index("date")
        b = rows[rows["candidate_id"].eq(REFERENCE) & rows["parameter_set"].eq(label)].set_index("date")
        diff = (a["predictive_loglik"] - b["predictive_loglik"]).cumsum()
        ax.plot(diff.index, diff.to_numpy(), label=label, lw=1.6 if label == PRIMARY else 1)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("cumulative log-lik difference")
    ax.set_title(f"MS-VAR K3 minus VAR(1), {inputs.target_split}", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    _save(fig, path)


def plot_run(inputs, tables, figure_dir: Path):
    figure_dir = Path(figure_dir)
    regime_timeline(inputs, tables["dated"], figure_dir / "regime_timeline")
    target_probabilities(inputs, tables["dated"], figure_dir / "target_filtered_probabilities")
    forward_rv(tables["forward_rv_by_state"], figure_dir / "forward_rv_by_state")
    cumulative_difference(inputs, tables["dated"], figure_dir / "cumulative_loglik_difference")
