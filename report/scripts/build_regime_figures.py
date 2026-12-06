"""Draw report regime summaries from saved labels and features, without fitting.

Run from any working directory with the repository's Python requirements.
All outputs stay in report/figures; source model artifacts are read-only.
"""

from pathlib import Path
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "report" / "figures"
FEATURES = ["atm_level", "downside_skew", "curvature", "term_structure"]
COLORS = ["#3978A5", "#D3A23C", "#B74F4A"]
MODEL_FILES = {
    "Gaussian HMM": (
        "results/evaluation/gaussian_hmm/eval_v1/dated_regimes.parquet",
        "K3_full",
        ["Calm", "Elevated", "Stressed"],
    ),
    "MS-VAR": (
        "results/evaluation/msvar/eval_v1/dated_regimes.parquet",
        "K3_msih",
        ["Calm", "Turbulent", "Crisis"],
    ),
}


def load_inputs():
    """Join each saved no-refit path to the same dated surface features."""
    feature_path = ROOT / "results/splines/daily_features.parquet"
    features = pd.read_parquet(feature_path).sort_values("date")
    frames = {}
    provenance = {
        "parameter_set": "no_refit (development-fitted parameters)",
        "inference": "saved full-study retrospective Viterbi labels",
        "profile_sample": "development dates with all four features observed",
        "profile_statistic": "arithmetic mean in original feature units",
        "timeline_sample": "September 2015-August 2025, descriptive",
        "source_sha256": {},
        "profiles": {},
    }
    inputs = [feature_path]
    for model, (relative_path, candidate, names) in MODEL_FILES.items():
        path = ROOT / relative_path
        regimes = pd.read_parquet(path).rename(columns={"model": "candidate_id"})
        selected = regimes.loc[
            (regimes["candidate_id"] == candidate)
            & (regimes["parameter_set"] == "no_refit"),
            ["date", "viterbi_state"],
        ]
        joined = features.merge(selected, on="date", validate="one_to_one")
        if len(joined) != len(features):
            raise ValueError(f"Incomplete date alignment for {model}")
        joined = joined.sort_values("date").reset_index(drop=True)
        frames[model] = joined
        valid = joined[FEATURES].notna().all(axis=1)
        development = joined.loc[(joined["split"] == "development") & valid]
        profiles = []
        for state, name in enumerate(names):
            sample = development.loc[development["viterbi_state"] == state]
            profiles.append({
                "state": state,
                "name": name,
                "n": len(sample),
                "mean_features": sample[FEATURES].mean().to_dict(),
            })
        provenance["profiles"][model] = {
            "candidate": candidate,
            "valid_development_dates": len(development),
            "states": profiles,
        }
        inputs.append(path)
    for path in inputs:
        provenance["source_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return frames, provenance


def draw_timeline(frames):
    """Align model-specific state bands beneath the same observed ATM series."""
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 2.85), sharex=True, sharey=True)
    for ax, (model, frame) in zip(axes, frames.items()):
        dates = pd.to_datetime(frame["date"])
        date_numbers = mdates.date2num(dates)
        # Midpoints give each trading date its own interval without losing weekends.
        midpoints = (date_numbers[:-1] + date_numbers[1:]) / 2
        edges = np.r_[date_numbers[0] - 0.5, midpoints, date_numbers[-1] + 0.5]
        states = frame["viterbi_state"].to_numpy(dtype=int)
        starts = np.r_[0, np.flatnonzero(states[1:] != states[:-1]) + 1]
        stops = np.r_[starts[1:], len(states)]
        for start, stop in zip(starts, stops):
            ax.axvspan(edges[start], edges[stop], color=COLORS[states[start]], alpha=0.25, lw=0)
        ax.plot(dates, 100 * frame["atm_level"], color="#26313B", lw=0.65)
        ax.set_ylim(0, 80)
        ax.set_yticks([0, 40, 80])
        ax.set_ylabel("ATM IV (%)")
        ax.set_title(model, loc="left", fontweight="bold", pad=4)
        for boundary in ["2024-01-01", "2025-01-01"]:
            ax.axvline(pd.Timestamp(boundary), color="#666666", ls=":", lw=0.7)
        handles = [Patch(facecolor=color, alpha=0.45, label=name)
                   for color, name in zip(COLORS, MODEL_FILES[model][2])]
        ax.legend(handles=handles, loc="upper right", frameon=False, ncol=3,
                  columnspacing=0.9, handlelength=1.1, borderaxespad=0.2)
        ax.grid(axis="y", color="#E3E3E3", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(pd.Timestamp("2015-09-01"), pd.Timestamp("2025-08-29"))
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.12, top=0.92, hspace=0.5)
    fig.savefig(OUTPUT / "regime_timeline.pdf")
    plt.close(fig)


def draw_profiles(provenance):
    """Use common axes by feature and model-specific labels for empirical means."""
    titles = ["ATM IV (%)", "Downside skew (IV / x)",
              r"Curvature (IV / $x^2$)", "Term slope (IV / year)"]
    limits = [(0, 50), (0, 1.4), (-5, 15), (-0.58, 0.16)]
    ticks = [[0, 25, 50], [0, 0.7, 1.4], [0, 7, 14], [-0.4, -0.2, 0]]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.15))
    for row, (model, profile) in enumerate(provenance["profiles"].items()):
        states = profile["states"]
        for col, feature in enumerate(FEATURES):
            ax = axes[row, col]
            values = np.array([state["mean_features"][feature] for state in states])
            if feature == "atm_level":
                values *= 100
            ax.bar(np.arange(3), values, color=COLORS, width=0.65)
            ax.axhline(0, color="#555555", lw=0.6)
            ax.set_xticks(np.arange(3), [state["name"] for state in states], rotation=25)
            ax.tick_params(axis="x", length=0, labelsize=6.7)
            ax.set_ylim(limits[col])
            ax.set_yticks(ticks[col])
            ax.grid(axis="y", color="#E2E2E2", lw=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0, labelsize=7)
            if row == 0:
                ax.set_title(titles[col], fontsize=8.3, pad=7)
            for x, value in enumerate(values):
                label = f"{value:.1f}" if col in [0, 2] else f"{value:.2f}"
                offset = 3 if value >= 0 else -3
                va = "bottom" if value >= 0 else "top"
                ax.annotate(label, (x, value), xytext=(0, offset),
                            textcoords="offset points", ha="center", va=va,
                            fontsize=7)
        axes[row, 0].set_ylabel(model, fontsize=8.5, fontweight="bold", labelpad=9)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.89, bottom=0.13,
                        wspace=0.39, hspace=0.62)
    fig.savefig(OUTPUT / "regime_profiles.pdf")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 9, "legend.fontsize": 7.5,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6})
    frames, provenance = load_inputs()
    draw_timeline(frames)
    draw_profiles(provenance)
    (OUTPUT / "regime_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
