"""Figures for the Gaussian HMM evaluation (protocol §8, D6).

Draws, from the tables a run of run_evaluation.py saved in its folder:
- regime timeline over the whole window: ATM IV coloured by Viterbi state
  (retrospective) with filtered probabilities underneath (real-time);
- filtered probabilities in the target split;
- forward 21-day realized volatility by filtered state;
- example calm and stressed spline surfaces (dates picked from the K3 primary
  model's retrospective states, smiles from the saved spline coefficients);
- the K-selection figures of results/hmm/k_checks_v1, copied unchanged.

Every figure names its model, parameter set, inference method and period. It
joins dated data by date, never refits a model and writes only under
<run>/figures/, which must not exist yet.

    python evaluation/gaussian_hmm/plot_results.py --run-dir results/evaluation/gaussian_hmm/<run>
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.gaussian_hmm.evaluate_hmm import PRIMARY, Sources, relative

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gaussian-hmm-evaluation-mpl"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette, fixed slot order (light surface). The first
# three slots are validated for all pairs; a fourth state adds marker shapes.
STATE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
STATE_MARKERS = ("o", "s", "^", "D", "v")
MATURITY_COLORS = ("#86b6ef", "#2a78d6", "#104281")  # ordinal blue steps: 30, 90, 180 days
SURFACE = "#fcfcfb"
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TARGET_BAND = "#f1f0ec"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY, "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY, "text.color": TEXT_PRIMARY, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.2,
    })


def save(fig, path: Path):
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def state_names(run_dir: Path, model: str) -> list:
    shares = pd.read_csv(run_dir / "regime_shares_target.csv")
    rows = shares[shares["model"].eq(model)].drop_duplicates("state").sort_values("state")
    return rows["state_name"].tolist()


def n_states(table: pd.DataFrame) -> int:
    return sum(c.startswith("filtered_p") for c in table.columns if table[c].notna().any())


def caption(run: dict, model: str, status: str, parameter_set: str) -> str:
    dry = "  [DRY RUN: target = validation]" if run.get("dry_run") else ""
    return f"{model} ({status}), parameter set {parameter_set}{dry}"


def probability_panel(ax, table, K, names):
    probs = [table[f"filtered_p{k}"].to_numpy() for k in range(K)]
    ax.stackplot(table["date"], *probs, colors=STATE_COLORS[:K], labels=names, linewidth=0.3,
                 edgecolor=SURFACE)
    ax.set_ylim(0, 1)
    ax.set_ylabel("filtered P(state)")
    ax.grid(axis="x", visible=False)


def plot_timeline(dated, model, parameter_set, names, run, target_split, path):
    table = dated[(dated["model"] == model) & (dated["parameter_set"] == parameter_set)].sort_values("date")
    K = n_states(table)
    status = table["model_status"].iloc[0]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True,
                                      gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    target = table[table["split"].eq(target_split)]["date"]
    for ax in (top, bottom):
        ax.axvspan(target.min(), target.max(), color=TARGET_BAND, zorder=0, lw=0)
    observed = table[table["observed"]]
    top.plot(observed["date"], 100 * observed["atm_level"], color=GRID, lw=0.8, zorder=1)
    for k in range(K):
        part = observed[observed["viterbi_state"].eq(k)]
        top.scatter(part["date"], 100 * part["atm_level"], s=6, color=STATE_COLORS[k],
                    marker=STATE_MARKERS[k] if K > 3 else "o", label=names[k], zorder=2, linewidths=0)
    top.set_ylabel("30-day ATM IV (vol points)")
    top.set_title("ATM IV coloured by Viterbi state (retrospective)", loc="left", color=TEXT_SECONDARY)
    top.legend(loc="upper left", ncol=K, markerscale=2.5, handletextpad=0.3)
    top.text(target.min(), top.get_ylim()[1], f" {target_split}", va="top", ha="left", color=TEXT_SECONDARY)
    probability_panel(bottom, table, K, names)
    bottom.set_title("filtered probabilities (real-time)", loc="left", color=TEXT_SECONDARY)
    start, end = table["date"].min().date(), table["date"].max().date()
    fig.suptitle(f"Regime timeline {start} to {end}: {caption(run, model, status, parameter_set)}",
                 x=0.01, ha="left", fontsize=11)
    save(fig, path)


def plot_target_probabilities(dated, model, parameter_set, names, run, target_split, path):
    table = dated[(dated["model"] == model) & (dated["parameter_set"] == parameter_set)
                  & dated["split"].eq(target_split)].sort_values("date")
    K = n_states(table)
    status = table["model_status"].iloc[0]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True,
                                      gridspec_kw={"height_ratios": [1.2, 1], "hspace": 0.12})
    top.plot(table["date"], 100 * table["atm_level"], color=TEXT_SECONDARY, lw=1.2)
    top.set_ylabel("30-day ATM IV (vol points)")
    top.set_title("ATM IV", loc="left", color=TEXT_SECONDARY)
    probability_panel(bottom, table, K, names)
    bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=K)
    bottom.set_title("filtered probabilities (real-time)", loc="left", color=TEXT_SECONDARY)
    start, end = table["date"].min().date(), table["date"].max().date()
    fig.suptitle(f"{target_split} {start} to {end}: {caption(run, model, status, parameter_set)}",
                 x=0.01, ha="left", fontsize=11)
    save(fig, path)


def plot_forward_rv(panel, dated, focal_sets, names_by_model, run, target_split, path):
    periods = ("full window", target_split)
    fig, axes = plt.subplots(len(focal_sets), 2, figsize=(9.5, 2.5 * len(focal_sets)), sharey=True,
                             squeeze=False)
    for row, (model, parameter_set) in enumerate(focal_sets):
        table = dated[(dated["model"] == model) & (dated["parameter_set"] == parameter_set)]
        joined = table[["date", "split", "observed", "filtered_state"]].merge(
            panel[["date", "rv_forward"]], on="date", how="left")
        joined = joined[joined["observed"] & joined["rv_forward"].notna()]
        names = names_by_model[model]
        for col, period in enumerate(periods):
            ax = axes[row, col]
            part = joined if period == "full window" else joined[joined["split"].eq(target_split)]
            data, labels, colors = [], [], []
            for k, name in enumerate(names):
                values = 100 * part.loc[part["filtered_state"].eq(k), "rv_forward"].to_numpy()
                data.append(values if values.size else [np.nan])
                labels.append(f"{name}\nn={values.size}")
                colors.append(STATE_COLORS[k])
            boxes = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False,
                               medianprops={"color": TEXT_PRIMARY, "lw": 1.2})
            for patch, color in zip(boxes["boxes"], colors):
                patch.set(facecolor=color, edgecolor=color, alpha=0.85)
            for item in ("whiskers", "caps"):
                for line in boxes[item]:
                    line.set(color=TEXT_SECONDARY, lw=0.8)
            means = [np.nanmean(d) if np.isfinite(d).any() else np.nan for d in data]
            ax.scatter(range(1, len(data) + 1), means, color=TEXT_PRIMARY, marker="D", s=14, zorder=3,
                       label="mean")
            ax.set_xticks(range(1, len(data) + 1), labels, fontsize=7.5)
            ax.grid(axis="x", visible=False)
            if col == 0:
                ax.set_ylabel(f"{model}\n{parameter_set}\nforward RV (vol pts)")
            if row == 0:
                ax.set_title(period, loc="left", color=TEXT_SECONDARY)
    axes[0, 1].legend(loc="upper left")
    dry = "  [DRY RUN: target = validation]" if run.get("dry_run") else ""
    fig.suptitle("Forward 21-day realized volatility by filtered state at t (prospective association)" + dry,
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, path)


def example_dates(dated, model, parameter_set):
    """Representative dates of the lowest and highest state (Viterbi, retrospective)."""
    table = dated[(dated["model"] == model) & (dated["parameter_set"] == parameter_set) & dated["observed"]]
    K = n_states(table)
    picks = {}
    for k in (0, K - 1):
        mine = table[table["viterbi_state"].eq(k) & table[f"smoothed_p{k}"].ge(0.99)]
        if mine.empty:
            mine = table[table["viterbi_state"].eq(k)]
        if mine.empty:
            continue
        target = mine["atm_level"].median()
        picks[k] = mine.loc[(mine["atm_level"] - target).abs().idxmin(), "date"]
    return picks


def plot_example_surfaces(dated, model, parameter_set, names, run, sources: Sources, path):
    """Smiles at 30, 90 and 180 days for one calm and one stressed date, on supported strikes only."""
    from splines.extract_features import supported_points
    from splines.fit_surfaces import SplineConfig, SurfaceFit, predict_surface

    picks = example_dates(dated, model, parameter_set)
    spec = json.loads(Path(sources.spline_spec).read_text())
    config = SplineConfig(**spec["config"])
    saved = np.load(sources.surface_fits, allow_pickle=False)
    saved_dates = pd.to_datetime(saved["dates"].astype(str))
    x = np.linspace(-0.25, 0.15, 161)
    used = {}
    fig, axes = plt.subplots(1, len(picks), figsize=(4.6 * len(picks), 3.6), sharey=True, squeeze=False)
    for ax, (k, date) in zip(axes[0], picks.items()):
        coefficients = saved["feature_coefficients"][int(np.flatnonzero(saved_dates == date)[0])]
        fit = SurfaceFit(coefficients, np.nan, np.nan, np.nan)
        options_path = Path(sources.options_dir) / f"{date:%Y-%m}.parquet"
        options = pd.read_parquet(options_path, columns=["date", "fit_eligible", "log_moneyness", "maturity_years"])
        options = options[options["date"].eq(date) & options["fit_eligible"]]
        used[str(date.date())] = relative(options_path)
        for days, color in zip((30, 90, 180), MATURITY_COLORS):
            t = np.full_like(x, days / 365)
            iv = 100 * predict_surface(fit, x, t, config)
            iv[~supported_points(options, x, t)] = np.nan
            ax.plot(x, iv, color=color, lw=2, label=f"{days} days")
        ax.axvline(0, color=GRID, lw=0.8)
        ax.set_title(f"{names[k]}: {date.date()}", loc="left")
        ax.set_xlabel("log-moneyness")
    axes[0, 0].set_ylabel("implied volatility (vol points)")
    axes[0, -1].legend(loc="upper right")
    dry = "  [DRY RUN: target = validation]" if run.get("dry_run") else ""
    fig.suptitle(f"Example surfaces, dates chosen by {model} {parameter_set} Viterbi states "
                 f"(retrospective; supported strikes only){dry}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, path)
    return {"dates": {names[k]: str(d.date()) for k, d in picks.items()}, "options_files": used,
            "surface_fits": relative(sources.surface_fits)}


def copy_k_selection(sources: Sources, destination: Path) -> list:
    destination.mkdir()
    copied = []
    for source in sorted(Path(sources.k_checks).glob("*.p[nd][gf]")):
        shutil.copy2(source, destination / source.name)
        copied.append(relative(source))
    return copied


def plot_run(run_dir, sources: Sources = Sources(), settings: dict | None = None) -> dict:
    """Draw every figure for one run folder; returns what was drawn (for run.json).

    `settings` needs target_split, dry_run and primary_model; by default they
    are read from the folder's run.json.
    """
    run_dir = Path(run_dir)
    figures = run_dir / "figures"
    if figures.exists():
        raise FileExistsError(f"{figures} exists; figures are never overwritten.")
    run = settings if settings is not None else json.loads((run_dir / "run.json").read_text())
    target_split = run["target_split"]
    style()
    dated = pd.read_parquet(run_dir / "dated_regimes.parquet")
    panel = pd.read_csv(run_dir / "forward_rv_panel.csv", parse_dates=["date"])
    dated = dated.merge(panel[["date", "atm_level"]], on="date", how="left")
    focal_sets = list(dated[["model", "parameter_set"]].drop_duplicates().itertuples(index=False, name=None))
    names = {m: state_names(run_dir, m) for m, _ in focal_sets}
    figures.mkdir()
    drawn = []
    for model, parameter_set in focal_sets:
        stem = f"{model}_{parameter_set}"
        plot_timeline(dated, model, parameter_set, names[model], run, target_split,
                      figures / f"timeline_{stem}")
        plot_target_probabilities(dated, model, parameter_set, names[model], run, target_split,
                                  figures / f"{target_split}_filtered_{stem}")
        drawn += [f"timeline_{stem}", f"{target_split}_filtered_{stem}"]
    plot_forward_rv(panel, dated, focal_sets, names, run, target_split, figures / "forward_rv_by_state")
    drawn.append("forward_rv_by_state")
    primary_model = run["primary_model"]
    surfaces = plot_example_surfaces(dated, primary_model, PRIMARY, names[primary_model], run, sources,
                                     figures / f"example_surfaces_{primary_model}_{PRIMARY}")
    drawn.append(f"example_surfaces_{primary_model}_{PRIMARY}")
    copied = copy_k_selection(sources, figures / "k_selection")
    return {"figures": drawn, "formats": ["png", "pdf"], "example_surfaces": surfaces,
            "k_selection_copied_from": copied}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="a folder written by run_evaluation.py")
    args = parser.parse_args()
    print(json.dumps(plot_run(Path(args.run_dir).resolve()), indent=2))


if __name__ == "__main__":
    main()
