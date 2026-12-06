"""Cross-model comparison on 2025 (docs/evaluation_protocol_msvar.md §6, secondary comparisons).

It reads the two committed protocol runs and refits nothing:
- results/evaluation/msvar/eval_v1/: MS-VAR K3 and the plain VAR(1);
- results/evaluation/gaussian_hmm/eval_v1/: Gaussian HMM K1-K5 and its VAR(1) reference.

Both score the same standardized features (identical transforms, which is
checked) with one-step predictive log-likelihoods on the same 165 evaluation
dates, so their daily scores can be paired.

Comparisons, all with MS-VAR K3 at its primary parameter set (`no_refit`) as
the focal model:

| Comparator | Role (protocol) |
|---|---|
| Gaussian HMM K3, `refit_dev_val` | pre-registered primary of the HMM protocol |
| Gaussian HMM K3, `no_refit` | HMM sensitivity |
| Gaussian HMM K4, `no_refit` and `refit_dev_val` | exploratory |
| Gaussian HMM K1, `refit_dev_val` and `no_refit` | no regimes, no dynamics |

Each comparison reports the paired mean difference with a Newey-West
(lag 21) SE, a moving-block bootstrap SE and the pre-specified reading. A
descriptive table ranks every model's 2025 per-date score. The key test,
MS-VAR K3 against VAR(1), is in the MS-VAR run itself.

    python evaluation/comparison/compare_models.py --output-dir results/evaluation/comparison/eval_v1
"""

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.common.metrics import paired_comparison
from hmm.fit_hmm import sha256_file

ROOT = Path(__file__).resolve().parents[2]
MSVAR_RUN = ROOT / "results/evaluation/msvar/eval_v1"
HMM_RUN = ROOT / "results/evaluation/gaussian_hmm/eval_v1"
TARGET = "evaluation"
FOCAL = ("MS-VAR K3", "no_refit")
COMPARATORS = [
    (("HMM K3", "refit_dev_val"), "HMM pre-registered primary"),
    (("HMM K3", "no_refit"), "HMM sensitivity"),
    (("HMM K4", "no_refit"), "HMM exploratory"),
    (("HMM K4", "refit_dev_val"), "HMM exploratory (refit preview)"),
    (("HMM K1", "refit_dev_val"), "no regimes, no dynamics"),
    (("HMM K1", "no_refit"), "no regimes, no dynamics"),
]


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        status = git("status", "--porcelain")
        return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(status), "uncommitted_paths": [line[3:] for line in status.splitlines()]}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def load_scores(msvar_run: Path = MSVAR_RUN, hmm_run: Path = HMM_RUN) -> pd.DataFrame:
    """Daily 2025 predictive log-likelihoods of every model, long format."""
    for run in (msvar_run, hmm_run):
        info = json.loads((run / "run.json").read_text())
        if info.get("dry_run") or info.get("target_split") != TARGET:
            raise ValueError(f"{run} is not the protocol evaluation run.")
    msvar_spec = json.loads((ROOT / "results/msvar/frozen_spec.json").read_text())["transform"]
    hmm_spec = json.loads((ROOT / "results/hmm/frozen_spec.json").read_text())["transform"]
    if msvar_spec != hmm_spec:
        raise ValueError("The two models were scored on differently transformed features.")

    m = pd.read_parquet(msvar_run / "dated_regimes.parquet",
                        columns=["candidate_id", "parameter_set", "date", "split", "emission", "predictive_loglik"])
    m = m[m["split"].eq(TARGET) & m["emission"]]
    m = m.assign(model=m["candidate_id"].map({"K3_msih": "MS-VAR K3", "K1_msih": "VAR(1)"}), family="MS-VAR")
    h = pd.read_csv(hmm_run / "predictive_loglik_daily.csv", parse_dates=["date"])
    h = h[h["split"].eq(TARGET) & h["observed"]]
    h = h.assign(model=h["model"].str.replace("_full", "").map(lambda s: "HMM VAR(1) ref" if s == "VAR1" else f"HMM {s}"),
                 predictive_loglik=h["loglik"], family="Gaussian HMM")
    cols = ["family", "model", "parameter_set", "date", "predictive_loglik"]
    scores = pd.concat([m[cols], h[cols]], ignore_index=True)
    counts = scores.groupby(["model", "parameter_set"]).size()
    if counts.nunique() != 1:
        raise ValueError(f"Models are scored on different numbers of dates: {counts.to_dict()}")
    return scores


def ranking(scores: pd.DataFrame) -> pd.DataFrame:
    g = scores.groupby(["family", "model", "parameter_set"])["predictive_loglik"]
    out = pd.concat([g.mean().rename("per_date"), g.median().rename("median"), g.min().rename("worst_day"),
                     g.size().rename("n_dates")], axis=1).reset_index()
    return out.sort_values("per_date", ascending=False).reset_index(drop=True)


def comparisons(scores: pd.DataFrame) -> pd.DataFrame:
    wide = scores.pivot_table(index="date", columns=["model", "parameter_set"], values="predictive_loglik")
    rows = []
    for comparator, role in COMPARATORS:
        r = paired_comparison(wide[FOCAL], wide[comparator])
        diff = wide[FOCAL] - wide[comparator]
        rows.append({"focal": f"{FOCAL[0]} ({FOCAL[1]})", "comparator": f"{comparator[0]} ({comparator[1]})",
                     "comparator_role": role, **r, "days_focal_better": int((diff > 0).sum()),
                     "worst_day_difference": float(diff.min()), "worst_day": str(diff.idxmin().date())})
    return pd.DataFrame(rows)


def plot(scores: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wide = scores.pivot_table(index="date", columns=["model", "parameter_set"], values="predictive_loglik")
    fig, ax = plt.subplots(figsize=(10, 4))
    for comparator in [("VAR(1)", "no_refit"), ("HMM K3", "refit_dev_val"), ("HMM K4", "no_refit"), ("HMM K1", "refit_dev_val")]:
        diff = (wide[FOCAL] - wide[comparator]).cumsum()
        ax.plot(diff.index, diff.to_numpy(), label=f"minus {comparator[0]} ({comparator[1]})")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("cumulative log-likelihood difference")
    ax.set_title("MS-VAR K3 (no_refit) against each model, 2025 (one-step predictive)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def run(output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise SystemExit(f"{output_dir} exists; runs are never overwritten.")
    scores = load_scores()
    output_dir.mkdir(parents=True)
    rank, comp = ranking(scores), comparisons(scores)
    rank.to_csv(output_dir / "ranking_2025.csv", index=False)
    comp.to_csv(output_dir / "paired_comparisons_2025.csv", index=False)
    scores.to_csv(output_dir / "daily_scores_2025.csv", index=False)
    plot(scores, output_dir / "figures" / "cumulative_differences")
    info = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "docs/evaluation_protocol_msvar.md §6 (secondary comparisons)",
        "focal": f"{FOCAL[0]} ({FOCAL[1]})",
        "inputs": {str(r.relative_to(ROOT)): {"run_id": json.loads((r / "run.json").read_text()).get("run_id"),
                                              "run_json_sha256": sha256_file(r / "run.json")}
                   for r in (MSVAR_RUN, HMM_RUN)},
        "git": git_state(),
        "code_sha256": {f: sha256_file(ROOT / f) for f in ("evaluation/comparison/compare_models.py",
                                                            "evaluation/common/metrics.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    (output_dir / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(rank.round(3).to_string(index=False))
    print(comp[["comparator", "comparator_role", "mean_difference", "newey_west_se", "ratio", "bootstrap_se",
                "reading", "days_focal_better", "worst_day_difference", "worst_day"]].round(3).to_string(index=False))
    print(f"Outputs in {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=str(ROOT / "results/evaluation/comparison/eval_v1"))
    args = parser.parse_args()
    run(Path(args.output_dir))


if __name__ == "__main__":
    main()
