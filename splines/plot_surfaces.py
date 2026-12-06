"""Plot illustrative saved all-eligible spline surfaces; no models are refitted."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from splines.fit_surfaces import SplineConfig, SurfaceFit, predict_surface
from splines.extract_features import supported_points
from splines.run_splines import sha256_file

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/splines/comparison_v1"
OUT = ROOT / "results/splines/surface_pictures"
DATES = ("2017-06-15", "2020-03-16", "2024-06-14")


def main():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/spline-surface-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Output already exists: {OUT}")
    spec = json.loads((RUN / "frozen_spec.json").read_text())
    run = json.loads((RUN / "run.json").read_text())
    config = SplineConfig(**spec["config"])
    inputs = {}
    surfaces = []
    x = np.linspace(-0.2, 0.2, 85)
    days = np.linspace(7, 180, 85)
    xx, dd = np.meshgrid(x, days)
    for date in DATES:
        relative = (f"stability/{spec['candidate_id']}_surfaces.npz"
                    if date < "2024" else "validation/surface_fits.npz")
        path = RUN / relative
        assert sha256_file(path) == run["artifacts"][relative]
        inputs[str(path.relative_to(ROOT))] = sha256_file(path)
        saved = np.load(path, allow_pickle=False)
        index = list(saved["dates"]).index(date)
        coef = saved["coefficients" if date < "2024" else "selected_full"][index]
        fit = SurfaceFit(coef, np.nan, np.nan, np.nan)
        data = ROOT / f"data/processed/options/{date[:7]}.parquet"
        assert sha256_file(data) == run["input_hashes"][f"options/{date[:7]}.parquet"]
        inputs[str(data.relative_to(ROOT))] = sha256_file(data)
        frame = pd.read_parquet(data, columns=["date", "fit_eligible", "log_moneyness", "maturity_years", "implied_volatility"])
        frame = frame.loc[frame.date.eq(pd.Timestamp(date)) & frame.fit_eligible].copy()
        z = 100 * predict_surface(fit, xx.ravel(), dd.ravel()/365, config).reshape(xx.shape)
        z[~supported_points(frame, xx, dd/365)] = np.nan
        visible = frame.loc[frame.log_moneyness.between(-.2,.2) & frame.maturity_years.between(7/365,180/365)]
        dots = visible.sample(min(250,len(visible)), random_state=6416)
        surfaces.append((date, fit, frame, z, dots))
    OUT.mkdir(parents=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    zmax = float(np.ceil(max(np.nanmax(s[3]) for s in surfaces)/10)*10)
    norm = Normalize(0,zmax)

    def save(fig, stem):
        for extension in ("png", "pdf"):
            fig.savefig(OUT / f"{stem}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    def draw(ax, item):
        date, _, _, z, dots = item
        surf = ax.plot_surface(xx, dd, z, cmap="viridis", norm=norm, rcount=70, ccount=70, alpha=.92, linewidth=0)
        ax.scatter(dots.log_moneyness, dots.maturity_years*365, dots.implied_volatility*100,
                   s=5, c="#222222", alpha=.4, depthshade=False)
        ax.set(xlabel="Log-moneyness x\nnegative = lower strike", ylabel="Days to expiration", zlabel="Implied volatility (%)",
               title=date, xlim=(-.2,.2), ylim=(7,180), zlim=(0,zmax))
        ax.set_xticks([-.2,0,.2]); ax.set_yticks([7,30,90,180])
        ax.view_init(elev=27, azim=50)
        return surf

    fig = plt.figure(figsize=(17,6))
    for i,item in enumerate(surfaces):
        draw(fig.add_subplot(1,3,i+1, projection="3d"),item)
    fig.suptitle("Daily volatility surfaces fitted with the frozen cubic spline model", fontsize=17, y=.98)
    fig.text(.5,.04,"Same vertical scale in every panel. Dots: a sample of observed options. Blank regions lack observed support.\n"
             "Illustrative dates, not HMM regime assignments. Display window: −0.20 ≤ x ≤ 0.20; 7–180 days.", ha="center", fontsize=11)
    fig.subplots_adjust(left=.06,right=.96,bottom=.16,top=.88,wspace=.22)
    save(fig,"surface_comparison")
    for item in surfaces:
        fig=plt.figure(figsize=(9,7)); draw(fig.add_subplot(111,projection="3d"), item)
        fig.text(.5,.025,"Frozen spline, all-eligible daily refit • dots are observed options • unsupported regions omitted",ha="center",fontsize=9)
        save(fig,"surface_"+item[0])

    fig, axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    colors=["#0072B2","#D55E00","#009E73"]
    for (date,fit,frame,_,_),color in zip(surfaces,colors):
        tx=np.full_like(x,30/365)
        smile=100*predict_surface(fit,x,tx,config)
        smile[~supported_points(frame,x,tx)]=np.nan
        zero=np.zeros_like(days)
        term=100*predict_surface(fit,zero,days/365,config)
        term[~supported_points(frame,zero,days/365)]=np.nan
        axes[0].plot(x,smile,label=date,color=color,lw=2.5)
        axes[1].plot(days,term,label=date,color=color,lw=2.5)
    axes[0].set(title="Cut across the surface at 30 days",xlabel="Log-moneyness x",ylabel="Implied volatility (%)")
    axes[0].axvline(0,color="gray",ls=":",lw=1)
    axes[1].set(title="Cut along the surface at ATM (x = 0)",xlabel="Days to expiration",ylabel="Implied volatility (%)")
    for ax in axes:
        ax.set_ylim(0,zmax); ax.grid(alpha=.2); ax.legend(frameon=False)
    fig.suptitle("Two simpler views of the same fitted surfaces",fontsize=16)
    save(fig,"surface_slices")
    manifest={"dates":DATES,"candidate_id":spec["candidate_id"],"fit_role":"all_eligible",
              "refitted":False,"display_domain":{"x":[-.2,.2],"days":[7,180]},
              "support":"Unsupported grid points masked using observed maturity/strike ranges.",
              "dots":"At most 250 eligible observed options per date, random seed 6416; display only.",
              "inputs":inputs,"spec_sha256":sha256_file(RUN/"frozen_spec.json"),
              "script_sha256":sha256_file(Path(__file__)),
              "artifacts":{p.name:sha256_file(p) for p in sorted(OUT.iterdir())}}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Saved surface pictures to {OUT}")


if __name__ == "__main__":
    main()
