"""Fraction of the field in persistent domains vs b_i (relative to the edge) for six starts, JAPI 4/4, D_i 10, day 11.
Small multiples, same axes; 3 replicates per position (small dots), mean (large dots)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.ticker as mt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import archscreen as X
ROOT = X.ROOT; S = ROOT / "analysis" / "summaries"; DEST = S / "fig1_draft"; DAY = 50 / 11.25
NA, NI = 4, 4
TXT, TXT2, GRID, BLUE = "#191919", "#666666", "#e5e5e5", "#257de0"

def from_dir(d, fmin=0.0):
    out = []
    for fp in sorted((ROOT / "results" / d / "rows").glob("*.json")):
        r = json.loads(fp.read_text())
        if r["f"] < fmin: continue
        z = np.load(ROOT / "results" / d / "frames" / (r["name"] + ".npz")); t = list(z["t"]); i, j = t.index(50), t.index(45)
        out.append(dict(start=r["start"], sigma=r["sigma"], f=r["f"], rep=r["rep"], area=z["area"][i], np7=z["np7"][i], ap=z["areap7"][i], bp=z["areap7"][j]))
    return out
R = pd.read_csv(S / "hetscan_runs.csv"); R = R[(R.circuit == "JAPI") & (R.n_a == NA) & (R.n_i == NI) & (R.sigma.isin([0, 0.3]))]
T = pd.read_csv(S / "hetscan_timeseries.csv.gz"); T = T[T.name.isin(R.name) & T.t.isin([45, 50])].pivot_table(index="name", columns="t", values=["area", "np7", "areap7"])
rows = [dict(start=r.start, sigma=r.sigma, f=r.f, rep=r.rep, area=T.loc[r.name, ("area", 50)], np7=T.loc[r.name, ("np7", 50)],
             ap=T.loc[r.name, ("areap7", 50)], bp=T.loc[r.name, ("areap7", 45)]) for r in R.itertuples() if not (r.start == "nuc001" and r.sigma == 0.3)]
rows += from_dir("fig1_metric_4_4", 4.5) + from_dir("fig1_metric_4_4_elowitz_s0.00", 4.5) + from_dir("fig1_metric_4_4_elowitz_s0.30", 4.5) + from_dir("fig1_starts_4_4")
D = pd.DataFrame(rows)
D["growth"] = np.where(D.bp > 0, (D.ap - D.bp) / D.bp.clip(lower=1e-9) / 5 * DAY * 100, np.inf)
D["state"] = np.where(D.area > 0.9, "all ON", np.where((D.np7 < 5) & (D.ap < 0.05), "all OFF", np.where(D.growth < 5, "pattern", "changing")))
D.to_csv(DEST / "fig1_starts_compare_4_4.csv", index=False)
TB = pd.read_csv(S / "bandscan_turing_bands.csv"); TB = TB[(TB.circuit == "JAPI") & (TB.n_a == NA) & (TB.n_i == NI) & (TB.D_i == 10)].iloc[0]
PANELS = [(("elowitz", 0.0), "uniform state + small noise,\nidentical cells (Turing test)"),
          (("elowitz", 0.3), "uniform state + small noise,\ncell-to-cell variation (σ 0.3)"),
          (("randfield", 0.0), "one-time random field\n(activator U(0, 2) at t = 0)"),
          (("burst", 0.0), "one-time random initiation\n(1% of cells at t = 0)"),
          (("seeds", 0.0), "few sparse seeds\n(18 cells at t = 0)"),
          (("nuc001", 0.0), "continuous sporadic activation\n(each cell 0.001 per time unit)")]
fig, axs = plt.subplots(2, 3, figsize=(7.4, 5.4), sharex=True, sharey=True)
fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.10, wspace=0.12, hspace=0.45)
summ = []
for ax, ((st, sg), lab) in zip(axs.flat, PANELS):
    d = D[(D.start == st) & (D.sigma == sg)]
    ax.axvspan(TB.turing_lo, 1.0, color="#d9d9d9", lw=0, zorder=0)
    ax.axvline(1.0, color=TXT, lw=1, ls=(0, (4, 3)), zorder=1)
    pat = d[d.state.isin(["pattern", "changing"])]
    ax.plot(d.f, d.ap, "o", ms=2.6, color="#9cc3ef", mec="none", zorder=2)
    m = d.groupby("f").ap.mean(); mp = d.groupby("f").state.agg(lambda s: (s.isin(["pattern", "changing"])).mean() >= 2 / 3)
    mc = d.groupby("f").state.agg(lambda s: (s == "changing").mean() >= 2 / 3) & mp
    ms_ = mp & ~mc
    ax.plot(m.index[~mp.values], m.values[~mp.values], "o", ms=4, color="#bdbdbd", mec="white", mew=0.6, zorder=3)
    ax.plot(m.index[ms_.values], m.values[ms_.values], "o", ms=4.5, color=BLUE, mec="white", mew=0.6, zorder=4)
    ax.plot(m.index[mc.values], m.values[mc.values], "o", ms=4.5, mfc="white", mec=BLUE, mew=1.2, zorder=4)
    pf = mp.index[mp.values]
    summ.append(dict(start=lab.replace("\n", " "), lo=pf.min() if len(pf) else np.nan, hi=pf.max() if len(pf) else np.nan))
    ax.set_title(lab, fontsize=7.8, color=TXT)
    ax.set_xscale("log"); ax.set_xlim(0.27, 11.5); ax.set_ylim(-0.04, 1.06)
    ax.set_xticks([0.3, 1, 3, 10]); ax.set_xticklabels(["0.3", "1", "3", "10"]); ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.tick_params(labelsize=7.5, colors=TXT2); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
for ax in axs[1]: ax.set_xlabel("b_i, relative to the edge", fontsize=8, color=TXT)
for ax in axs[:, 0]: ax.set_ylabel("fraction of the field\nin persistent domains", fontsize=8, color=TXT)
fig.text(0.09, 0.945, f"JAPI, n_a {NA}, n_i {NI}, D_i 10, day 11. Filled blue = pattern, growth under 5%/day; open blue = domains still spreading (5%/day or more);\n"
         "grey = all ON or all OFF (at least 2 of 3 replicates); pale = single replicates. Grey band: Turing band; dashed: edge.", fontsize=7, color=TXT2)
for ext in ("png", "pdf"):
    fig.savefig(DEST / f"fig1_starts_compare_4_4.{ext}", dpi=200, facecolor="white")
print(pd.DataFrame(summ).round(2).to_string(index=False))
