"""Map of what one isolated domain does at day 22, across all nine Hill pairs and D_i 5/10/20 (JAPI, one kicked cell,
141 x 141, no further activation). For each run: velocity of the domain border at day 22 (cell diameters per day),
whether the domain is compact or a ring (hole in the filled shape), and whether it died or reached the field border."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.ticker as mt
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent))
import archscreen as X, lone_domain_scan as L
SRC = X.ROOT / "results" / "lone_domain_ext"; DEST = X.ROOT / "analysis" / "summaries" / "lone_domain"; DEST.mkdir(parents=True, exist_ok=True)
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"
rows = []
for fp in sorted((SRC / "rows").glob("*.json")):
    r = json.loads(fp.read_text()); z = np.load(SRC / "frames" / (r["name"] + ".npz"))
    a = z["t100"].astype(float); on = a > 0.3 * X.BA
    hole = bool(ndi.binary_fill_holes(on).sum() > 1.25 * on.sum()) if on.sum() > 20 else False
    v = r["v_day22"]
    if r["died"]: cat = "died"
    elif r["touched"]: cat = "reached border"
    elif not np.isfinite(v): cat = "reached border"
    elif v < 0.05: cat = "stopped"
    elif v < 0.3: cat = "creeping"
    else: cat = "spreading"
    rows.append(dict(n_a=r["n_a"], n_i=r["n_i"], D_i=r["D_i"], f=r["f"], v22=v, area22=r["area_day22"],
                     radius22=r["radius_day22"], ring=hole, cat=cat))
D = pd.DataFrame(rows); D.to_csv(DEST / "lone_domain_map.csv", index=False)
STY = {"spreading": dict(marker="^", ms=7, mfc="#c81e1e", mec="#c81e1e"),
       "creeping": dict(marker="^", ms=6, mfc="white", mec="#c81e1e", mew=1.3),
       "stopped": dict(marker="o", ms=7, mfc="#257de0", mec="#257de0"),
       "died": dict(marker="x", ms=6, mec="#9a9a9a", mew=1.4),
       "reached border": dict(marker="^", ms=7, mfc="#f0a0a0", mec="#c81e1e")}
TB = pd.read_csv(X.ROOT / "analysis" / "summaries" / "bandscan_turing_bands.csv"); TB = TB[TB.circuit == "JAPI"]
fr = np.array(sorted(D.f.unique()))
fig, axs = plt.subplots(len(L.HILL), len(L.DIS), figsize=(10.6, 10.0), sharex=True, sharey=True)
fig.subplots_adjust(left=0.11, right=0.985, top=0.90, bottom=0.07, wspace=0.08, hspace=0.30)
for r_, (na, ni) in enumerate(L.HILL):
    for c_, Dv in enumerate(L.DIS):
        ax = axs[r_, c_]; d = D[(D.n_a == na) & (D.n_i == ni) & (D.D_i == Dv)]
        tb = TB[(TB.n_a == na) & (TB.n_i == ni) & (TB.D_i == Dv)]
        if len(tb) and np.isfinite(tb.iloc[0].turing_lo):
            ax.axvspan(tb.iloc[0].turing_lo, 1.0, color="#d9d9d9", lw=0, zorder=0)
        ax.axvline(1.0, color=TXT, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for row in d.itertuples():
            ax.plot([row.f], [0], linestyle="none", zorder=3, **STY[row.cat])
            if row.ring and row.cat != "died":
                ax.plot([row.f], [0], marker="o", ms=11, mfc="none", mec="#f0a30a", mew=1.4, zorder=4)
        ax.set_xscale("log"); ax.set_xlim(0.25, 12); ax.set_ylim(-1, 1); ax.set_yticks([])
        ax.set_xticks([0.3, 1, 3, 10]); ax.set_xticklabels(["0.3", "1", "3", "10"]); ax.xaxis.set_minor_formatter(mt.NullFormatter())
        ax.tick_params(labelsize=7.5, colors=TXT2)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        if r_ == 0: ax.set_title(f"inhibitor diffusion D_i = {Dv:g}", fontsize=9, color=TXT, pad=8)
        if c_ == 0: ax.set_ylabel(f"n_a {na}\nn_i {ni}", fontsize=8.5, color=TXT, rotation=0, ha="right", va="center", labelpad=10)
for ax in axs[-1]: ax.set_xlabel("b_i, relative to the edge", fontsize=8.5, color=TXT)
h = [plt.Line2D([], [], linestyle="none", **STY[k]) for k in ["spreading", "creeping", "stopped", "died", "reached border"]]
h.append(plt.Line2D([], [], linestyle="none", marker="o", ms=11, mfc="none", mec="#f0a30a", mew=1.4))
fig.legend(h, ["still spreading (over 0.3 cells/day)", "creeping (0.05 to 0.3)", "stopped by itself (under 0.05)",
               "died", "reached the field border", "ring (hollow centre)"],
           loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.55, 0.985))
fig.text(0.02, 0.015, "JAPI, one cell kicked at t = 0 in 141 x 141 cells, no further activation; state at day 22. Velocity = border speed, cell diameters per day. "
         "Grey: Turing band; dashed: b_i where the uniform activated state ends.", fontsize=7, color=TXT2)
for ext in ("png", "pdf"): fig.savefig(DEST / f"lone_domain_map.{ext}", dpi=190, facecolor="white")
piv = D.pivot_table(index=["n_a", "n_i"], columns="D_i", values="f", aggfunc=lambda s: np.nan)
print(D.groupby(["n_a", "n_i", "D_i"]).apply(lambda g: pd.Series({
    "stops_from": g[g.cat == "stopped"].f.min() if (g.cat == "stopped").any() else np.nan,
    "stops_to": g[g.cat == "stopped"].f.max() if (g.cat == "stopped").any() else np.nan,
    "n_stopped": int((g.cat == "stopped").sum()), "n_ring": int(g.ring.sum()),
    "dies_from": g[g.cat == "died"].f.min() if (g.cat == "died").any() else np.nan}), include_groups=False).round(2).to_string())
