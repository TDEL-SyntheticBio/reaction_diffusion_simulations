"""State map (JAPI 4/4, D_i 10, day 11): number of cells activated once at t = 0 (rows) x inhibitor production (columns),
plus continuous sporadic activation as a reference row. State per position = majority of 3 replicates:
all ON (> 90% of cells active), pattern (domains, growth < 5%/day), still spreading (domains, growth >= 5%/day),
all OFF (< 5 persistent domains and < 5% of the field in persistent domains)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.ticker as mt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import archscreen as X
ROOT = X.ROOT; S = ROOT / "analysis" / "summaries"; DEST = S / "fig1_draft"; DAY = 50 / 11.25
DENS = [10, 20, 50, 100, 200, 500]
TXT, TXT2, GRID, BLUE = "#191919", "#666666", "#e5e5e5", "#257de0"

def state(area, np7, ap, bp):
    if area > 0.9: return "all ON"
    if np7 < 5 and ap < 0.05: return "all OFF"
    g = (ap - bp) / bp / 5 * DAY * 100 if bp > 0 else np.inf
    return "pattern" if g < 5 else "spreading"
rows = []
for fp in (ROOT / "results" / "fig1_starts_4_4" / "rows").glob("*.json"):
    r = json.loads(fp.read_text())
    if not (r["start"].startswith("n") and r["start"][1:].isdigit()): continue
    z = np.load(ROOT / "results" / "fig1_starts_4_4" / "frames" / (r["name"] + ".npz")); t = list(z["t"]); i, j = t.index(50), t.index(45)
    rows.append(dict(row=int(r["start"][1:]), f=r["f"], rep=r["rep"], ap=z["areap7"][i],
                     state=state(z["area"][i], z["np7"][i], z["areap7"][i], z["areap7"][j])))
D = pd.DataFrame(rows); cols = np.array(sorted(D.f.unique()))
# continuous nucleation reference: hetscan (to 4x) + fig1_metric_4_4 (5, 7, 10x); nearest position within 4%
R = pd.read_csv(S / "hetscan_runs.csv"); R = R[(R.circuit == "JAPI") & (R.n_a == 4) & (R.n_i == 4) & (R.sigma == 0) & (R.start == "nuc001")]
T = pd.read_csv(S / "hetscan_timeseries.csv.gz"); T = T[T.name.isin(R.name) & T.t.isin([45, 50])].pivot_table(index="name", columns="t", values=["area", "np7", "areap7"])
ref = [dict(f=r.f, rep=r.rep, state=state(T.loc[r.name, ("area", 50)], T.loc[r.name, ("np7", 50)], T.loc[r.name, ("areap7", 50)], T.loc[r.name, ("areap7", 45)])) for r in R.itertuples()]
for fp in (ROOT / "results" / "fig1_metric_4_4" / "rows").glob("*.json"):
    r = json.loads(fp.read_text()); z = np.load(ROOT / "results" / "fig1_metric_4_4" / "frames" / (r["name"] + ".npz")); t = list(z["t"]); i, j = t.index(50), t.index(45)
    ref.append(dict(f=r["f"], rep=r["rep"], state=state(z["area"][i], z["np7"][i], z["areap7"][i], z["areap7"][j])))
ref = pd.DataFrame(ref)
def nearest(f):
    k = np.argmin(np.abs(np.log(ref.f.unique() / f))); g = ref.f.unique()[k]
    return g if abs(np.log(g / f)) < 0.04 else None
maj = lambda s: s.value_counts().index[0]
TB = pd.read_csv(S / "bandscan_turing_bands.csv"); TB = TB[(TB.circuit == "JAPI") & (TB.n_a == 4) & (TB.n_i == 4) & (TB.D_i == 10)].iloc[0]
STY = {"all ON": dict(marker="s", ms=9, mfc="#2e7d32", mec="#2e7d32"), "pattern": dict(marker="o", ms=9, mfc=BLUE, mec=BLUE),
       "spreading": dict(marker="o", ms=9, mfc="white", mec=BLUE, mew=1.8), "all OFF": dict(marker="s", ms=9, mfc="white", mec="#bdbdbd", mew=1.2)}
fig, ax = plt.subplots(figsize=(7.0, 3.6)); fig.subplots_adjust(left=0.24, right=0.98, top=0.80, bottom=0.17)
labels = []
allrows = [("cont", "continuous sporadic\nactivation")] + [(k, f"{k} cells ({k / 100:g}%)") for k in DENS]
for y, (key, lab) in enumerate(allrows):
    labels.append(lab)
    for x, f in enumerate(cols):
        if key == "cont":
            g = nearest(f); st = maj(ref[ref.f == g].state) if g is not None else None
        else:
            st = maj(D[(D.row == key) & (D.f == f)].state)
        if st: ax.plot([x], [y], linestyle="none", **STY[st])
k1 = np.searchsorted(cols, 1.0) - 0.5
ax.axvline(k1, color=TXT, lw=1, ls=(0, (4, 3)))
kt0 = np.searchsorted(cols, TB.turing_lo) - 0.5
ax.axvspan(kt0, k1, color="#d9d9d9", lw=0, zorder=0)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"{f:.2g}" for f in cols], fontsize=7.5)
ax.set_yticks(range(len(allrows))); ax.set_yticklabels(labels, fontsize=7.5)
ax.set_xlim(-0.6, len(cols) - 0.4); ax.set_ylim(len(allrows) - 0.5, -0.5)
ax.set_xlabel("b_i, relative to the edge", fontsize=8.5, color=TXT)
ax.text(-0.6, -1.15, "cells activated once at t = 0", fontsize=8, color=TXT2, ha="right")
ax.axhline(0.5, color=GRID, lw=1)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(colors=TXT2, length=0)
hs = [plt.Line2D([], [], linestyle="none", **STY[k]) for k in STY]
fig.legend(hs, ["all ON", "pattern (stopped)", "domains still spreading", "all OFF"], loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.6, 0.99))
ax.text(k1 + 0.1, -0.75, "edge", fontsize=7.5, color=TXT)
fig.text(0.01, 0.02, "JAPI, n_a 4, n_i 4, D_i 10, 100 x 100 cells (10,000), day 11; majority of 3 replicates. Grey: Turing band.", fontsize=6.8, color=TXT2)
for ext in ("png", "pdf"):
    fig.savefig(DEST / f"fig1_density_grid_4_4.{ext}", dpi=200, facecolor="white")
D.to_csv(DEST / "fig1_density_grid_4_4.csv", index=False)
print(D.groupby(["row", "f"]).state.agg(maj).unstack().to_string())
