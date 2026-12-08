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
from fig1_starts_runs import FRS_D
ROOT = X.ROOT; S = ROOT / "analysis" / "summaries"; DEST = S / "fig1_draft"; DAY = 50 / 11.25
DENS = [10, 20, 50, 100, 200, 500]
TXT, TXT2, GRID, BLUE = "#191919", "#666666", "#e5e5e5", "#257de0"

def state(area, np7, ap, bp):
    if area > 0.9: return "all ON"
    if np7 < 5 and ap < 0.05: return "all OFF"
    g = (ap - bp) / bp / 5 * DAY * 100 if bp > 0 else np.inf
    return "pattern" if g < 5 else "spreading"
NR, NC, NM, NCNT = X.nbrs(100)
def border_speed(z, i, j):
    """Mean border speed (cell diameters per day) at day 11: area gained by persistent domains between t 45 and t 50,
    divided by the domain border length at t 50 and by the elapsed time. Hex cell area sqrt(3)/2, shared side 1/sqrt(3)."""
    a = z["t100"].astype(float); on = a > 0.3 * X.BA
    edges = int((on[:, :, None] & ~on[NR, NC] & NM).sum())          # active-to-inactive neighbour pairs
    if edges == 0: return np.nan
    dA = (z["areap7"][i] - z["areap7"][j]) * a.size * np.sqrt(3) / 2
    return dA / (edges / np.sqrt(3)) / 5 * DAY
rows = []
for fp in (ROOT / "results" / "fig1_starts_4_4" / "rows").glob("*.json"):
    r = json.loads(fp.read_text())
    if r["start"] == "nuc001" and r["f"] in set(np.round(FRS_D, 4)): key = "cont"
    elif r["start"].startswith("n") and r["start"][1:].isdigit(): key = int(r["start"][1:])
    else: continue
    z = np.load(ROOT / "results" / "fig1_starts_4_4" / "frames" / (r["name"] + ".npz")); t = list(z["t"]); i, j = t.index(50), t.index(45)
    rows.append(dict(row=key, f=r["f"], rep=r["rep"], ap=z["areap7"][i], speed=border_speed(z, i, j),
                     state=state(z["area"][i], z["np7"][i], z["areap7"][i], z["areap7"][j])))
D = pd.DataFrame(rows); cols = np.array(sorted(D[D.row != 'cont'].f.unique()))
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
fig, ax = plt.subplots(figsize=(7.0, 4.2)); fig.subplots_adjust(left=0.24, right=0.98, top=0.80, bottom=0.17)
labels = []
allrows = [("cont", "continuous sporadic\nactivation")] + [(k, f"{k} cells ({k / 100:g}%)") for k in DENS]
for y, (key, lab) in enumerate(allrows):
    labels.append(lab)
    for x, f in enumerate(cols):
        dd = D[(D.row == key) & (D.f == f)]
        if not len(dd): continue
        st = maj(dd.state); ax.plot([x], [y], linestyle="none", **STY[st])
        if st in ("pattern", "spreading"):
            v = dd.speed.median()
            ax.text(x, y + 0.36, f"{v:.2f}" if abs(v) < 0.995 else f"{v:.1f}", ha="center", va="center", fontsize=6.3, color=TXT)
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
fig.text(0.01, 0.015, "JAPI, n_a 4, n_i 4, D_i 10, 100 x 100 cells (10,000), day 11; majority of 3 replicates. Grey: Turing band. Number under each circle: median border speed at day 11,\n"
         "cell diameters per day (area gained by persistent domains over the last 5 time units / border length). Under continuous activation, new domains add area too.", fontsize=6.3, color=TXT2)
for ext in ("png", "pdf"):
    fig.savefig(DEST / f"fig1_density_grid_4_4.{ext}", dpi=200, facecolor="white")
D.to_csv(DEST / "fig1_density_grid_4_4.csv", index=False)
print(D.groupby(["row", "f"]).speed.median().unstack().round(2).to_string())
