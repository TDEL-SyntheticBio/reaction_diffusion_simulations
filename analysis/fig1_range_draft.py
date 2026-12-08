"""
Fig. 1 draft panel: where JAPI patterns along the inhibitor-production axis, by Hill pair, compared with the Turing band.
No pattern pictures. Data: hetscan (JAPI, D_i 10, b_a 3, gamma 0.5, 100 x 100 hex, 3 replicates).
Pattern score at day 11 (t = 50): >= 5 persistent domains (>= 7 cells, persisting 5 time units) or persistent domains\ncovering >= 5% of the field (connected labyrinths are one domain), coverage < 0.9,
domain-area growth < 5%/day over the previous 5 time units, and (except under sporadic activation) field change rate
< 10% of the run's own early peak. A position counts if >= 2 of 3 replicates pass.
Turing band: exact linear analysis on the hex lattice for identical cells (bandscan_turing_bands.csv).
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

S = Path(__file__).resolve().parent / "summaries"
OUT = S / "fig1_draft"; OUT.mkdir(exist_ok=True)
R = pd.read_csv(S / "hetscan_runs.csv"); T = pd.read_csv(S / "hetscan_timeseries.csv.gz")
TB = pd.read_csv(S / "bandscan_turing_bands.csv"); TB = TB[(TB.circuit == "JAPI") & (TB.D_i == 10)]
DAY = 50 / 11.25

a = T[T.t == 50].set_index("name"); b = T[T.t == 45].set_index("name")
pk = T[T.t <= 15].groupby("name").field_rate.max()
g = np.where(b.areap7 > 0, (a.areap7 - b.areap7) / b.areap7.clip(lower=1e-9) / 5 * DAY * 100, np.where(a.areap7 > 0, np.inf, 0))
ok = ((a.np7 >= 5) | (a.areap7 >= 0.05)) & (a.area < 0.9) & (g < 5)   # a connected labyrinth is one domain: also count by area
ok &= (a.field_rate < 0.10 * pk.reindex(a.index)) | a.index.str.contains("_nuc001_")
R["pat"] = R.name.map(ok)
R = R[R.circuit == "JAPI"]

CONDS = [  # (label, sigma, start, colour)
    ("identical cells, small noise", 0.0, "elowitz", "#f47230"),
    ("cell-to-cell variation (σ 0.3)", 0.3, "elowitz", "#00b894"),
    ("sporadic activation from OFF", 0.0, "nuc001", "#257de0"),
]
HILL = [(2, 2), (2, 4), (2, 10), (4, 2), (4, 4), (4, 10), (10, 2), (10, 4), (10, 10)]
FR = np.array(sorted(R.f.unique())); LF = np.log(FR)
edges = np.exp(np.concatenate([[LF[0] - (LF[1] - LF[0]) / 2], (LF[:-1] + LF[1:]) / 2, [LF[-1] + (LF[-1] - LF[-2]) / 2]]))
k1 = np.searchsorted(FR, 1.0)                 # put a bin boundary exactly at the edge, so no bar crosses it
if k1 < len(FR) and FR[k1] > 1.0 and FR[k1 - 1] < 1.0: edges[k1] = 1.0
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"

def runs(mask):
    out, start = [], None
    for k, m in enumerate(list(mask) + [False]):
        if m and start is None: start = k
        if not m and start is not None: out.append((start, k - 1)); start = None
    return out

summary = []
fig = plt.figure(figsize=(7.2, 8.0))
axA = fig.add_axes([0.25, 0.09, 0.50, 0.80]); axB = fig.add_axes([0.80, 0.09, 0.17, 0.80], sharey=axA)
track_h, gap = 0.26, 0.5
y = 0; yticks, ylabels = [], []
for (na, ni) in HILL:
    row_top = y
    tb = TB[(TB.n_a == na) & (TB.n_i == ni)].iloc[0]
    for k, (lab, sig, st, col) in enumerate(CONDS):
        d = R[(R.n_a == na) & (R.n_i == ni) & (R.sigma == sig) & (R.start == st)]
        frac = d.groupby("f").pat.mean().reindex(FR).fillna(0).values
        mask = frac >= 2 / 3
        yy = y + k * track_h
        for (i, j) in runs(mask):
            axA.add_patch(Rectangle((edges[i], yy - 0.09), edges[j + 1] - edges[i], 0.18, color=col, lw=0))
        lo = FR[mask].min() if mask.any() else np.nan; hi = FR[mask].max() if mask.any() else np.nan
        summary.append(dict(n_a=na, n_i=ni, condition=lab, lo=lo, hi=hi, fold=hi / lo if mask.any() else np.nan, n_positions=int(mask.sum()),
                            pieces=len(runs(mask))))
        if mask.any():
            axB.plot([1, hi / lo], [yy, yy], color=col, lw=2, solid_capstyle="butt")
            axB.plot([hi / lo], [yy], "o", color=col, ms=4.5, mec="white", mew=1)
    y_bot = y + 2 * track_h
    if np.isfinite(tb.turing_lo):
        axA.add_patch(Rectangle((tb.turing_lo, row_top - 0.17), 1.0 - tb.turing_lo, y_bot - row_top + 0.34, facecolor="#d9d9d9", edgecolor="none", zorder=0))
        axB.plot([1, 1.0 / tb.turing_lo], [y_bot + 0.2] * 2, color="#8c8c8c", lw=3.5, solid_capstyle="butt")
    yticks.append(y + track_h); ylabels.append(f"n_a {na}, n_i {ni}" + ("  (anti-GFP)" if (na, ni) == (10, 4) else ""))
    y = y_bot + gap
axA.axvline(1.0, color=TXT, lw=1, ls=(0, (4, 3)), zorder=3)
axA.text(1.03, -0.55, "edge", ha="left", va="bottom", fontsize=8, color=TXT)
axA.set_xscale("log"); axA.set_xlim(edges[0], edges[-1]); axA.set_ylim(y - gap + 0.35, -0.75)
axA.set_xticks([0.3, 0.5, 1, 2, 4]); axA.set_xticklabels(["0.3", "0.5", "1", "2", "4"]); axA.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axA.set_xlabel("inhibitor production b_i, relative to the edge")
axA.set_yticks(yticks); axA.set_yticklabels(ylabels, fontsize=8)
for t in axA.get_yticklabels():
    if "anti-GFP" in t.get_text(): t.set_fontweight("bold")
axA.tick_params(axis="y", length=0)
axA.grid(axis="x", color=GRID, lw=0.6, which="major"); axA.set_axisbelow(True)
for s in ("top", "right", "left"): axA.spines[s].set_visible(False)
axB.set_xscale("log"); axB.set_xlim(0.95, 12); axB.set_xticks([1, 2, 5, 10]); axB.set_xticklabels(["1", "2", "5", "10"]); axB.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axB.set_xlabel("fold range of b_i\n(highest / lowest)")
axB.tick_params(axis="y", left=False, labelleft=False)
axB.grid(axis="x", color=GRID, lw=0.6); axB.set_axisbelow(True)
for s in ("top", "right", "left"): axB.spines[s].set_visible(False)
# legend
handles = [Rectangle((0, 0), 1, 1, color="#d9d9d9", lw=0)] + [Rectangle((0, 0), 1, 1, color=c, lw=0) for (_, _, _, c) in CONDS]
labels = ["Turing band (linear analysis, identical cells; grey bar in B)"] + [f"patterns form: {l}" for (l, _, _, _) in CONDS]
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=2, frameon=False, fontsize=7.5, handlelength=1.2, columnspacing=1.5)
fig.text(0.02, 0.905, "A", fontsize=12, weight="bold"); fig.text(0.775, 0.905, "B", fontsize=12, weight="bold")
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig1_range_draft.{ext}", dpi=200, facecolor="white")
pd.DataFrame(summary).to_csv(OUT / "fig1_range_draft_values.csv", index=False)
print(pd.DataFrame(summary).round(2).to_string(index=False))
