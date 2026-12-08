"""Fig. 1 main-figure drafts (JAPI 4/4, D_i 10, sporadic activation from an inactive lawn, day 11 = t 50).
A: three snapshots (all ON, spots, all OFF). B: candidate metrics vs inhibitor production, no pictures.
Data: hetscan runs (0.3x to 4x, 3 replicates) + fig1_metric_runs.py (5x, 7x, 10x, 3 replicates)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.ticker as mt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import archscreen as X
ROOT = X.ROOT; S = ROOT / "analysis" / "summaries"; DEST = S / "fig1_draft"
NA, NI = 4, 4; DAY = 50 / 11.25
import os
START = os.environ.get("START", "nuc001"); SIG = float(os.environ.get("SIG", 0.0))
TAG = "" if (START, SIG) == ("nuc001", 0.0) else f"_{START}_s{SIG:.2f}"
SNAPDIR = ROOT / "results" / (f"fig1_concept_{NA}_{NI}" if not TAG else f"fig1_metric_4_4{TAG}")
STARTNAME = {("nuc001", 0.0): "sporadic activation from an inactive lawn", ("elowitz", 0.0): "identical cells, small noise around the uniform state",
             ("elowitz", 0.3): "cell-to-cell variation (sigma 0.3), small noise around the uniform state"}[(START, SIG)]
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"; BLUE = "#257de0"

# ---- per-run metrics at t = 50
R = pd.read_csv(S / "hetscan_runs.csv")
R = R[(R.circuit == "JAPI") & (R.n_a == NA) & (R.n_i == NI) & (R.sigma == SIG) & (R.start == START)]
T = pd.read_csv(S / "hetscan_timeseries.csv.gz"); T = T[T.name.isin(R.name)]
rows = []
for r in R.itertuples():
    ts = T[T.name == r.name].set_index("t")
    rows.append(dict(f=r.f, rep=r.rep, area=ts.loc[50, "area"], np7=ts.loc[50, "np7"], ap=ts.loc[50, "areap7"], bp=ts.loc[45, "areap7"],
                     size=r.size_median7_t50))
for fp in sorted((ROOT / "results" / f"fig1_metric_4_4{TAG}" / "rows").glob("*.json")):
    r = json.loads(fp.read_text()); z = np.load(ROOT / "results" / f"fig1_metric_4_4{TAG}" / "frames" / (r["name"] + ".npz"))
    if r["f"] < 4.5: continue
    t = list(z["t"]); i, j = t.index(50), t.index(45)
    rows.append(dict(f=r["f"], rep=r["rep"], area=z["area"][i], np7=z["np7"][i], ap=z["areap7"][i], bp=z["areap7"][j], size=r["size_median7_t100"]))
D = pd.DataFrame(rows)
D["growth"] = np.where(D.bp > 0, (D.ap - D.bp) / D.bp.clip(lower=1e-9) / 5 * DAY * 100, np.inf)
D["state"] = np.where(D.area > 0.9, "all ON", np.where((D.np7 < 5) & (D.ap < 0.05), "all OFF", np.where(D.growth < 5, "pattern", "spreading")))
D.to_csv(DEST / f"fig1_main_metrics_4_4{TAG}.csv", index=False)
zone = D.groupby("f").state.agg(lambda s: s.value_counts().index[0])
TB = pd.read_csv(S / "bandscan_turing_bands.csv"); TB = TB[(TB.circuit == "JAPI") & (TB.n_a == NA) & (TB.n_i == NI) & (TB.D_i == 10)].iloc[0]

fig = plt.figure(figsize=(7.2, 6.6))
# ---- A: three snapshots
def snaplab(f):
    st = zone.get(f, None)
    if st is None:
        zz = D[D.f == f]; st = zz.state.mode().iloc[0] if len(zz) else "?"
    return {"pattern": "pattern", "spreading": "pattern (still changing)"}.get(st, st)
snaps = [(0.3, None), (2.0, None), (10.0, None)]
for k, (f, lab) in enumerate(snaps):
    ax = fig.add_axes([0.07 + k * 0.30, 0.62, 0.25, 0.28])
    z = np.load(SNAPDIR / "frames" / f"JAPI_na{NA:02d}_ni{NI:02d}_s{SIG:.2f}_f{f:.4f}_{START}_r0.npz")
    ax.imshow(X.hex_raster(z["t100"].astype(float)), cmap="Greens", vmin=0, vmax=X.BA, aspect=np.sqrt(3), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#bbbbbb"); s.set_linewidth(0.6)
    ax.set_title(f"low inhibitor ({f:g}x)" if k == 0 else (f"intermediate ({f:g}x)" if k == 1 else f"high inhibitor ({f:g}x)"), fontsize=8.5, color=TXT)
    zs = np.load(SNAPDIR / "frames" / f"JAPI_na{NA:02d}_ni{NI:02d}_s{SIG:.2f}_f{f:.4f}_{START}_r0.npz"); tt = list(zs["t"]); i = tt.index(50); j = tt.index(45)
    a_, n_, ap_, bp_ = zs["area"][i], zs["np7"][i], zs["areap7"][i], zs["areap7"][j]
    g_ = (ap_ - bp_) / bp_ / 5 * DAY * 100 if bp_ > 0 else np.inf
    lab = "all ON" if a_ > 0.9 else ("all OFF" if (n_ < 5 and ap_ < 0.05) else ("pattern" if g_ < 5 else "pattern (still changing)"))
    ax.set_xlabel(lab, fontsize=8.5, color=TXT, labelpad=3)
fig.text(0.02, 0.93, "A", fontsize=12, weight="bold")
fig.add_artist(plt.Line2D([0.07, 0.92], [0.955, 0.955], color=TXT, lw=1, transform=fig.transFigure))
fig.text(0.92, 0.965, "more inhibitor →", ha="right", fontsize=8.5, color=TXT)

# ---- B: three candidate metrics
mets = [("ap", "fraction of the field\nin persistent domains", "linear", None),
        ("size", "median domain size\n(cells)", "log", "pattern"),
        ("np7", "number of persistent\ndomains (per 10,000 cells)", "linear", "pattern")]
fx = np.array(sorted(D.f.unique()))
for k, (col, lab, scale, only) in enumerate(mets):
    ax = fig.add_axes([0.09 + k * 0.315, 0.15, 0.245, 0.33])
    on = fx[(zone.reindex(fx) == "all ON").values]; off = fx[(zone.reindex(fx) == "all OFF").values]
    if len(on):
        nxt = fx[fx > on.max()].min(); ax.axvspan(0.27, np.sqrt(on.max() * nxt), color="#f2f2f2", lw=0, zorder=0)
        ax.text(0.29, 0.90, "all\nON", transform=ax.get_xaxis_transform(), fontsize=7, color=TXT2)
    if len(off):
        prv = fx[fx < off.min()].max(); ax.axvspan(np.sqrt(off.min() * prv), 11.5, color="#f2f2f2", lw=0, zorder=0)
        ax.text(11.2, 0.90, "all\nOFF", transform=ax.get_xaxis_transform(), fontsize=7, color=TXT2, ha="right")
    ax.axvspan(TB.turing_lo, 1.0, color="#d9d9d9", lw=0, zorder=0)
    ax.axvline(1.0, color=TXT, lw=1, ls=(0, (4, 3)), zorder=1)
    d = D if only is None else D[D.state.isin(["pattern", "spreading"])]
    ax.plot(d.f, d[col], "o", ms=3, color=BLUE, alpha=0.45, mec="none", zorder=2)
    m = d.groupby("f")[col].mean()
    ax.plot(m.index, m.values, "o", ms=5, color=BLUE, mec="white", mew=0.8, zorder=3)
    ax.set_xscale("log"); ax.set_xlim(0.27, 11.5); ax.set_xticks([0.3, 1, 3, 10]); ax.set_xticklabels(["0.3", "1", "3", "10"])
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_yscale(scale)
    if scale == "log": ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    if col == "ap": ax.set_ylim(-0.03, 1.05)
    ax.set_title(lab, fontsize=8.5, color=TXT)
    ax.set_xlabel("b_i, relative to the edge", fontsize=8, color=TXT)
    ax.tick_params(labelsize=7.5, colors=TXT2)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.text(1.04, 1.0, "edge", transform=ax.get_xaxis_transform(), fontsize=7, color=TXT, va="bottom")
fig.text(0.02, 0.50, "B", fontsize=12, weight="bold")
fig.text(0.09, 0.008, f"JAPI, n_a {NA}, n_i {NI}, D_i 10, {STARTNAME}, day 11; small dots = 3 replicates, large dots = mean.\n"
         "Dark grey: Turing band; light grey: all ON or all OFF (with sporadic activation, all OFF shows single-cell flickers).\nSize and count are shown wherever the field is neither all ON nor all OFF.", fontsize=6.5, color=TXT2)
for ext in ("png", "pdf", "svg"):
    fig.savefig(DEST / f"fig1_main_draft_{NA}_{NI}{TAG}.{ext}", dpi=200, facecolor="white")
print(zone.to_string())
