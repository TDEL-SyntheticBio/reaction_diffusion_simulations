"""Figures for the lone-domain scan: velocity of spread over time (per b_i), velocity and size at day 4/11/22 vs b_i,
and a day-22 snapshot strip. Velocity = border speed smoothed over 5 time units; stops being drawn when the domain
touches the field border or dies."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.ticker as mt
from matplotlib.colors import LogNorm
sys.path.insert(0, str(Path(__file__).resolve().parent))
import archscreen as X, lone_domain_scan as L
DEST = X.ROOT / "analysis" / "summaries" / "lone_domain"; DEST.mkdir(parents=True, exist_ok=True)
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"; DAY = L.DAY
R = pd.DataFrame([json.loads(f.read_text()) for f in sorted((L.OUT / "rows").glob("*.json"))])
R.to_csv(DEST / "lone_domain_runs.csv", index=False)
TB = pd.read_csv(X.ROOT / "analysis" / "summaries" / "bandscan_turing_bands.csv"); TB = TB[(TB.circuit == "JAPI") & (TB.D_i == 10)]
cmap = plt.get_cmap("viridis"); norm = LogNorm(0.3, 10)
SNAME = {"cell": "one cell, kicked", "disc": "19-cell disc at ON level"}
import os
STS = os.environ.get("LONE_STARTS", "cell,disc").split(",")
TAG = "" if len(STS) == 2 else "_" + "_".join(STS)

def series(r):
    z = np.load(L.OUT / "frames" / f"{r['name']}.npz"); t = z["t"]; v = pd.Series(z["v_border"]).rolling(11, center=True, min_periods=5).mean().values
    stop = len(t)
    if z["touch"].any(): stop = int(np.argmax(z["touch"]))
    if (z["area"] == 0).any(): stop = min(stop, int(np.argmax(z["area"] == 0)))
    return t[:stop] / DAY, v[:stop], z

NC_ = len(STS) + 2
fig, axs = plt.subplots(2, NC_, figsize=(11.5 if NC_ == 4 else 9.0, 6.4), gridspec_kw=dict(width_ratios=[1.2] * len(STS) + [1, 1]))
fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.13, wspace=0.38, hspace=0.55)
long = []
for row, (na, ni) in enumerate(L.HILL):
    tb = TB[(TB.n_a == na) & (TB.n_i == ni)].iloc[0]
    for col, st in enumerate(STS):
        ax = axs[row, col]
        UNIF = set(np.round(np.geomspace(0.3, 10, 11), 4))          # time-course lines: log-uniform positions only
        for r in R[(R.n_a == na) & (R.n_i == ni) & (R.start == st)].sort_values("f").to_dict("records"):
            td, v, z = series(r)
            if round(r["f"], 4) in UNIF:
                ax.plot(td, v, color=cmap(norm(r["f"])), lw=1.4, ls="-" if r["f"] > 1 else (0, (3, 1.5)))
            for d in (4, 11, 22):
                i = np.argmin(np.abs(z["t"] / DAY - d)); vv = pd.Series(z["v_border"]).rolling(11, center=True, min_periods=5).mean().values[i]
                gone = (z["touch"][: i + 1].any()) or z["area"][i] == 0
                long.append(dict(n_a=na, n_i=ni, start=st, f=r["f"], day=d, v=np.nan if gone else vv, area=z["area"][i],
                                 radius=z["radius"][i], touched=bool(z["touch"][: i + 1].any()), dead=bool(z["area"][i] == 0)))
        ax.axhline(0, color=TXT2, lw=0.6)
        ax.set_xlim(0, 22.5); ax.set_ylim(-0.3, 2.6)
        ax.set_title(f"n_a {na}, n_i {ni}: {SNAME[st]}", fontsize=8.5, color=TXT)
        ax.set_xlabel("time (days)", fontsize=8, color=TXT); ax.set_ylabel("velocity of spread\n(cell diameters / day)", fontsize=8, color=TXT)
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(labelsize=7.5, colors=TXT2)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
Ld = pd.DataFrame(long); Ld.to_csv(DEST / f"lone_domain_day4_11_22{TAG}.csv", index=False)
MK = {"cell": "o", "disc": "s"}; DC = {4: "#9ecae1", 11: "#4292c6", 22: "#08306b"}
for row, (na, ni) in enumerate(L.HILL):
    tb = TB[(TB.n_a == na) & (TB.n_i == ni)].iloc[0]
    for col, (q, lab) in enumerate([("v", "velocity of spread\n(cell diameters / day)"), ("area", "domain area (cells)")]):
        ax = axs[row, len(STS) + col]
        if np.isfinite(tb.turing_lo): ax.axvspan(tb.turing_lo, 1.0, color="#d9d9d9", lw=0, zorder=0)
        ax.axvline(1, color=TXT, lw=1, ls=(0, (4, 3)))
        for st in STS:
            for d in (4, 11, 22):
                dd = Ld[(Ld.n_a == na) & (Ld.n_i == ni) & (Ld.start == st) & (Ld.day == d)].sort_values("f")
                y = dd[q].where(~dd.touched) if q == "area" else dd[q]
                ax.plot(dd.f, y, marker=MK[st], ms=3.5, lw=0.8, color=DC[d], mfc=DC[d] if st == "cell" else "white", mec=DC[d],
                        label=f"day {d}" + ("" if len(STS) == 1 else f", {'one cell' if st == 'cell' else 'disc'}"))
        ax.set_xscale("log"); ax.set_xticks([0.3, 1, 3, 10]); ax.set_xticklabels(["0.3", "1", "3", "10"]); ax.xaxis.set_minor_formatter(mt.NullFormatter())
        if q == "area": ax.set_yscale("log")
        else: ax.set_ylim(-0.3, 2.6); ax.axhline(0, color=TXT2, lw=0.6)
        ax.set_title(lab, fontsize=8.5, color=TXT); ax.set_xlabel("b_i, relative to the edge", fontsize=8, color=TXT)
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(labelsize=7.5, colors=TXT2)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
h, l = axs[0, len(STS)].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.99, 0.985))
cax = fig.add_axes([0.07, 0.93, 0.25 if NC_ == 4 else 0.3, 0.016]); cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cb.set_ticks([0.3, 0.5, 1, 2, 5, 10]); cb.set_ticklabels(["0.3", "0.5", "1", "2", "5", "10"]); cb.ax.tick_params(labelsize=7)
cb.set_label("b_i relative to the edge (11 log-spaced levels; dashed = below the edge)", fontsize=7.5)
fig.text(0.07, 0.012, "JAPI, b_a 3, gamma 0.5, D_i 10, one domain alone in 141 x 141 cells, no further activation" + (", started from one kicked cell" if STS == ["cell"] else "") + ". Velocity at each moment = area gained over 2 time units per border length, "
         "smoothed over 5 time units;\ncurves end when the domain reaches the field border or dies. Right panels: points missing = domain reached the border (area) or died/reached the border (velocity). Grey: Turing band.", fontsize=6.3, color=TXT2, wrap=True)
for ext in ("png", "pdf"): fig.savefig(DEST / f"lone_domain_velocity{TAG}.{ext}", dpi=200, facecolor="white")

# day-22 snapshot strip
for (na, ni) in L.HILL:
    rr = R[(R.n_a == na) & (R.n_i == ni)]
    fs = sorted(rr.f.unique())
    fig2, ax2 = plt.subplots(2, len(fs), figsize=(1.05 * len(fs), 2.7))
    fig2.subplots_adjust(left=0.07, right=0.995, top=0.82, bottom=0.12, wspace=0.05, hspace=0.25)
    for i_, st in enumerate(L.STARTS):
        for j_, f in enumerate(fs):
            a_ = ax2[i_, j_]; a_.set_xticks([]); a_.set_yticks([])
            z = np.load(L.OUT / "frames" / f"{L.name(na, ni, f, st)}.npz")
            a_.imshow(X.hex_raster(z["t100"].astype(float)), cmap="Greens", vmin=0, vmax=X.BA, aspect=np.sqrt(3), interpolation="nearest")
            for s in a_.spines.values(): s.set_color("#bbbbbb"); s.set_linewidth(0.5)
            if i_ == 0: a_.set_title(f"{f:.3g}x", fontsize=7)
            if j_ == 0: a_.set_ylabel("one cell" if st == "cell" else "disc", fontsize=7)
    fig2.suptitle(f"Lone domain at day 22, JAPI n_a {na}, n_i {ni}, 141 x 141 cells; columns: b_i relative to the edge", fontsize=8)
    fig2.savefig(DEST / f"lone_domain_day22_strip_{na}_{ni}.png", dpi=170, facecolor="white"); plt.close(fig2)
print(Ld.pivot_table(index=["n_a", "start", "f"], columns="day", values="v").round(2).to_string())
