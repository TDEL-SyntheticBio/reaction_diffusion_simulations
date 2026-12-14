"""Galleries of the raw simulated fields behind the lone-domain map.
Sheet A: one per inhibitor diffusion value, rows = Hill pairs, columns = b_i, activator at day 22, full 141 x 141 field.
Sheet B: zoom on the central 61 x 61 cells, same layout, so small domains are visible.
Sheet C: time course (day 4, day 11, day 22) for one Hill pair and one D_i.
Each panel is annotated with the domain's equivalent diameter in cells at that time point."""
import sys, json, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import archscreen as X, lone_domain_scan as L
SRC = X.ROOT / "results" / "lone_domain_ext"
DEST = X.ROOT / "analysis" / "summaries" / "lone_domain" / "gallery"; DEST.mkdir(parents=True, exist_ok=True)
TXT, TXT2 = "#191919", "#666666"
FRS = sorted(set(np.round(np.geomspace(0.3, 10, 11), 4)) | {0.9, 0.95, 0.99, 1.05, 1.1, 1.3})
MAP = {}
import pandas as pd
M = pd.read_csv(X.ROOT / "analysis" / "summaries" / "lone_domain" / "lone_domain_map.csv")
for r in M.itertuples(): MAP[(r.n_a, r.n_i, r.D_i, round(r.f, 4))] = r
CATCOL = {"spreading": "#c81e1e", "creeping": "#c81e1e", "stopped": "#257de0", "died": "#9a9a9a", "reached border": "#c81e1e"}

def panel(ax, a, crop=None):
    if crop:
        c = a.shape[0] // 2; h = crop // 2
        a = a[c - h:c + h + 1, c - h:c + h + 1]
    ax.imshow(X.hex_raster(a.astype(float)), cmap="Greens", vmin=0, vmax=X.BA, aspect=np.sqrt(3), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#cccccc"); s.set_linewidth(0.5)

def sheet(Dv, key, crop, tag, tlabel):
    fig, axs = plt.subplots(len(L.HILL), len(FRS), figsize=(0.80 * len(FRS) + 1.3, 0.95 * len(L.HILL) + 1.0), squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.045, wspace=0.06, hspace=0.30)
    for r_, (na, ni) in enumerate(L.HILL):
        for c_, f in enumerate(FRS):
            ax = axs[r_, c_]
            nm = L.name(na, ni, Dv, f, "cell"); fp = SRC / "frames" / f"{nm}.npz"
            if not fp.exists(): ax.axis("off"); continue
            z = np.load(fp); panel(ax, z[key], crop)
            m = MAP.get((na, ni, Dv, round(f, 4)))
            if m is not None:
                on = (z[key].astype(float) > 0.3 * X.BA).sum()
                d = 2 * np.sqrt(on / np.pi) if on else 0
                ax.set_xlabel(f"{d:.0f}" if on else "0", fontsize=6, color=CATCOL.get(m.cat, TXT2), labelpad=1)
                if m.ring: [s.set_color("#f0a30a") or s.set_linewidth(1.3) for s in ax.spines.values()]
            if r_ == 0: ax.set_title(f"{f:.3g}", fontsize=6.5, color=TXT)
            if c_ == 0: ax.set_ylabel(f"{na}/{ni}", fontsize=7.5, color=TXT, rotation=0, ha="right", va="center", labelpad=6)
    fig.suptitle(f"Lone domain, JAPI, inhibitor diffusion D_i = {Dv:g}, {tlabel}{'' if crop is None else f', central {crop} x {crop} cells'}. "
                 f"Columns: b_i relative to the edge. Rows: n_a / n_i. Number under each panel: domain diameter in cells "
                 f"(blue = stopped by day 22, red = still moving, grey = dead); orange frame = ring.", fontsize=8.5, y=0.975)
    fig.text(0.004, 0.5, "Hill pair", fontsize=8, color=TXT2, rotation=90, va="center")
    out = DEST / f"gallery_{tag}_D{int(Dv):02d}.png"; fig.savefig(out, dpi=165, facecolor="white"); plt.close(fig); print(out.name, flush=True)

if __name__ == "__main__":
    for Dv in L.DIS:
        sheet(Dv, "t100", None, "day22_full", "day 22")
        sheet(Dv, "t100", 61, "day22_zoom", "day 22")

def timecourse(na, ni, Dv, crop=61):
    keys = [("day4", "day 4"), ("t50", "day 11"), ("t100", "day 22")]
    fig, axs = plt.subplots(len(keys), len(FRS), figsize=(0.80 * len(FRS) + 1.3, 0.95 * len(keys) + 1.0), squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.84, bottom=0.06, wspace=0.06, hspace=0.30)
    for r_, (k, lab) in enumerate(keys):
        for c_, f in enumerate(FRS):
            ax = axs[r_, c_]; fp = SRC / "frames" / f"{L.name(na, ni, Dv, f, 'cell')}.npz"
            if not fp.exists(): ax.axis("off"); continue
            z = np.load(fp); panel(ax, z[k], crop)
            on = (z[k].astype(float) > 0.3 * X.BA).sum()
            ax.set_xlabel(f"{2 * np.sqrt(on / np.pi):.0f}" if on else "0", fontsize=6, color=TXT2, labelpad=1)
            if r_ == 0: ax.set_title(f"{f:.3g}", fontsize=6.5, color=TXT)
            if c_ == 0: ax.set_ylabel(lab, fontsize=8, color=TXT, rotation=0, ha="right", va="center", labelpad=6)
    fig.suptitle(f"Lone domain over time, JAPI n_a {na} n_i {ni}, D_i = {Dv:g}, central {crop} x {crop} cells. "
                 f"Columns: b_i relative to the edge. Number under each panel: diameter in cells at that time.", fontsize=8.5, y=0.955)
    out = DEST / f"timecourse_na{na:02d}_ni{ni:02d}_D{int(Dv):02d}.png"; fig.savefig(out, dpi=165, facecolor="white"); plt.close(fig); print(out.name, flush=True)
