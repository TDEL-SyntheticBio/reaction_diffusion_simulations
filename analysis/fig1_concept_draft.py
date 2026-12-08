"""Fig. 1 concept strip: along the inhibitor axis, uniform ON at low b_i, uniform OFF at high b_i, patterns in between;
narrow window from small noise around the uniform state (Turing test), wide window from sporadic activation."""
import sys, os, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parent))
import archscreen as X, bandscan as BS
NA, NI = int(os.environ.get("NA", 4)), int(os.environ.get("NI", 4))
SRC = X.ROOT / "results" / f"fig1_concept_{NA}_{NI}"
DEST = X.ROOT / "analysis" / "summaries" / "fig1_draft"; DEST.mkdir(parents=True, exist_ok=True)
FRS = [0.3, 0.5, 0.7, 0.85, 0.95, 1.2, 2.0, 3.0, 5.0, 10.0]
ROWS = [("elowitz", "identical cells,\nsmall noise around\nthe uniform state"), ("nuc001", "sporadic activation\nfrom an inactive\nlawn")]
tb = [r for r in __import__("json").loads((X.ROOT / "results" / "bandscan" / "turing_bands.json").read_text())] if (X.ROOT / "results" / "bandscan" / "turing_bands.json").exists() else None
import pandas as pd
TB = pd.read_csv(X.ROOT / "analysis" / "summaries" / "bandscan_turing_bands.csv")
TB = TB[(TB.circuit == "JAPI") & (TB.n_a == NA) & (TB.n_i == NI) & (TB.D_i == 10)].iloc[0]
TXT, TXT2 = "#191919", "#666666"
OUTC = {"all ON": "#191919", "pattern": "#257de0", "all OFF": "#666666", "still spreading": "#666666"}

DAY = 50 / 11.25
def outcome(z):
    """Same score as the range panel: >= 5 persistent domains, coverage < 0.9, domain-area growth < 5%/day at day 11."""
    t = list(z["t"]); i, j = t.index(50), t.index(45)
    area, np7, ap, bp = z["area"][i], z["np7"][i], z["areap7"][i], z["areap7"][j]
    if area > 0.9: return "all ON"
    if np7 < 5 and ap < 0.05: return "all OFF"          # a connected labyrinth is one domain: count it by its area
    g = (ap - bp) / bp / 5 * DAY * 100 if bp > 0 else np.inf
    return "pattern" if g < 5 else "still spreading"

fig, axs = plt.subplots(2, len(FRS), figsize=(1.25 * len(FRS) + 1.6, 4.2))
fig.subplots_adjust(left=0.15, right=0.99, top=0.70, bottom=0.13, wspace=0.08, hspace=0.35)
for r, (st, lab) in enumerate(ROWS):
    for c, f in enumerate(FRS):
        ax = axs[r, c]; ax.set_xticks([]); ax.set_yticks([])
        nm = BS.job_name(("membrane", "diffusible", NA, NI, 10.0, f, st, 0))  # not used; hetscan naming below
        nm = f"JAPI_na{NA:02d}_ni{NI:02d}_s0.00_f{f:.4f}_{st}_r0"
        z = np.load(SRC / "frames" / f"{nm}.npz")
        key = "t100" if "t100" in z.files else "t50"
        ax.imshow(X.hex_raster(z[key].astype(float)), cmap="Greens", vmin=0, vmax=X.BA, aspect=np.sqrt(3), interpolation="nearest")
        for s in ax.spines.values(): s.set_color("#bbbbbb"); s.set_linewidth(0.6)
        o = outcome(z)
        ax.set_xlabel(o, fontsize=7.5, color=OUTC[o], fontweight="bold" if o == "pattern" else "normal", labelpad=2)
        if r == 0: ax.set_title(f"{f:g}x", fontsize=8, color=TXT)
        if c == 0: ax.set_ylabel(lab, fontsize=7.5, rotation=0, ha="right", va="center", color=TXT, labelpad=6)
# edge line between the 0.95x and 1.2x columns
k = FRS.index(1.2)
x_edge = 0.5 * (axs[0, k - 1].get_position().x1 + axs[0, k].get_position().x0)
fig.add_artist(Line2D([x_edge, x_edge], [0.08, 0.86], transform=fig.transFigure, color=TXT, lw=1.2, ls=(0, (4, 3))))
fig.text(x_edge, 0.875, "edge", ha="center", fontsize=8, color=TXT)
# Turing band bar over the columns it covers
cols_t = [c for c, f in enumerate(FRS) if TB.turing_lo <= f < 1.0]
if cols_t:
    x0 = axs[0, cols_t[0]].get_position().x0; x1 = axs[0, cols_t[-1]].get_position().x1
    fig.add_artist(Rectangle((x0, 0.775), x1 - x0, 0.022, transform=fig.transFigure, color="#bdbdbd", lw=0))
    fig.text(0.5 * (x0 + x1), 0.81, f"Turing band ({TB.turing_lo:.2f} to 1x)", ha="center", fontsize=7.5, color=TXT2)
# axis arrow
fig.add_artist(Line2D([axs[0, 0].get_position().x0, axs[0, -1].get_position().x1], [0.93, 0.93], transform=fig.transFigure, color=TXT, lw=1))
fig.text(axs[0, -1].get_position().x1, 0.945, "more inhibitor (b_i, relative to the edge) →", ha="right", fontsize=8.5, color=TXT)
fig.text(0.01, 0.015, f"JAPI, n_a {NA}, n_i {NI}, D_i 10, day 11 (t = 50), 100 x 100 cells; green = activator. Pattern = at least 5 persistent domains or persistent domains covering at least 5% of the field, below 90% coverage, area growth under 5%/day; all OFF may show single-cell transient activations", fontsize=7, color=TXT2)
for ext in ("png", "pdf", "svg"):
    fig.savefig(DEST / f"fig1_concept_{NA}_{NI}.{ext}", dpi=200, facecolor="white")
print("ok")
