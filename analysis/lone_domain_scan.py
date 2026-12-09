"""
Lone-domain scan (JAPI, 2D hex): one activated domain alone in a 141 x 141 field, no further activation, to day 22
(t = 100). Separates a domain's own stopping from stopping by neighbours (crowding).
Grid: all nine Hill pairs; b_a 3, gamma 0.5; inhibitor diffusion D_i 5, 10 and 20; b_i at the state-map positions (0.3x to 10x of the edge)
plus 0.9, 1.05, 1.1, 1.3x. Two starts:
  cell  one centre cell kicked to 1.5 x its single-cell ignition threshold (bandscan_thresholds.csv, D_i 10), inhibitor 0
  disc  a 19-cell disc (centre + two rings of neighbours) at the ON level b_a, inhibitor 0
Deterministic: one run per setting.
Recorded every 0.5 time units: active area (cells with activator > 0.3 b_a), number of separate pieces, border length,
equivalent radius, and whether the domain touches the field border. Frames at day 4, t 25, day 11, day 22.
Velocity of spread (cell diameters per day), from the time series:
  v_border(t) = [A(t + 1) - A(t - 1)] * (sqrt(3)/2) / 2 / L(t)       (area gained per border length; works for any shape)
  v_radius(t) = [r(t + 1) - r(t - 1)] / 2,  r = sqrt(A * (sqrt(3)/2) / pi)   (equivalent-disc radius)
both times 4.44 time units per day. Hex cell area sqrt(3)/2, shared side 1/sqrt(3) (unit centre spacing).
"""
import sys, os, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import archscreen as X, bandscan as BS
from hexgeom import label_components

ROOT = X.ROOT; OUT = Path(os.environ.get("LONE_OUT", ROOT / "results" / "lone_domain")); N = int(os.environ.get("LONE_N", 141))
T_END = float(os.environ.get("LONE_T", 100.0)); DAY = 50 / 11.25
HILL = [(2, 2), (2, 4), (2, 10), (4, 2), (4, 4), (4, 10), (10, 2), (10, 4), (10, 10)]
DIS = [5.0, 10.0, 20.0]
FRS = sorted(set(np.round(np.geomspace(0.3, 10, 11), 4)) | {0.9, 0.95, 0.99, 1.05, 1.1, 1.3})
STARTS = os.environ.get("LONE_STARTS", "cell,disc").split(",")

def kicks():
    import pandas as pd
    t = pd.read_csv(ROOT / "analysis" / "summaries" / "bandscan_thresholds.csv"); t = t[t.A == "membrane"]
    return {(int(r.n_a), int(r.n_i), float(r.D_i)): float(r.kick) for r in t.itertuples()}

def name(na, ni, D, f, st): return f"JAPI_na{na:02d}_ni{ni:02d}_D{int(D):02d}_f{f:.4f}_{st}"

def run(job, out=OUT, n=N, t_end=T_END):
    na, ni, D, f, st = job
    E = BS.edge(na, ni); bi = f * E
    m = BS.model("membrane", "diffusible", na, ni, bi, D, n=n)
    a = np.zeros((n, n)); b = np.zeros((n, n)); c = (n // 2, n // 2)
    kick = kicks()[(na, ni, D)]
    if st == "cell":
        a[c] = kick
    else:
        a[c] = X.BA; r1 = [(m.NR[c][k], m.NC[c][k]) for k in range(6) if m.NM[c][k]]
        ring = set(r1)
        for (i, j) in r1:
            ring |= {(m.NR[i, j][k], m.NC[i, j][k]) for k in range(6) if m.NM[i, j][k]}
        for (i, j) in ring: a[i, j] = X.BA
    thr = 0.3 * X.BA; steps = int(round(t_end / X.DT)); every = int(round(0.5 / X.DT))
    snaps = {int(round(4 * DAY / X.DT)): "day4", int(round(25 / X.DT)): "t25", int(round(50 / X.DT)): "t50", steps: "t100"}
    ts = {k: [] for k in ("t", "area", "pieces", "border", "touch", "a_max")}
    frames = {}; t0 = time.time()
    def record(s):
        on = a > thr; _, k = label_components(on)
        edges = int((on[:, :, None] & ~on[m.NR, m.NC] & m.NM.astype(bool)).sum())
        ts["t"].append(s * X.DT); ts["area"].append(int(on.sum())); ts["pieces"].append(int(k)); ts["border"].append(edges / np.sqrt(3))
        ts["touch"].append(bool(on[0].any() or on[-1].any() or on[:, 0].any() or on[:, -1].any())); ts["a_max"].append(float(a.max()))
    record(0)
    for s in range(1, steps + 1):
        a, b = m.step(a, b)
        if s % every == 0: record(s)
        if s in snaps: frames[snaps[s]] = a.astype(np.float16)
    T = np.array(ts["t"]); A = np.array(ts["area"], float); L = np.array(ts["border"])
    r = np.sqrt(A * np.sqrt(3) / 2 / np.pi)
    vb = np.full_like(A, np.nan); vr = np.full_like(A, np.nan)
    k = 2                                                            # +/- 1 time unit at 0.5 sampling
    with np.errstate(divide="ignore", invalid="ignore"):
        vb[k:-k] = (A[2 * k:] - A[:-2 * k]) * np.sqrt(3) / 2 / (T[2 * k:] - T[:-2 * k]) / L[k:-k] * DAY
        vr[k:-k] = (r[2 * k:] - r[:-2 * k]) / (T[2 * k:] - T[:-2 * k]) * DAY
    vb[~np.isfinite(vb)] = np.nan
    nm = name(*job)
    out = Path(out); (out / "frames").mkdir(parents=True, exist_ok=True); (out / "rows").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "frames" / f"{nm}.npz", **frames, t=T, area=A, pieces=np.array(ts["pieces"]), border=L,
                        touch=np.array(ts["touch"]), a_max=np.array(ts["a_max"]), v_border=vb, v_radius=vr, radius=r)
    def at(x, tt): i = int(np.argmin(np.abs(T - tt))); return float(x[i])
    row = dict(name=nm, n_a=na, n_i=ni, D_i=D, f=f, b_i=bi, edge=E, start=st, kick=kick if st == "cell" else X.BA,
               area_day4=at(A, 4 * DAY), area_day11=at(A, 50), area_day22=at(A, 100), radius_day22=at(r, 100),
               v_day4=at(vb, 4 * DAY), v_day11=at(vb, 50), v_day22=float(np.nanmean(vb[(T >= 97) & (T <= 99)])) if np.isfinite(vb[(T >= 97) & (T <= 99)]).any() else np.nan,
               pieces_day22=int(ts["pieces"][-1]), touched=bool(np.any(ts["touch"])), t_touch=float(T[np.argmax(ts["touch"])]) if any(ts["touch"]) else np.nan,
               died=bool(A[-1] == 0), b_min=float(b.min()), seconds=time.time() - t0)
    (out / "rows" / f"{nm}.json").write_text(json.dumps(row))
    return row

def jobs(): return [(na, ni, D, f, st) for (na, ni) in HILL for D in DIS for st in STARTS for f in FRS]

if __name__ == "__main__":
    from multiprocessing import Pool
    todo = [j for j in jobs() if not (OUT / "rows" / f"{name(*j)}.json").exists()]
    print(len(jobs()), "jobs,", len(todo), "to run", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p:
        for k, r in enumerate(p.imap_unordered(run, todo), 1):
            print(k, r["name"], f"area22 {r['area_day22']:.0f} v22 {r['v_day22']:.3f} touched {r['touched']} {r['seconds']:.0f}s", flush=True)
