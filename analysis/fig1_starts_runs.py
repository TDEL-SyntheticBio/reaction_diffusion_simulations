"""More starts for the Fig. 1 comparison (JAPI 4/4, D_i 10, identical cells, 100 x 100, t = 50, 3 replicates):
  seeds      few sparse seeds: 18 cells (archscreen SEED_DENSITY) kicked once at t = 0, nothing afterwards
  burst      one-time random initiation: 1% of cells (100) kicked once at t = 0
  randfield  one-time random field: activator ~ U(0, 2) in every cell at t = 0 (the published Methods' range), inhibitor 0
Kick = 1.5 x single-cell ignition threshold (as for continuous nucleation). Output: results/fig1_starts_4_4/."""
import sys, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hetscan as H, archscreen as X
NA, NI = 4, 4
OUT = H.ROOT / "results" / "fig1_starts_4_4"
NEW = ["seeds", "burst", "randfield"]
DENS = [10, 20, 50, 100, 200, 500]          # number of cells kicked once at t = 0
NEW += [f"n{k}" for k in DENS]
H.STARTS = H.STARTS + NEW
_orig = H.initial
def initial(m, start, rng, n, na, ni, bi, kick=None):
    if start == "seeds":
        return X.initial(m, "seeds", rng, n, KICK)
    a = np.zeros((n, n)); b = np.zeros((n, n))
    if start.startswith("n") and start[1:].isdigit():
        a.flat[rng.choice(n * n, size=int(start[1:]), replace=False)] = KICK
        return a, b
    if start == "burst":
        a.flat[rng.choice(n * n, size=int(0.01 * n * n), replace=False)] = KICK
        return a, b
    if start == "randfield":
        return rng.uniform(0, 2, (n, n)), b
    return _orig(m, start, rng, n, na, ni, bi)
H.initial = initial
KICK = H.kicks()[("membrane", "diffusible", NA, NI)]
FRS = sorted(set(np.round(np.geomspace(0.3, 10, 16), 4)) | {0.85, 0.9, 0.95, 0.99})
FRS_D = sorted(set(np.round(np.geomspace(0.3, 10, 11), 4)) | {0.95, 0.99})
def one(args):
    f, st, rep = args
    return H.run(("membrane", "diffusible", NA, NI, f, 0.0, st, rep), KICK, out=OUT, n=100, t_end=50)
if __name__ == "__main__":
    which = sys.argv[1:] or NEW
    jobs = [(f, st, rep) for st in which for f in (FRS_D if (st.startswith("n") and st[1:].isdigit()) or st == "nuc001" else FRS) for rep in (0, 1, 2)
            if not (OUT / "rows" / f"JAPI_na{NA:02d}_ni{NI:02d}_s0.00_f{f:.4f}_{st}_r{rep}.json").exists()]
    with Pool(2) as p:
        for k, r in enumerate(p.imap_unordered(one, jobs), 1):
            if k % 20 == 0: print(k, len(jobs), flush=True)
    print("done", len(jobs))
