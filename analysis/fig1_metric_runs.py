"""Extra sporadic-activation runs far above the edge (5x, 7x, 10x; 3 replicates) for the Fig. 1 metric panel,
complementing hetscan (which stops at 4x). JAPI 4/4, D_i 10, identical cells, 100 x 100, t = 50.
Note: with t_end = 50 the day-11 frame is stored under the key 't100' (hetscan.run's last-step key)."""
import sys, os
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hetscan as H
NA, NI = 4, 4
START = os.environ.get("START", "nuc001"); SIG = float(os.environ.get("SIG", 0.0))
TAG = "" if (START, SIG) == ("nuc001", 0.0) else f"_{START}_s{SIG:.2f}"
OUT = H.ROOT / "results" / f"fig1_metric_4_4{TAG}"
def one(args):
    f, rep = args
    return H.run(("membrane", "diffusible", NA, NI, f, SIG, START, rep), H.kicks()[("membrane", "diffusible", NA, NI)], out=OUT, n=100, t_end=50)
if __name__ == "__main__":
    with Pool(2) as p:
        for r in p.imap_unordered(one, [(f, rep) for f in (5.0, 7.0, 10.0) for rep in (0, 1, 2)] + ([(0.3, 0), (2.0, 0)] if TAG else [])):
            print(r["name"], r["n_persist7_t100"], round(r["coverage_t100"], 3), flush=True)
