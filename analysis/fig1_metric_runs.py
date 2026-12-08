"""Extra sporadic-activation runs far above the edge (5x, 7x, 10x; 3 replicates) for the Fig. 1 metric panel,
complementing hetscan (which stops at 4x). JAPI 4/4, D_i 10, identical cells, 100 x 100, t = 50.
Note: with t_end = 50 the day-11 frame is stored under the key 't100' (hetscan.run's last-step key)."""
import sys, os
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hetscan as H
NA, NI = 4, 4
OUT = H.ROOT / "results" / "fig1_metric_4_4"
def one(args):
    f, rep = args
    return H.run(("membrane", "diffusible", NA, NI, f, 0.0, "nuc001", rep), H.kicks()[("membrane", "diffusible", NA, NI)], out=OUT, n=100, t_end=50)
if __name__ == "__main__":
    with Pool(2) as p:
        for r in p.imap_unordered(one, [(f, rep) for f in (5.0, 7.0, 10.0) for rep in (0, 1, 2)]):
            print(r["name"], r["n_persist7_t100"], round(r["coverage_t100"], 3), flush=True)
