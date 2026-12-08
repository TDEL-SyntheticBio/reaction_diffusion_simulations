"""Runs for the Fig. 1 concept strip: one Hill pair, b_i from far below to far above the edge, two starts.
Uses hetscan.run (identical cells, sigma 0): 'elowitz' = uniform state + 2% noise (the Turing test), 'nuc001' = sporadic
activation from OFF. 100 x 100, t = 50 (day 11). Output: results/fig1_concept/."""
import sys, os
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hetscan as H
NA, NI = int(os.environ.get("NA", 4)), int(os.environ.get("NI", 4))
FRS = [0.3, 0.5, 0.7, 0.85, 0.95, 1.2, 2.0, 3.0, 5.0, 10.0]
OUT = H.ROOT / "results" / f"fig1_concept_{NA}_{NI}"
def one(args):
    f, st = args
    return H.run(("membrane", "diffusible", NA, NI, f, 0.0, st, 0), H.kicks()[("membrane", "diffusible", NA, NI)], out=OUT, n=100, t_end=50)
if __name__ == "__main__":
    jobs = [(f, st) for f in FRS for st in ("elowitz", "nuc001")]
    with Pool(2) as p:
        for r in p.imap_unordered(one, jobs):
            print(r["name"], round(r["seconds"]), flush=True)
