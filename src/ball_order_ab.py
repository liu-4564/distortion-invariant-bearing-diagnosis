"""Ball class: does the comb at 2xBSF separate better than at 4xBSF?

Threshold-free, on the same windows and the same statistic, so the comparison is
paired: max over sub-bands of the comb level at each candidate order, ball windows
against healthy windows.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdata as D
import bdsp as P

FS = D.FS_CWRU
WIN = 8192
NFFT = 16384
BANDS = P.make_bands(FS, 1000.0, 500.0, 800.0, 5500.0)
CAND = {"2xBSF=4.7135": 4.7135, "4xBSF=9.427": 9.4270, "BSF=2.3567": 2.3567}


def windows(x, n=6):
    m = (x.size // WIN) * WIN
    idx = np.linspace(0, m - WIN, n).astype(int)
    return [x[i:i + WIN] for i in idx]


def one(rec):
    out = []
    for w in windows(rec.x):
        w = w - w.mean()
        f, S = P.band_spectra(w, FS, BANDS, NFFT)
        row = dict(cls=rec.cls, load=rec.load, sev=rec.severity)
        for k, o in CAND.items():
            row[k] = max(P.log_comb_db(P.comb_peaks(f, s, o * rec.fr, 4)) for s in S)
        out.append(row)
    return out


def main():
    recs = list(D.iter_cwru(classes=("N", "B")))
    with Pool(8) as pool:
        rows = [r for sub in pool.map(one, recs) for r in sub]
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "results", "cwru_ball_order.csv"), index=False)
    pos = T[T.cls == "B"]
    neg = T[T.cls == "N"]
    print("ball windows %d, healthy windows %d" % (len(pos), len(neg)))
    for k in CAND:
        print("  %-14s  ball %.2f dB  healthy %.2f dB   AUC %.3f"
              % (k, pos[k].mean(), neg[k].mean(), P.auc(pos[k].values, neg[k].values)))


if __name__ == "__main__":
    main()
