"""Threshold-free comparison of the degradation curves across bit depths.

For every bearing, the residual trajectory at a coarse bit depth is compared with
the full-resolution trajectory record by record.  This measures whether coarse
quantisation changes the shape of the degradation curve, independently of any
threshold, which a first-crossing time is not.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(HERE, "results", "xjtu_rul.csv")).sort_values(["bearing", "bits", "rec"])
NVIS = 8
COLS = ["idx", "idx_med", "kurt", "rms"]


def res(g, col):
    v = g[col].values.astype(float)
    if col in ("kurt", "rms"):
        v = 20 * np.log10(np.maximum(v, 1e-12))
    return v - np.median(v[:NVIS])


rows = []
for (b, bits), g in d.groupby(["bearing", "bits"]):
    g = g.reset_index(drop=True)
    for c in COLS:
        rows.append(pd.DataFrame(dict(bearing=b, bits=bits, rec=g.rec.values, col=c,
                                      nrec=g["nrec"].iloc[0], mode=g["mode"].iloc[0],
                                      r=res(g, c))))
R = pd.concat(rows, ignore_index=True)

out = []
for c in COLS:
    for b, g in R[R.col == c].groupby("bearing"):
        ref = g[g.bits == 16].set_index("rec").r
        if ref.size < 10:
            continue
        rec = dict(col=c, bearing=b, mode=g["mode"].iloc[0],
                   trend16=spearmanr(ref.index.values, ref.values).correlation,
                   range16=ref.max() - ref.median())
        for bits in (4, 2, 1):
            s = g[g.bits == bits].set_index("rec").r
            common = ref.index.intersection(s.index)
            rec[f"rho{bits}"] = spearmanr(ref.loc[common].values, s.loc[common].values).correlation
            rec[f"mad{bits}"] = float(np.median(np.abs(s.loc[common].values - ref.loc[common].values)))
            rec[f"trend{bits}"] = spearmanr(common.values, s.loc[common].values).correlation
        out.append(rec)
T = pd.DataFrame(out)
T.to_csv(os.path.join(HERE, "results", "xjtu_trajectory.csv"), index=False)

pd.set_option("display.width", 200)
for c in COLS:
    s = T[T.col == c]
    print(f"=== {c}  (n = {len(s)} bearings)")
    print("  trend with life:      16 bit %+.2f   4 bit %+.2f   2 bit %+.2f   1 bit %+.2f"
          % (s.trend16.median(), s.trend4.median(), s.trend2.median(), s.trend1.median()))
    print("  agreement with 16 bit:            rho4 %+.3f  rho2 %+.3f  rho1 %+.3f"
          % (s.rho4.median(), s.rho2.median(), s.rho1.median()))
    print("  median |delta| (dB):              mad4 %.2f  mad2 %.2f  mad1 %.2f"
          % (s.mad4.median(), s.mad2.median(), s.mad1.median()))
    print("  median |delta| as %% of 16-bit span: %.0f / %.0f / %.0f"
          % (100 * (s.mad4 / s.range16).median(), 100 * (s.mad2 / s.range16).median(),
             100 * (s.mad1 / s.range16).median()))
print()
print(T[["col", "bearing", "mode", "trend16", "rho4", "rho2", "rho1", "mad1"]].round(2).to_string(index=False))
