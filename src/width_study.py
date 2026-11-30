"""Sub-band width ablation, 16-bit acquisition, using the estimator of Section 4.1.

Table 6 of the manuscript compares four bank geometries on the same windows and
with the same estimator as every other table: band-pass, squared envelope,
normalised envelope spectrum, comb peak-to-floor ratio with a local guard ring,
then the maximum over bands.  Only the width and hop change.
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdata as D
import bdsp as P

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FS = D.FS_CWRU
WIN = 8192
NFFT = 16384
NH = 4
WIDTHS = [300, 500, 1000, 2000]
HOPS = {300: 150, 500: 250, 1000: 500, 2000: 1000}
PR = {"or": D.ORDERS["OR"], "ir": D.ORDERS["IR"], "b": 2 * D.ORDERS["B"]}


def worker(job):
    stem, cls, sev, load = job
    rec = D.Record(D.load_cwru(stem), FS, cls, sev, load, D.RPM[load], stem)
    fr = rec.rpm / 60.0
    n = min(36 if cls == "N" else 14, rec.x.size // WIN)
    banks = {w: P.make_bands(FS, width=w, hop=HOPS[w], lo=800, hi=5500) for w in WIDTHS}
    rows = []
    for i in range(n):
        x = rec.x[i * WIN:(i + 1) * WIN]
        for w in WIDTHS:
            f, S = P.band_spectra(x, FS, banks[w], NFFT)
            row = dict(file=stem, cls=cls, win=i, width=w, nband=len(banks[w]))
            for key, f0 in PR.items():
                L = [P.log_comb_db(P.comb_peaks(f, s, f0 * fr, NH)) for s in S]
                row[key] = float(np.max(L))
            rows.append(row)
    return rows


def main():
    jobs = [(s, c, v, l) for s, c, v, l in D.CWRU_TABLE]
    with Pool(12) as pool:
        res = pool.map(worker, jobs, chunksize=1)
    df = pd.DataFrame([r for sub in res for r in sub])
    df.to_csv(os.path.join(HERE, "results", "cwru_width.csv"), index=False)
    print(len(df), "rows")
    for w in WIDTHS:
        g = df[df.width == w]
        h0 = g[g.cls == "N"]
        out = [f"width={w:5d} bands={int(g.nband.iloc[0]):2d}"]
        for cls in ("OR", "IR", "B"):
            h1 = g[g.cls == cls]
            out.append(f"{cls} {P.auc(h1[cls.lower() if cls != 'OR' else 'or'].values, h0[cls.lower() if cls != 'OR' else 'or'].values):.3f}")
        print("  ".join(out))
    # blind, for reference
    for w in WIDTHS:
        g = df[df.width == w]
        s = g[["or", "ir", "b"]].max(axis=1)
        print(f"width={w:5d} blind AUC {P.auc(s[g.cls!='N'].values, s[g.cls=='N'].values):.3f}")


if __name__ == "__main__":
    main()
