"""XJTU-SY run-to-failure: does coarse quantisation move the alarm in time?

Each record (1.28 s, 25.6 kHz) is reduced to the distortion-invariant cyclic
index (max over sub-bands and over the three bearing orders, dB) and to the
record RMS.  Records are read once per bearing and cached, because the csv
files dominate the run time.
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
OUT = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "data", "xjtu_cache")
os.makedirs(CACHE, exist_ok=True)
FS = D.FS_XJTU
BANDS = P.make_bands(FS, width=2000, hop=1000, lo=1000, hi=12000)
BITS = [16, 4, 2, 1]


def probes(fr):
    return [D.XJTU_ORD["OR"] * fr, D.XJTU_ORD["IR"] * fr, 2 * D.XJTU_ORD["B"] * fr]


MAXREC = 400


def one_bearing(args):
    bearing, files, cond = args
    out = os.path.join(OUT, f"xjtu_{bearing}.csv")
    if os.path.exists(out):
        return pd.read_csv(out).to_dict("records")
    cf = os.path.join(CACHE, bearing + ".npy")
    if os.path.exists(cf):
        X = np.load(cf)
    else:
        X = np.stack([D.load_xjtu(f) for f in files]).astype(np.float32)
        np.save(cf, X)
    pr = probes(D.XJTU_COND[cond][0])
    rows = []
    stride = max(1, int(np.ceil(X.shape[0] / MAXREC)))
    for i in range(0, X.shape[0], stride):
        x = X[i].astype(float)
        x -= x.mean()
        rms = float(np.sqrt(np.mean(x ** 2)))
        for bits in BITS:
            A = 1.02 * float(np.max(np.abs(x)))
            y = P.quantize(x, bits, full_scale=A) * A if bits < 16 else x
            f, S = P.band_spectra(y, FS, BANDS, 32768)
            best = -np.inf
            for f0 in pr:
                for s in S:
                    best = max(best, P.log_comb_db(P.comb_peaks(f, s, f0, 4)))
            rows.append(dict(bearing=bearing, cond=cond, rec=i,
                             mode=D.XJTU_MODE[bearing], bits=bits, rms=rms, idx=best))
    pd.DataFrame(rows).to_csv(out, index=False)
    return rows


def main():
    jobs = []
    for cond in D.XJTU_COND:
        for bearing, files in D.xjtu_list(cond):
            jobs.append((bearing, files, cond))
    print(f"{len(jobs)} bearings", flush=True)
    with Pool(15) as pool:
        res = pool.map(one_bearing, jobs, chunksize=1)
    df = pd.DataFrame([r for sub in res for r in sub])
    df.to_csv(os.path.join(OUT, "xjtu_bits.csv"), index=False)
    print(df.groupby("bits").size().to_string())


if __name__ == "__main__":
    main()
