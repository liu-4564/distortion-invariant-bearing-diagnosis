"""XJTU-SY run-to-failure, uniform pass.

Indicators reduced from every record, so that the effect of bit depth on *alarm
time* can be compared between the proposed index and a conventional one:

  idx       -- max over sub-bands and over the three bearing orders of the comb
               statistic (6), dB.  This is the detector used in Section 6.5.
  L{OR,IR,B}-- the same statistic for a single order, *median* over the ten
               sub-bands, dB.  Replacing the maximum by the median removes the
               order-statistics tail of a max over thirty noisy estimates, which
               matters for a trend but not for a two-class decision.
  idx_med   -- max(LOR, LIR, LB), i.e. order-agnostic but band-robust.
  kurt      -- max over the same sub-bands of the band kurtosis, i.e. the
               band-selected envelope kurtosis that Section 6.5 compares against.

Records are subsampled with a single stride so that every bearing contributes at
most MAXREC points and the record sets of all indicators coincide exactly.
`nrec` is the true number of records in the run, used to express time as a
fraction of life.
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import hilbert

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
MAXREC = 400
NFFT = 32768


def probes(fr):
    return (("OR", D.XJTU_ORD["OR"] * fr),
            ("IR", D.XJTU_ORD["IR"] * fr),
            ("B", 2 * D.XJTU_ORD["B"] * fr))


def spectra_and_kurt(x, order=4):
    """One filter pass per band: normalised envelope spectrum and band kurtosis."""
    f, S, k = None, [], []
    for lo, hi in BANDS:
        b = P.bandpass(x, lo, hi, FS, order)
        k.append(P.kurt(b))
        env = np.abs(hilbert(b))
        f, s = P.nes(env, NFFT, FS)
        S.append(s)
    return f, np.asarray(S), float(np.max(k))


def one_bearing(args):
    bearing, files, cond = args
    out = os.path.join(OUT, f"rul_{bearing}.csv")
    if os.path.exists(out):
        return
    cf = os.path.join(CACHE, bearing + ".npy")
    if os.path.exists(cf):
        X = np.load(cf)
    else:
        X = np.stack([D.load_xjtu(f) for f in files]).astype(np.float32)
        np.save(cf, X)
    nrec = int(X.shape[0])
    pr = probes(D.XJTU_COND[cond][0])
    stride = max(1, int(np.ceil(nrec / MAXREC)))
    rows = []
    for i in range(0, nrec, stride):
        x = X[i].astype(float)
        x -= x.mean()
        rms = float(np.sqrt(np.mean(x ** 2)))
        for bits in BITS:
            if bits < 16:
                A = 1.02 * float(np.max(np.abs(x)))
                y = P.quantize(x, bits, full_scale=A) * A
            else:
                y = x
            f, S, k = spectra_and_kurt(y)
            cell = {}
            best = -np.inf
            for tag, f0 in pr:
                L = [P.log_comb_db(P.comb_peaks(f, s, f0, 4)) for s in S]
                cell["L" + tag] = float(np.median(L))
                best = max(best, max(L))
            cell["idx"] = best
            cell["idx_med"] = max(cell["LOR"], cell["LIR"], cell["LB"])
            cell["kurt"] = k
            rows.append(dict(bearing=bearing, cond=cond, rec=i, nrec=nrec,
                             mode=D.XJTU_MODE[bearing], bits=bits,
                             rms=rms, **cell))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{bearing}: {nrec} records, stride {stride}", flush=True)


def main():
    jobs = []
    for cond in D.XJTU_COND:
        for bearing, files in D.xjtu_list(cond):
            jobs.append((bearing, files, cond))
    print(f"{len(jobs)} bearings", flush=True)
    with Pool(15) as pool:
        pool.map(one_bearing, jobs, chunksize=1)
    frames = []
    for cond in D.XJTU_COND:
        for bearing, _ in D.xjtu_list(cond):
            p = os.path.join(OUT, f"rul_{bearing}.csv")
            if os.path.exists(p):
                frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(OUT, "xjtu_rul.csv"), index=False)
    print(df.groupby("bits").size().to_string())


if __name__ == "__main__":
    main()
