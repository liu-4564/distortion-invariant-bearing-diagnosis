"""CWRU experiment: acquisition distortions versus diagnostic statistics.

Every window x every condition is reduced to
  * the per-sub-band harmonic peak-to-floor level L (dB) at the three bearing
    orders -- this is the quantity a distortion-invariant detector uses, and
    selecting its maximum over sub-bands is the coherence-domain analogue of
    the kurtogram;
  * the per-sub-band kurtosis, i.e. the quantity the kurtogram maximises;
  * the same level evaluated in the band chosen by a fast kurtogram.

Two impairment families are swept in separate runs:
  mode=bits  uniform quantisation at b bits (b = 1 ... 16)
  mode=clip  hard clipping at a back-off from the signal RMS
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdata as D
import bdsp as P

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "results")
WIN, HOP, NFFT = 8192, 8192, 16384
BANDS = P.make_bands(D.FS_CWRU, width=1000, hop=500, lo=800, hi=5500)
NH = 4
BITS = [1, 2, 3, 4, 5, 6, 8, 12, 16]
SNRS = [None, 0.0, -10.0]
BACKOFFS = [12.0, 6.0, 3.0, 0.0, -3.0]


def probes(rec):
    fr = rec.fr
    return {"or": D.ORDERS["OR"] * fr, "ir": D.ORDERS["IR"] * fr,
            "b": 2 * D.ORDERS["B"] * fr}


def conditions(mode):
    if mode == "bits":
        return [dict(bits=b, clip=None, snr=s) for b in BITS for s in SNRS]
    return [dict(bits=16, clip=c, snr=s) for c in BACKOFFS for s in SNRS]


def one_file(rec, n_win, conds, seed=0):
    rng = np.random.default_rng(seed)
    x_all, fs = rec.x, rec.fs
    nmax = max(1, (x_all.size - WIN) // HOP + 1)
    starts = np.linspace(0, nmax - 1, min(n_win, nmax)).round().astype(int) * HOP
    pr = probes(rec)
    rows = []
    for w, s0 in enumerate(starts):
        x0 = x_all[s0:s0 + WIN]
        for snr in sorted({c["snr"] for c in conds}, key=lambda v: (v is not None, v)):
            xin = x0 if snr is None else P.add_noise(x0, snr, rng)
            for c in [q for q in conds if q["snr"] == snr]:
                if c["clip"] is not None:
                    y = P.saturate(xin, c["clip"])
                elif c["bits"] < 16:
                    A = 1.02 * np.max(np.abs(xin))
                    y = P.quantize(xin, c["bits"], 0.0, rng, full_scale=A) * A
                else:
                    y = xin
                row = dict(file=rec.name, cls=rec.cls, sev=rec.severity,
                           load=rec.load, rpm=rec.rpm, win=w,
                           bits=c["bits"], clip=-99 if c["clip"] is None else c["clip"],
                           snr=-99 if snr is None else snr)
                f, S = P.band_spectra(y, fs, BANDS, NFFT)
                L, ACC = {}, {}
                for key, f0 in pr.items():
                    PK = []
                    for bi, s in enumerate(S):
                        p = P.comb_peaks(f, s, f0, NH)
                        PK.append(p)
                        L[f"L{bi}_{key}"] = P.log_comb_db(p)
                    with np.errstate(invalid="ignore"):
                        pm = np.nanmean(np.array(PK), axis=0)     # band-averaged
                    for j in range(NH):
                        row[f"P{key}{j+1}"] = float(10 * np.log10(max(pm[j], 1e-9)))
                    row[f"Lavg_{key}"] = P.log_comb_db(pm)
                row.update(L)
                for bi, (lo, hi) in enumerate(BANDS):
                    row[f"k{bi}"] = P.kurt(P.bandpass(y, lo, hi, fs))
                row["kurt_td"] = P.kurt(y)
                band, _ = P.fast_kurtogram(y, fs)
                row["kg_lo"], row["kg_hi"] = band if band else (np.nan, np.nan)
                if band:
                    f2, S2 = P.band_spectra(y, fs, [band], NFFT)
                    for key, f0 in pr.items():
                        row[f"kgL_{key}"] = P.log_comb_db(P.comb_peaks(f2, S2[0], f0, NH))
                row["rms"] = float(np.sqrt(np.mean(y ** 2)))
                rows.append(row)
    return rows


def worker(args):
    stem, cls, sev, load, n_win, conds = args
    rec = D.Record(D.load_cwru(stem), D.FS_CWRU, cls, sev, load, D.RPM[load], stem)
    return one_file(rec, n_win, conds, seed=int(stem) % 9973)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="bits", choices=["bits", "clip"])
    ap.add_argument("--windows", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    conds = conditions(a.mode)
    jobs = []
    for stem, cls, sev, load in D.CWRU_TABLE:
        n = a.windows or (36 if cls == "N" else 14)
        jobs.append((stem, cls, sev, load, n, conds))
    t0 = time.time()
    with Pool(10) as pool:
        res = pool.map(worker, jobs, chunksize=1)
    df = pd.DataFrame([r for sub in res for r in sub])
    path = os.path.join(OUT, f"cwru_{a.mode}.csv")
    df.to_csv(path, index=False)
    print(f"[{a.mode}] {len(df)} rows x {df.shape[1]} cols -> {path} "
          f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
