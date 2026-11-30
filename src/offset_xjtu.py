"""How far are the fault harmonics from where the nominal orders put them?

Section 6.8 attributes part of the low detection count on XJTU-SY to a speed
mismatch that smears a four-harmonic comb.  This measures it instead of asserting
it: for each outer- and inner-race bearing, at the end of its life, the comb score
is evaluated on a grid of centre orders around the nominal one, in the sub-band
where the nominal comb scores highest.  Reported are the relative offset of the
arg-max, the gain from re-centring, and the width of the family in resolution
cells of a 1.28 s record.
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
RES = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "data", "xjtu_cache")
FS = D.FS_XJTU
BANDS = P.make_bands(FS, 2000, 1000, 1000, 12000)
NFFT = 32768
NH = 4
GRID = np.arange(0.80, 1.2001, 0.01)     # relative offset of the comb centre


def one(args):
    bearing, cond, nrec = args
    mode = D.XJTU_MODE[bearing]
    if mode == "CAGE":
        return []
    X = np.load(os.path.join(CACHE, bearing + ".npy"))
    fr = D.XJTU_COND[cond][0]
    o0 = D.XJTU_ORD[mode]
    out = []
    for f in (0.92, 0.96, 1.00):
        i = int(f * (X.shape[0] - 1))
        x = X[i].astype(float)
        x -= x.mean()
        spec = []
        for lo, hi in BANDS:
            b = P.bandpass(x, lo, hi, FS, 4)
            env = np.abs(hilbert(b))
            spec.append(P.nes(env, NFFT, FS))
        # the band in which the nominal comb already scores best: the nominal
        # detector gets the benefit of the doubt before the offset is measured
        s0 = [P.log_comb_db(P.comb_peaks(fr_, S, o0 * fr, NH)) for fr_, S in spec]
        k = int(np.argmax(s0))
        f_ax, S = spec[k]
        sc = np.array([P.log_comb_db(P.comb_peaks(f_ax, S, o0 * fr * g, NH)) for g in GRID])
        j = int(np.argmax(sc))
        best = sc[j]
        peak = best
        half = GRID[sc >= peak - 3.0]
        out.append(dict(bearing=bearing, mode=mode, frac=f, band=BANDS[k],
                        s_nominal=s0[k], s_best=best, gain=best - s0[k],
                        offset_pct=100 * (GRID[j] - 1.0),
                        width_pct=100 * (half.max() - half.min()) if half.size else np.nan,
                        width_hz=(half.max() - half.min()) * o0 * fr if half.size else np.nan,
                        res_hz=1.0 / (X.shape[1] / FS)))
    return out


def main():
    d = pd.read_csv(os.path.join(RES, "xjtu_rul.csv"))
    jobs = []
    for b, g in d.drop_duplicates("bearing").set_index("bearing").iterrows():
        jobs.append((b, g["cond"], int(g["nrec"])))
    with Pool(6) as pool:
        res = [r for sub in pool.map(one, jobs) for r in sub]
    T = pd.DataFrame(res)
    T["width_cells"] = T.width_hz / T.res_hz
    T.to_csv(os.path.join(RES, "xjtu_offset.csv"), index=False)
    pd.set_option("display.width", 200)
    print(T.round(2).to_string(index=False))
    print()
    print("n bearing-records:", len(T))
    print("median offset      %+.1f %% of the nominal order" % T.offset_pct.median())
    print("offset / tolerance  %.1f x  (tolerance is 1.2 %%)" % (abs(T.offset_pct.median()) / 1.2))
    print("median gain from re-centring %.2f dB  (range %.2f to %.2f)"
          % (T.gain.median(), T.gain.min(), T.gain.max()))
    print("median family width %.1f Hz = %.1f resolution cells of %.2f Hz"
          % (T.width_hz.median(), T.width_cells.median(), T.res_hz.iloc[0]))


if __name__ == "__main__":
    main()
