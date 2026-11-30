"""Quantitative test of the envelope-transfer prediction on real records.

For each window the modulated quantity is the level of the fault harmonic in a
single analysis band.  The model predicts its attenuation from one measured
number per window, the in-band standard deviation relative to the converter
full scale, sigma/A.  No parameter is fitted.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdata as D
import bdsp as P
import theory as T

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAND = (2000.0, 4000.0)
BITS = [1, 2, 3, 4, 6, 8, 16]
KEYS = {"N": "OR", "OR": "OR", "IR": "IR", "B": "B"}
WIN = 8192


def main():
    rows = []
    for rec in D.iter_cwru(loads=(1, 2, 3)):
        n = min(6, rec.x.size // WIN)
        f0 = D.ORDERS[KEYS[rec.cls]] * rec.fr
        for i in range(n):
            x = rec.x[i * WIN:(i + 1) * WIN]
            A = 1.02 * np.max(np.abs(x))
            sig = np.std(P.bandpass(x, *BAND, rec.fs))
            for b in BITS:
                y = P.quantize(x, b, full_scale=A) * A if b < 16 else x
                f, S = P.nes(np.abs(__import__("scipy.signal", fromlist=["hilbert"]).hilbert(
                    P.bandpass(y, *BAND, rec.fs))), 16384, rec.fs)
                L = P.log_comb_db(P.comb_peaks(f, S, f0, 4))
                rows.append(dict(file=rec.name, cls=rec.cls, bits=b, L=L,
                                 sigma_over_A=sig / A))
    df = pd.DataFrame(rows)
    ref = df[df.bits == 16].set_index(["file", "bits"])
    out = []
    for _, r in df.iterrows():
        if r.bits == 16:
            continue
        L16 = df[(df.file == r.file) & (df.bits == 16)].L
        out.append(dict(file=r.file, cls=r.cls, bits=r.bits,
                        sigma_over_A=r.sigma_over_A,
                        meas=r.L - float(np.mean(L16)) if len(L16) else np.nan,
                        pred=T.predicted_attenuation_db(r.bits, r.sigma_over_A)))
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(HERE, "results", "theory_validation.csv"), index=False)
    print(o.groupby(["cls", "bits"]).agg(
        meas=("meas", "median"), pred=("pred", "median"),
        sig=("sigma_over_A", "median"), n=("meas", "size")).round(2).to_string())


if __name__ == "__main__":
    main()
