"""Ablations: dither, harmonic count, sub-band width, segment averaging,
and the stability of the coherence-selected band."""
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
FS = D.FS_CWRU
WIN = 8192
BANDS = P.make_bands(FS, 1000, 500, 800, 5500)
KEYS = {"N": "OR", "OR": "OR", "IR": "IR", "B": "B"}


def stat_bank(x, bands, nh=4, nseg=1, nfft=16384):
    """max over bands of the comb level, for each of the three orders."""
    out = {}
    pr = {"or": D.ORDERS["OR"], "ir": D.ORDERS["IR"], "b": 2 * D.ORDERS["B"]}
    best = {k: -np.inf for k in pr}
    bestband = {k: -1 for k in pr}
    for bi, (lo, hi) in enumerate(bands):
        b = P.bandpass(x, lo, hi, FS)
        env = np.abs(hilbert(b))
        env = env - env.mean()
        if nseg == 1:
            S = np.abs(np.fft.rfft(env * np.hanning(env.size), n=nfft)) / env.size
            f = np.fft.rfftfreq(nfft, 1 / FS)
        else:
            L = int(env.size / (1 + (nseg - 1) / 2))
            hop = (env.size - L) // max(nseg - 1, 1)
            acc, f = None, None
            for i in range(nseg):
                seg = env[int(i * hop):int(i * hop) + L]
                if seg.size < L:
                    continue
                Sp = np.abs(np.fft.rfft(seg * np.hanning(L), n=nfft)) / L
                acc = Sp if acc is None else acc + Sp
                f = np.fft.rfftfreq(nfft, 1 / FS)
            S = acc / nseg
        S = S / (np.median(S[(f > 5)]) + 1e-30)
        for k, o in pr.items():
            v = P.log_comb_db(P.comb_peaks(f, S, o * (x_fr / 60.0), nh))
            if v > best[k]:
                best[k], bestband[k] = v, bi
    out.update({("L", k): best[k] for k in pr})
    out.update({("band", k): bestband[k] for k in pr})
    return out


x_fr = 1750.0  # set per record below


def worker(args):
    stem, cls, sev, load = args
    global x_fr
    rec = D.Record(D.load_cwru(stem), FS, cls, sev, load, D.RPM[load], stem)
    x_fr = rec.rpm
    rows = []
    n = min(10, rec.x.size // WIN)
    for i in range(n):
        x = rec.x[i * WIN:(i + 1) * WIN]
        A = 1.02 * np.max(np.abs(x))
        for bits in (16, 8, 4, 2, 1):
            for dith in (0.0, 1.0):
                if dith and bits == 1:
                    continue
                y = P.quantize(x, bits, dith, np.random.default_rng(i), full_scale=A) * A \
                    if bits < 16 else x
                for nh in (3, 4, 6):
                    r = stat_bank(y, BANDS, nh=nh)
                    for k in ("or", "ir", "b"):
                        rows.append(dict(file=stem, cls=cls, win=i, bits=bits,
                                         dith=dith, nh=nh, key=k, L=r[("L", k)],
                                         band=r[("band", k)]))
    return rows


def main():
    jobs = [(s, c, v, l) for s, c, v, l in D.CWRU_TABLE]
    with Pool(12) as pool:
        res = pool.map(worker, jobs, chunksize=1)
    df = pd.DataFrame([r for sub in res for r in sub])
    p = os.path.join(HERE, "results", "ablations.csv")
    df.to_csv(p, index=False)
    print(len(df), "rows ->", p)

    # detection AUC blind: max over probes
    g = df.groupby(["file", "cls", "win", "bits", "dith", "nh"]).L.max().reset_index()
    for nh in (3, 4, 6):
        for dith in (0.0, 1.0):
            s = g[(g.nh == nh) & (g["dith"] == dith)]
            h0 = s[s.cls == "N"]
            h1 = s[s.cls != "N"]
            if len(h0) < 8:
                continue
            line = f"nh={nh} dith={dith:.0f} |"
            for b in (16, 8, 4, 2, 1):
                a = P.auc(h1[h1.bits == b].L, h0[h0.bits == b].L)
                line += f" b{b}:{a:.3f}"
            print(line)
    # band stability for the true order
    TRUE = {"OR": "or", "IR": "ir", "B": "b"}
    sub = df[df.nh == 4]
    sub = sub[[TRUE.get(c) == k for c, k in zip(sub.cls, sub.key)]]
    print("\ncoherence-selected band index (median) for the true order")
    print(sub[sub.cls != "N"].groupby(["bits", "dith"]).band.median().to_string())


if __name__ == "__main__":
    main()
