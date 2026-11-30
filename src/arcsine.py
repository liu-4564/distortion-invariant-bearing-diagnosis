"""The one-bit channel: Van Vleck's arcsine law, and gain invariance.

Two questions the first-order model cannot answer.

1. At b = 1 the map is g(x) = (A/2) sign(x).  For a locally Gaussian x with
   normalised autocorrelation r(tau), Van Vleck's law gives
       E[sign x(t) sign x(t+tau)] = (2/pi) arcsin r(tau),
   so the second-order structure of the one-bit record -- and therefore
   everything a linear post-filter can read from it -- is a function of r
   alone.  r does not depend on the local level, only on the local spectral
   shape.  This script measures how well that law holds on real windows.

2. Because sign(.) is exactly scale invariant, the one-bit statistic cannot
   depend on the gain at all, whereas a 4-bit statistic does.  The sweep
   quantifies both.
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
FS = D.FS_CWRU
WIN = 8192
NFFT = 16384
BAND = (2000.0, 4000.0)
BANDS = P.make_bands(FS, 1000.0, 500.0, 800.0, 5500.0)
NH = 4
LAGS = 24


def acorr(x, lags=LAGS):
    x = x - x.mean()
    n = 1 << int(np.ceil(np.log2(2 * x.size)))
    X = np.fft.rfft(x, n)
    c = np.fft.irfft(np.abs(X) ** 2, n)[: lags + 1]
    return c / c[0]


def arcsine_row(x):
    """Van Vleck at the limiter itself: R of sign(x) against (2/pi) arcsin r_x.

    Both quantities are taken before any filtering, which is where the identity
    holds exactly for Gaussian x.  Whatever the filter bank does afterwards is a
    linear functional of this autocorrelation.
    """
    x = x - x.mean()
    r = acorr(x)
    A = 1.02 * np.max(np.abs(x))
    y = P.quantize(x, 1, 0.0, None, full_scale=A) * A
    # the limiter has no DC path in the model but does in practice when the
    # marginal is asymmetric; the band-pass removes it, so remove it here too
    y = y - y.mean()
    ry = acorr(y)
    pred = (2.0 / np.pi) * np.arcsin(np.clip(r, -1, 1))
    return r, ry, pred


def gauss_noise(seed=0, n=WIN, fc=420.0):
    """Gaussian noise with a correlation time short enough that r(tau) sweeps
    the whole range over the lags used here.  Any Gaussian spectrum satisfies
    the law, so this is the cleanest way to display it."""
    from scipy.signal import butter, filtfilt
    rng = np.random.default_rng(seed)
    b, a = butter(2, fc / (FS / 2), "low")
    return filtfilt(b, a, rng.standard_normal(n + 256))[128:-128]


def vanvleck():
    rows = []
    # real fault windows
    n = 0
    for stem, cls, sev, load in D.CWRU_TABLE:
        if cls not in ("OR", "IR"):
            continue
        rec = D.Record(D.load_cwru(stem), FS, cls, sev, load, D.RPM[load], stem)
        nmax = rec.x.size // WIN
        for i in range(min(5, nmax)):
            x = rec.x[i * WIN:(i + 1) * WIN]
            r, ry, pred = arcsine_row(x)
            rows.append(dict(src="CWRU %s" % cls, r=r[1:], ry=ry[1:], pred=pred[1:]))
            n += 1
        if n >= 40:
            break
    for name, gen in (("Gaussian noise", gauss_noise), ("transient train", T.burst_train)):
        for s in range(4):
            x = gen(seed=s)[:WIN]
            r, ry, pred = arcsine_row(x)
            rows.append(dict(src=name, r=r[1:], ry=ry[1:], pred=pred[1:]))

    out = []
    for src in sorted({d["src"] for d in rows}):
        ry = np.concatenate([d["ry"] for d in rows if d["src"] == src])
        pr = np.concatenate([d["pred"] for d in rows if d["src"] == src])
        err = np.abs(ry - pr)
        out.append(dict(src=src, n_lag=ry.size, med_err=float(np.median(err)),
                        p99_err=float(np.quantile(err, 0.99)),
                        corr=float(np.corrcoef(ry, pr)[0, 1] ** 2)))
        print(f"{src:18s} median |err| {np.median(err):.4f}  p99 {np.quantile(err,0.99):.4f}"
              f"  r2 {np.corrcoef(ry, pr)[0,1]**2:.4f}")
    pd.DataFrame(out).to_csv(os.path.join(HERE, "results", "arcsine.csv"), index=False)

    np.savez(os.path.join(HERE, "results", "arcsine_points.npz"),
             cwru_ry=np.concatenate([d["ry"] for d in rows if d["src"].startswith("CWRU")]),
             cwru_pred=np.concatenate([d["pred"] for d in rows if d["src"].startswith("CWRU")]),
             gauss_ry=np.concatenate([d["ry"] for d in rows if d["src"] == "Gaussian noise"]),
             gauss_pred=np.concatenate([d["pred"] for d in rows if d["src"] == "Gaussian noise"]),
             burst_ry=np.concatenate([d["ry"] for d in rows if d["src"] == "transient train"]),
             burst_pred=np.concatenate([d["pred"] for d in rows if d["src"] == "transient train"]))

    gain()


def gain():
    # ---------------------------------------------------------------- gain
    print("\ngain sweep: comb level against input level, full scale fixed")
    scales = (1.0, 0.5, 0.2)
    gain_rows = []
    for bits in (1, 2, 3, 4, 8, 16):
        vals = {s: [] for s in scales}
        cnt = 0
        for stem, cls, sev, load in D.CWRU_TABLE:
            if cls != "OR":
                continue
            rec = D.Record(D.load_cwru(stem), FS, cls, sev, load, D.RPM[load], stem)
            f0 = D.ORDERS["OR"] * rec.fr
            for i in range(min(5, rec.x.size // WIN)):
                x = rec.x[i * WIN:(i + 1) * WIN]
                A0 = 1.02 * np.max(np.abs(x))
                for s in scales:
                    xa = s * x
                    y = P.quantize(xa, bits, 0.0, None, full_scale=A0) * A0 if bits < 16 else xa
                    f, S = P.band_spectra(y, FS, BANDS, NFFT)
                    vals[s].append(max(P.log_comb_db(P.comb_peaks(f, ss, f0, NH)) for ss in S))
                cnt += 1
            if cnt >= 20:
                break
        med = {s: float(np.median(vals[s])) for s in scales}
        dl = {s: med[s] - med[1.0] for s in scales}
        print(f"  b={bits:2d}  L(1.00)={med[1.0]:5.2f}  "
              f"L(0.50)={med[0.5]:5.2f} ({dl[0.5]:+5.2f})  "
              f"L(0.20)={med[0.2]:5.2f} ({dl[0.2]:+5.2f})")
        for sc in scales:
            gain_rows.append(dict(bits=bits, scale=sc, L=med[sc], dL=dl[sc]))
    pd.DataFrame(gain_rows).to_csv(os.path.join(HERE, "results", "arcsine_gain.csv"),
                                   index=False)

    channels()
    envelope_tracks()


def channel_tracks(x, fs, blk=60):
    """Local amplitude against local zero-crossing density, same blocks."""
    A = 1.02 * np.max(np.abs(x))
    y = P.quantize(x, 1, 0.0, None, full_scale=A) * A
    n = (x.size // blk) * blk
    xr = x[:n].reshape(-1, blk)
    yr = y[:n].reshape(-1, blk)
    rms = np.sqrt((xr ** 2).mean(1))
    zc = (np.diff(np.sign(yr), axis=1) != 0).mean(1)
    return rms, zc


def channels():
    """Correlation between the two channels, over outer-race windows."""
    cs, keep = [], None
    cnt = 0
    for stem, cls, sev, load in D.CWRU_TABLE:
        if cls != "OR":
            continue
        rec = D.Record(D.load_cwru(stem), FS, cls, sev, load, D.RPM[load], stem)
        for i in range(min(5, rec.x.size // WIN)):
            x = rec.x[i * WIN:(i + 1) * WIN]
            rms, zc = channel_tracks(x, FS)
            cs.append(float(np.corrcoef(rms, zc)[0, 1]))
            if keep is None:
                keep = dict(t=np.arange(rms.size) * 60 / FS * 1e3, rms=rms / rms.mean(),
                            zc=zc / zc.mean(), f_rep=float(D.ORDERS["OR"] * rec.fr))
            cnt += 1
        if cnt >= 20:
            break
    print("\nchannel tracks: corr(local RMS, one-bit zero-crossing rate)")
    print("  median %.3f  range %.3f..%.3f  (n=%d)"
          % (np.median(cs), np.min(cs), np.max(cs), len(cs)))
    np.savez(os.path.join(HERE, "results", "channel_tracks.npz"), **keep)


def envelope_tracks(band=(2000.0, 4000.0), blk=6):
    """Squared envelope of the same window at 16 bits and at one bit."""
    from scipy.signal import hilbert
    cs, keep = [], None
    cnt = 0
    for stem, cls, sev, load in D.CWRU_TABLE:
        if cls != "OR":
            continue
        rec = D.Record(D.load_cwru(stem), FS, cls, sev, load, D.RPM[load], stem)
        for i in range(min(5, rec.x.size // WIN)):
            x = rec.x[i * WIN:(i + 1) * WIN]
            A = 1.02 * np.max(np.abs(x))
            y = P.quantize(x, 1, 0.0, None, full_scale=A) * A
            e = []
            for v in (x, y):
                vb = P.bandpass(v, band[0], band[1], FS)
                ev = np.abs(hilbert(vb)) ** 2
                n = (ev.size // blk) * blk
                e.append(ev[:n].reshape(-1, blk).mean(1))
            cs.append(float(np.corrcoef(e[0], e[1])[0, 1]))
            if keep is None:
                keep = dict(t=np.arange(e[0].size) * blk / FS * 1e3,
                            e16=e[0] / np.median(e[0]), e1=e[1] / np.median(e[1]),
                            f_rep=float(D.ORDERS["OR"] * rec.fr))
            cnt += 1
        if cnt >= 20:
            break
    print("\nenvelope tracks: corr(16-bit envelope, one-bit envelope)")
    print("  median %.3f  range %.3f..%.3f  (n=%d)"
          % (np.median(cs), np.min(cs), np.max(cs), len(cs)))
    keep["med_corr"] = float(np.median(cs))
    np.savez(os.path.join(HERE, "results", "envelope_tracks.npz"), **keep)


if __name__ == "__main__":
    vanvleck()
