"""Signal-processing core: acquisition distortions, filter-bank envelope spectra,
detection statistics, and the classical baselines they are compared against.

Conventions
-----------
* Every distortion operator maps R -> R and is memoryless: y = g(x).
* Bands are given in Hz and are analysed with zero-phase Butterworth filters.
* A "normalized envelope spectrum" (NES) is the squared-envelope spectrum divided
  by a local robust floor, so that its noise floor is 1 and it is invariant to
  any per-band gain.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import kurtosis as _kurt

# --------------------------------------------------------------- operators ----


def bandpass(x, lo, hi, fs, order=4):
    nyq = fs / 2.0
    lo = max(lo, 1.0)
    hi = min(hi, 0.98 * nyq)
    sos = butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def quantize(x, bits, dither=0.0, rng=None, full_scale=None):
    """Uniform mid-rise quantizer with optional uniform dither (in LSB units)."""
    x = np.asarray(x, float)
    if bits >= 17:
        return x.copy()
    A = full_scale if full_scale is not None else np.max(np.abs(x)) + 1e-15
    y = x / A
    nlev = 2 ** bits
    q = 2.0 / nlev
    if dither and rng is not None:
        y = y + rng.uniform(-0.5, 0.5, y.size) * q * dither
    y = np.clip(y, -1 + 1e-12, 1 - 1e-12)
    return (np.floor((y + 1.0) / q) + 0.5) * q - 1.0


def saturate(x, backoff_db, soft=False):
    """Clip at A = rms*10^(backoff/20); backoff 0 dB => clipping at 1 sigma."""
    x = np.asarray(x, float)
    A = x.std() * 10 ** (backoff_db / 20.0)
    if soft:
        return A * np.tanh(x / A)
    return np.clip(x, -A, A)


def add_noise(x, snr_db, rng):
    p = np.mean(x ** 2)
    n = rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), x.size)
    return x + n


def kurt(x):
    return float(_kurt(x, fisher=False))


# ---------------------------------------------------------- envelope spectra --


def nes(env, nfft, fs, floor_band=None):
    """Normalized squared-envelope spectrum.

    Returns (f, S) with S normalised by the median floor of ``floor_band``
    (default: everything), so that a white envelope spectrum has unit floor.
    """
    e = env - env.mean()
    w = np.hanning(e.size)
    S = np.abs(np.fft.rfft(e * w, n=nfft)) / e.size
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    if floor_band is None:
        lo, hi = 5.0, f[-1]
    else:
        lo, hi = floor_band
    m = (f >= lo) & (f <= hi)
    S = S / (np.median(S[m]) + 1e-30)
    return f, S


def make_bands(fs, width=1000.0, hop=500.0, lo=500.0, hi=None):
    hi = hi if hi is not None else 0.45 * fs
    out, c = [], lo + width / 2
    while c + width / 2 <= hi:
        out.append((c - width / 2, c + width / 2))
        c += hop
    return out


def band_spectra(x, fs, bands, nfft=8192, order=4):
    """NES of every sub-band; returns (f, S[K, nf])."""
    out, f = [], None
    for lo, hi in bands:
        b = bandpass(x, lo, hi, fs, order)
        env = np.abs(hilbert(b))
        f, S = nes(env, nfft, fs)
        out.append(S)
    return f, np.asarray(out)


def comb_peaks(f, S, f0, n_harm=4, tol_rel=0.012, guard_rel=0.12):
    """Peak heights at k*f0 divided by the local floor, k = 1..n_harm.

    Returns an array of length n_harm (NaN where the harmonic is out of band).
    Under H0 each entry is approximately the maximum of ~m unit-mean
    exponentials, i.e. close to 1 with a known upper tail.
    """
    out = np.full(n_harm, np.nan)
    if f0 <= 0:
        return out
    for j in range(1, n_harm + 1):
        fc = j * f0
        if fc > 0.9 * f[-1]:
            break
        tol = max(tol_rel * fc, 1.5 * (f[1] - f[0]))
        m = np.abs(f - fc) <= tol
        if not m.any():
            continue
        g = (np.abs(f - fc) <= guard_rel * fc) & ~(np.abs(f - fc) <= 2.2 * tol)
        if g.sum() < 8:
            continue
        out[j - 1] = S[m].max() / (np.median(S[g]) + 1e-30)
    return out


def fisher_stat(p):
    """Fisher combination of peak-to-floor ratios: F = -2 sum ln p.

    Under H0 with p ~ Exp(1) independently, F ~ chi2(2K).
    """
    p = p[~np.isnan(p)]
    p = np.maximum(p, 1e-9)
    return float(-2.0 * np.sum(np.log(p))), len(p)


def log_comb_db(p):
    """Mean harmonic peak-to-floor ratio expressed in dB.

    This is 10*log10 of the geometric mean of the p_j, i.e. the average height
    of the fault harmonics above the local envelope-spectrum floor.
    """
    p = p[~np.isnan(p)]
    if p.size == 0:
        return np.nan
    return float(10.0 * np.mean(np.log10(np.maximum(p, 1e-9))))


def signature(x, fs, f_fault, bands, nfft=8192, n_harm=4):
    """Band-averaged cyclic signature: mean NES peak-to-floor over the bank."""
    f, S = band_spectra(x, fs, bands, nfft)
    P = np.array([comb_peaks(f, s, f_fault, n_harm) for s in S])   # (K, J)
    with np.errstate(invalid="ignore"):
        return np.nanmean(P, axis=0)                              # (J,)


# --------------------------------------------------------------- baselines ----


def fast_kurtogram(x, fs, levels=6, nfft=1024):
    """Spectral-kurtosis kurtogram (STFT based, dyadic window lengths).

    Returns (best_band, sk_map) where sk_map is a list of (lo, hi, sk).
    """
    best, best_sk, rows = None, -np.inf, []
    for lv in range(1, levels + 1):
        nw = 2 ** (lv + 6)
        if nw > x.size:
            break
        hop = nw // 2
        nseg = (x.size - nw) // hop + 1
        if nseg < 8:
            break
        w = np.hanning(nw)
        idx = np.arange(nw)[None, :] + hop * np.arange(nseg)[:, None]
        X = np.fft.rfft(x[idx] * w, axis=1)
        P = np.abs(X) ** 2
        P = P[:, 1:]
        f = np.fft.rfftfreq(nw, 1 / fs)[1:]
        # envelope of each narrow band ~ sum of P over a dyadic block
        nb = 2 ** lv
        edges = np.linspace(0, f.size, nb + 1).astype(int)
        for i in range(nb):
            if edges[i + 1] - edges[i] < 2:
                continue
            e = P[:, edges[i]:edges[i + 1]].sum(axis=1)
            sk = np.mean(e ** 2) / (np.mean(e) ** 2) - 2.0
            lo, hi = f[edges[i]], f[edges[i + 1] - 1]
            rows.append((lo, hi, float(sk)))
            if sk > best_sk:
                best_sk, best = sk, (lo, hi)
    return best, rows


def kurtogram_statistic(x, fs, f_fault, nfft=8192, n_harm=4):
    """Detector built the classical way: kurtogram band -> envelope spectrum."""
    band, _ = fast_kurtogram(x, fs)
    if band is None:
        band = (1000.0, 4000.0)
    f, S = band_spectra(x, fs, [band], nfft)
    return comb_peaks(f, S[0], f_fault, n_harm), band


# ------------------------------------------------------------------ utils -----


def auc(pos, neg):
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if pos.size == 0 or neg.size == 0:
        return np.nan
    v = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(v, kind="mergesort"), kind="mergesort") + 1.0
    # average ranks for ties
    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    i = 0
    while i < sv.size:
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = r[order[i:j + 1]].mean()
        i = j + 1
    return float((r[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))
