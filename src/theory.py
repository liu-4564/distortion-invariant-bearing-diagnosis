"""Theory side: the envelope transfer function of a memoryless distortion.

If, within an analysis band, the measurement is locally Gaussian with standard
deviation rho(t), a memoryless map g turns the local power into

    E[g(x)^2 | rho] = G(rho^2),        G(s) = E[g(sqrt(s) Z)^2],  Z ~ N(0,1)

so the envelope follows h(rho) = sqrt(G(rho^2)).  The *relative* modulation of
the envelope -- which is what the normalised envelope spectrum measures -- is
therefore scaled by

    eta(rho) = rho h'(rho) / h(rho),

equal to 1 for a linear acquisition and tending to 0 when the map saturates.
This module evaluates eta for a uniform quantiser and for a clipper, and runs
the synthetic control that separates amplitude modulation from a transient
train.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.stats import norm

_X, _W = hermegauss(60)
_W = _W / _W.sum()          # standard normal quadrature


def _gauss_expect(fun):
    return float(np.sum(_W * fun(_X)))


def quant_op(bits, A=1.0):
    if bits >= 17:
        return lambda z: z
    q = 2.0 * A / 2 ** bits

    def g(z):
        y = np.clip(z, -A + 1e-12, A - 1e-12)
        return (np.floor((y + A) / q) + 0.5) * q - A
    return g


def clip_op(A):
    return lambda z: np.clip(z, -A, A)


def env_transfer(op, rho, mu=0.3):
    """Envelope transfer of a memoryless operator.

    Returns h(rho) and the modulation transfer

        T = [h(rho(1+mu)) - h(rho(1-mu))] / (2 mu h(rho)),

    i.e. the relative envelope modulation that survives the operator per unit
    relative input modulation.  A finite difference in modulation depth is used
    instead of a derivative because a quantiser makes h a staircase, whose
    derivative is zero almost everywhere.
    """
    def h(r):
        return np.sqrt(max(_gauss_expect(lambda z: op(r * z) ** 2), 1e-300))
    h0 = h(rho)
    T = (h(rho * (1 + mu)) - h(max(rho * (1 - mu), 1e-12))) / (2 * mu * h0)
    return h0, T


# --- closed forms -----------------------------------------------------------
# A Gauss-Hermite rule is exact for a polynomial integrand and inaccurate for a
# staircase: its nodes are fixed, so bins break in and out of them as rho moves,
# which shows up as jitter in h and can even push eta above 1.  Both operators
# used here admit closed forms, so there is no reason to sample.

def h_quant(bits, rho, A=1.0):
    """h(rho) of the mid-rise quantiser, summed exactly over its bins."""
    rho = np.asarray(rho, float)
    if bits >= 17:
        return rho.copy()
    q = 2.0 * A / 2 ** bits
    m = np.arange(2 ** bits)
    lev = (m + 0.5) * q - A                    # output level of bin m
    edge = np.arange(2 ** bits + 1) * q - A    # bin boundaries, inside [-A, A]
    lo = edge[:-1]
    hi = edge[1:]
    p = (norm.cdf(np.multiply.outer(1.0 / rho, hi))
         - norm.cdf(np.multiply.outer(1.0 / rho, lo)))
    return np.sqrt(p @ (lev ** 2))


def eta_quant(bits, rho, mu=0.3, A=1.0):
    """Modulation transfer of the quantiser, exact in rho."""
    h0 = h_quant(bits, rho, A)
    hi = h_quant(bits, np.asarray(rho, float) * (1 + mu), A)
    lo = h_quant(bits, np.asarray(rho, float) * (1 - mu), A)
    return (hi - lo) / (2 * mu * h0)


def h_clip(rho, Ac, sigma_units=True):
    """h(rho) of the clipper, in closed form.

    E[min(rho Z, Ac)^2] = rho^2 [2 Phi(a) - 1 - 2 a phi(a)] + 2 Ac^2 (1 - Phi(a))
    with a = Ac/rho.
    """
    rho = np.asarray(rho, float)
    a = Ac / rho
    inside = 2 * norm.cdf(a) - 1 - 2 * a * norm.pdf(a)
    return np.sqrt(rho ** 2 * inside + 2 * Ac ** 2 * (1 - norm.cdf(a)))


def eta_clip(backoff_db, mu=0.3):
    """Modulation transfer of a clipper at the given back-off, relative to a
    linear acquisition (sigma = 1)."""
    Ac = 10 ** (backoff_db / 20)
    r = 1.0
    return ((h_clip(r * (1 + mu), Ac) - h_clip(r * (1 - mu), Ac))
            / (2 * mu * h_clip(r, Ac)))


def predicted_attenuation_db(bits, sigma_over_A, mu=0.3):
    """Loss of harmonic level relative to a linear acquisition, dB."""
    e = eta_quant(bits, sigma_over_A, mu)
    return float(20 * np.log10(max(e, 1e-12)))


def clipping_attenuation_db(backoff_db, mu=0.3):
    """backoff in dB relative to sigma: Ac = sigma * 10**(backoff/20)."""
    return float(20 * np.log10(max(eta_clip(backoff_db, mu), 1e-12)))


# ------------------------------------------------------------- synthesis -----


def _bp(x, lo, hi, fs, order=4):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def burst_train(fs=12000.0, dur=1.0, f_rep=105.9, f_res=3500.0, zeta=0.05,
                jitter=0.01, snr_db=None, seed=0, amp_jitter=0.1):
    rng = np.random.default_rng(seed)
    n = int(fs * dur)
    t = np.arange(n) / fs
    T = 1.0 / f_rep
    x = np.zeros(n)
    k = 0
    while True:
        tk = k * T + rng.normal(0, jitter * T)
        if tk > dur:
            break
        i0 = max(0, int(tk * fs))       # the first impact can jitter before t = 0
        m = min(n - i0, int(0.02 * fs))
        if m > 0:
            tt = np.arange(m) / fs
            w = 2 * np.pi * f_res
            x[i0:i0 + m] += (1 + rng.normal(0, amp_jitter)) * \
                np.exp(-zeta * w * tt) * np.sin(w * tt)
        k += 1
    x += 0.02 * rng.standard_normal(n) * np.max(np.abs(x)) / 5
    if snr_db is not None:
        p = np.mean(x ** 2)
        x = x + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), n)
    return x


def am_signal(fs=12000.0, dur=1.0, f_mod=105.9, fc=(3000, 4000), mu=0.5,
              snr_db=None, seed=0):
    rng = np.random.default_rng(seed)
    n = int(fs * dur)
    t = np.arange(n) / fs
    c = _bp(rng.standard_normal(n), fc[0], fc[1], fs)
    c /= c.std()
    x = c * (1.0 + mu * np.cos(2 * np.pi * f_mod * t))
    if snr_db is not None:
        p = np.mean(x ** 2)
        x = x + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), n)
    return x


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bdsp as P

    print("predicted modulation attenuation 20log10(eta_b/eta_ref), dB")
    print("sigma/A |" + "".join(f"{b:>8d}b" for b in (1, 2, 3, 4, 6, 8, 12)))
    for s in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01):
        print(f"{s:7.2f} |" + "".join(f"{predicted_attenuation_db(b, s):9.1f}"
                                      for b in (1, 2, 3, 4, 6, 8, 12)))
    print("\npredicted clipping attenuation, dB")
    for bo in (12, 6, 3, 0, -3, -6):
        print(f"  backoff {bo:+3d} dB : {clipping_attenuation_db(bo):6.2f}")

    print("\nsynthetic control: level at the repetition frequency (dB)")
    bands = P.make_bands(12000, width=1000, hop=500, lo=800, hi=5500)
    for name, gen, f0 in (("burst train", burst_train, 105.9),
                          ("pure AM", am_signal, 105.9)):
        for snr in (None, 0.0, -10.0):
            line = f"  {name:12s} snr={str(snr):>5s} |"
            for bits in (16, 4, 2, 1):
                vals = []
                for seed in range(4):
                    x = gen(snr_db=snr, seed=seed)
                    A = 1.02 * np.max(np.abs(x))
                    y = P.quantize(x, bits, full_scale=A) * A if bits < 16 else x
                    f, S = P.band_spectra(y, 12000, bands, 16384)
                    vals.append(max(P.log_comb_db(P.comb_peaks(f, s, f0, 4)) for s in S))
                line += f" {bits}b:{np.mean(vals):6.1f}"
            print(line)
