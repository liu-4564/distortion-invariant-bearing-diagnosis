"""Supplementary S1: the criterion tested where the ground truth is known.

The manuscript tests (8) on measured records, where the modulation depth, the
resonance and the in-band noise floor are not known independently.  Here the
fault is synthesised: a periodic impact train at 107.4 Hz exciting a 3.5 kHz
resonance, riding on a band-limited noise floor of the same power, against a
healthy record that is the noise floor alone.  Three questions are answered with
the truth in hand.

  (a) Does (8) predict the loss of the comb level?  The measured loss is
      compared with 20 log10 eta(rho0, mu), both taken from the clean record.
  (b) Does that loss matter for detection?  AUC of the comb level and of band
      kurtosis against bit depth, on the same records.
  (c) What happens to the kurtosis of the carrier as the converter coarsens?

Run:  python src/supp_synth.py
Writes results/supp_synth.csv and figs/supp_s1.png
"""
from __future__ import annotations

import csv
import os

import numpy as np
from scipy.signal import hilbert

import bdsp as P
from theory import burst_train, predicted_attenuation_db

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figs")

FS = 12000.0
N = int(FS)
F_REP = 107.4          # outer-race order 3.5848 x 29.95 Hz
F_RES = 3500.0
BAND = (2000.0, 4000.0)
BITS = (1, 2, 3, 4, 6, 8, 16)
SEEDS = range(40)
#: noise floor as a multiple of the burst rms, in the analysis band
FLOORS = (1.0, 2.0, 4.0)


def make_pair(seed, floor):
    """Faulty record and a healthy record of the same band-limited power."""
    rng = np.random.default_rng(seed)
    burst = burst_train(fs=FS, dur=1.0, f_rep=F_REP, f_res=F_RES,
                        jitter=0.01, snr_db=None, seed=seed)
    nb = P.bandpass(rng.standard_normal(N), BAND[0], BAND[1], FS)
    nb *= np.std(burst) / np.std(nb)
    x = burst + floor * nb
    h = P.bandpass(rng.standard_normal(N), BAND[0], BAND[1], FS)
    h *= np.std(x) / np.std(h)
    return x, h


def comb_level(x):
    f, S = P.band_spectra(x, FS, [BAND], nfft=8192, order=4)
    return P.log_comb_db(P.comb_peaks(f, S[0], F_REP, n_harm=4))


def band_kurt(x):
    return P.kurt(P.bandpass(x, BAND[0], BAND[1], FS))


def modulation_depth(x):
    """std/mean of the local standard deviation, over one modulation period."""
    env = np.abs(hilbert(P.bandpass(x, BAND[0], BAND[1], FS)))
    k = max(3, int(FS / F_REP / 4))
    env = np.convolve(env, np.ones(k) / k, mode="same")
    return float(env.std() / env.mean())


def run():
    rows = []
    for floor in FLOORS:
        for seed in SEEDS:
            x, h = make_pair(seed, floor)
            A = 1.02 * np.max(np.abs(x))
            rho = np.std(P.bandpass(x, BAND[0], BAND[1], FS))
            mu = modulation_depth(x)
            ref = comb_level(P.quantize(x, 16, full_scale=A))
            for b in BITS:
                y = P.quantize(x, b, full_scale=A)
                yh = P.quantize(h, b, full_scale=A)
                rows.append(dict(
                    floor=floor, seed=seed, bits=b, mu=mu,
                    sigma_over_A=rho / A,
                    predicted=predicted_attenuation_db(b, rho / A, mu),
                    measured=comb_level(y) - ref,
                    comb_f=comb_level(y), comb_h=comb_level(yh),
                    kurt_f=band_kurt(y), kurt_h=band_kurt(yh)))
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, "supp_synth.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), "rows")
    return rows


def report(rows):
    print("\nS1(a) comb loss: predicted / measured, dB (median over 40 records)")
    for fl in FLOORS:
        sel = [r for r in rows if r["floor"] == fl]
        print("  noise floor x%.0f  mu %.2f  sigma/A %.3f"
              % (fl, np.median([r["mu"] for r in sel]),
                 np.median([r["sigma_over_A"] for r in sel])))
        line = "   " + "".join("%12db" % b for b in BITS)
        print(line)
        print("    pred " + "".join("%13.2f" % np.median(
            [r["predicted"] for r in sel if r["bits"] == b]) for b in BITS))
        print("    meas " + "".join("%13.2f" % np.median(
            [r["measured"] for r in sel if r["bits"] == b]) for b in BITS))

    print("\nS1(b) AUC of the two statistics against bit depth")
    print("            " + "".join("%8db" % b for b in BITS))
    for stat in ("comb", "kurt"):
        line = "  %-8s" % stat
        for b in BITS:
            m = [r for r in rows if r["bits"] == b]
            line += "%9.3f" % P.auc([r[stat + "_f"] for r in m],
                                    [r[stat + "_h"] for r in m])
        print(line)


if __name__ == "__main__":
    report(run())
