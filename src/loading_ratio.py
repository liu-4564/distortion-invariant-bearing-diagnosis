"""Blind estimation of the loading ratio from the quantised record.

Equation (4) of the manuscript is stated for the envelope, but it holds for the
marginal as well: for a window in which the carrier is Gaussian with standard
deviation ``sigma``, the output of the memoryless front end has variance

    Var(y) = h(sigma)^2,        h(sigma) = (E[g(sigma Z)^2])^{1/2},  Z ~ N(0,1)

so ``Var(y) / Delta^2`` is a monotone function of ``sigma / Delta`` and can be
inverted.  Nothing else is needed: the node knows its own step ``Delta``, and
the recorded samples give ``Var(y)``.

This script builds the forward curve V(s) for the mid-rise quantiser, inverts
it on real windows of the Case Western Reserve benchmark, and reports the error
against the true loading ratio.  It also measures what fraction of the record
rms sits in the 2-4 kHz band used in Section 6.1, which is what converts a
broadband estimate into the band ratio that criterion (9) needs.

Run:  python src/loading_ratio.py
"""
from __future__ import annotations

import numpy as np

from bdata import iter_cwru
from bdsp import bandpass, quantize

BITS = (2, 3, 4, 6)
FS = 12000.0
WIN = 8192
GRID = np.exp(np.linspace(np.log(0.05), np.log(12.0), 160))
MC = 300_000


def forward_curve(bits: int, rng: np.random.Generator) -> np.ndarray:
    """Var(y)/Delta^2 for a unit-step quantiser, against sigma/Delta."""
    out = []
    for s in GRID:
        x = rng.normal(0.0, 1.0, MC) * s
        # Delta = 1, full scale 2^(bits-1) in the same units
        y = quantize(x, bits, full_scale=2 ** (bits - 1))
        out.append(np.var(y))
    return np.asarray(out)


def main() -> None:
    rng = np.random.default_rng(1)
    curves = {b: forward_curve(b, rng) for b in BITS}

    rows = {b: [] for b in BITS}
    band_share = []
    for rec in iter_cwru():
        x = rec.x
        full_scale = 1.02 * np.max(np.abs(x))
        for start in range(0, min(x.size, WIN * 14), WIN):
            seg = x[start:start + WIN]
            if seg.size < WIN:
                break
            band_share.append(np.std(bandpass(seg, 2000.0, 4000.0, FS)) / np.std(seg))
            for b in BITS:
                delta = 2.0 * full_scale / 2 ** b
                y = quantize(seg / delta, b, full_scale=2 ** (b - 1))
                s_hat = np.interp(np.var(y), curves[b], GRID)
                rows[b].append((np.std(seg) / delta, s_hat))

    print("blind estimate of sigma/Delta from Var(y)/Delta^2, %d windows"
          % len(band_share))
    print("  (the inversion is conditioned below on s = sigma/Delta >= 0.6, i.e. a")
    print("   signal spanning at least one quantisation step)")
    for b in BITS:
        r = np.asarray(rows[b])
        rel = np.abs(r[:, 1] - r[:, 0]) / r[:, 0]
        keep = r[:, 0] >= 0.6
        tail = ("%5.1f %%" % (100 * np.median(rel[keep]))) if keep.any() else "    n/a"
        p90 = ("%5.1f %%" % (100 * np.percentile(rel[keep], 90))) if keep.any() else "    n/a"
        print("  %d bit: all windows median %5.1f %% | s>=0.6: median %s 90th %s  (%d of %d)"
              % (b, 100 * np.median(rel), tail, p90, keep.sum(), len(r)))

    bs = np.asarray(band_share)
    print("2-4 kHz band share of record rms: median %.2f  IQR %.2f-%.2f"
          % (np.median(bs), np.percentile(bs, 25), np.percentile(bs, 75)))


if __name__ == "__main__":
    main()
