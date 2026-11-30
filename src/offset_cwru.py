"""Order self-check on CWRU: is the comb centred where the kinematics say?

Same diagnostic as `offset_xjtu.py`.  For every faulty record, the comb is
evaluated at the nominal order of the *true* fault class in the sub-band where it
scores best, and then swept over +-20 % of that order.  If the kinematics are
right the arg-max sits within a fraction of the 1.2 % comb tolerance; if it sits
far away, either the speed map or the order table is wrong.

The ball class is tested twice, at 2 x BSF and at 4 x BSF, because the CWRU
literature labels the *ball defect frequency* (2 x BSF = 4.7135) simply "BSF",
which invites a second doubling.
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdata as D
import bdsp as P

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
FS = D.FS_CWRU
WIN = 8192
NFFT = 16384
BANDS = P.make_bands(FS, 1000.0, 500.0, 800.0, 5500.0)
NH = 4
GRID = np.arange(0.80, 1.2001, 0.01)
NWIN = 5


def windows(x):
    n = (x.size // WIN) * WIN
    idx = np.linspace(0, n - WIN, NWIN).astype(int)
    return [x[i:i + WIN] for i in idx]


def one(rec):
    if rec.cls == "N":
        return [], None
    xs = windows(rec.x)
    rows = []
    lab = []
    for w in xs:
        w = w - w.mean()
        f, S = P.band_spectra(w, FS, BANDS, NFFT)
        orders = {"OR": 3.5848, "IR": 5.4152, "B": 4.7135}
        o0 = orders[rec.cls]
        s_nom = [P.log_comb_db(P.comb_peaks(f, s, o0 * rec.fr, NH)) for s in S]
        k = int(np.argmax(s_nom))
        fc, Sc = f, S[k]
        sc = np.array([P.log_comb_db(P.comb_peaks(fc, Sc, o0 * rec.fr * g, NH)) for g in GRID])
        j = int(np.argmax(sc))
        half = GRID[sc >= sc[j] - 3.0]
        rows.append(dict(stem=rec.name, cls=rec.cls, sev=rec.severity, load=rec.load, rpm=rec.rpm,
                         band=BANDS[k], s_nominal=s_nom[k], s_best=sc[j],
                         gain=sc[j] - s_nom[k],
                         offset_pct=100 * (GRID[j] - 1.0),
                         width_hz=(half.max() - half.min()) * o0 * rec.fr if half.size else np.nan,
                         res_hz=FS / WIN))
        # ball order A/B: 2 x BSF against 4 x BSF, same band, same window
        if rec.cls == "B":
            a_all = max(P.log_comb_db(P.comb_peaks(f, s, 4.7135 * rec.fr, NH)) for s in S)
            b_all = max(P.log_comb_db(P.comb_peaks(f, s, 9.4270 * rec.fr, NH)) for s in S)
            a_k = P.log_comb_db(P.comb_peaks(f, Sc, 4.7135 * rec.fr, NH))
            b_k = P.log_comb_db(P.comb_peaks(f, Sc, 9.4270 * rec.fr, NH))
            lab.append((a_all, b_all, a_k, b_k))
    return rows, lab


def main():
    n, dd, DP = 9, 7.94, 39.04
    print("LDK/6205 geometry check: n=%d d=%.2f D=%.2f" % (n, dd, DP))
    bpfo = n / 2 * (1 - dd / DP)
    bpfi = n / 2 * (1 + dd / DP)
    bsf = DP / (2 * dd) * (1 - (dd / DP) ** 2)
    print("  computed  BPFO %.4f  BPFI %.4f  BSF %.4f  2xBSF %.4f  FTF %.4f"
          % (bpfo, bpfi, bsf, 2 * bsf, 0.5 * (1 - dd / DP)))
    print("  in code   OR %.4f  IR %.4f  B %.4f  FTF %.4f" %
          (D.ORDERS["OR"], D.ORDERS["IR"], D.ORDERS["B"], D.ORDERS["FTF"]))
    print("  -> 4.7135 is 2xBSF (%.2f x computed BSF); 9.427 is 4xBSF\n"
          % (4.7135 / bsf))

    recs = list(D.iter_cwru(classes=("IR", "B", "OR")))
    with Pool(8) as pool:
        out = pool.map(one, recs)
    T = pd.DataFrame([r for rows, _ in out for r in rows])
    T["width_cells"] = T.width_hz / T.res_hz
    T.to_csv(os.path.join(RES, "cwru_offset.csv"), index=False)

    pd.set_option("display.width", 200)
    print("=== offset of the arg-max from the nominal order, by class ===")
    g = T.groupby("cls").agg(n=("offset_pct", "size"),
                             offset_med=("offset_pct", "median"),
                             offset_q1=("offset_pct", lambda s: s.quantile(.25)),
                             offset_q3=("offset_pct", lambda s: s.quantile(.75)),
                             gain_med=("gain", "median"),
                             width_cells=("width_cells", "median"),
                             s_nom=("s_nominal", "median"))
    print(g.round(2).to_string())
    print("\n  in units of the 1.2 %% tolerance: %.2f x (all classes)"
          % (abs(T.offset_pct.median()) / 1.2))

    # ball order A/B test
    lab = np.array([v for _, l in out if l for v in l], dtype=float)
    print("\n=== ball class: comb at 2xBSF (4.7135) against 4xBSF (9.427) ===")
    print("  n windows %d" % len(lab))
    print("  best band, max over bands: 2xBSF %.2f dB   4xBSF %.2f dB   (2xBSF higher in %.0f %% of windows)"
          % (lab[:, 0].mean(), lab[:, 1].mean(), 100 * np.mean(lab[:, 0] > lab[:, 1])))
    print("  same band (band of the 2xBSF comb): 2xBSF %.2f dB   4xBSF %.2f dB"
          % (lab[:, 2].mean(), lab[:, 3].mean()))
    print("  paired median difference 2xBSF - 4xBSF: %+.2f dB"
          % np.median(lab[:, 0] - lab[:, 1]))


if __name__ == "__main__":
    main()
