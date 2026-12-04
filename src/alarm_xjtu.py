"""Alarm time on the XJTU-SY run-to-failure data.

For every bearing, every bit depth and every indicator:

  * the residual is the indicator minus (or, for the positive-valued kurtosis and
    RMS, the log minus) the median of the first NVIS sampled records of that
    bearing -- i.e. re that bearing's own baseline;
  * the alarm threshold is the 99th percentile of the pooled residual over those
    baseline records, taken separately for each bit depth, which is the same
    Neyman-Pearson calibration used on CWRU;
  * the alarm is the first later record whose residual exceeds the threshold.

Two quantities are reported.  The alarm time, as a fraction of the bearing's life,
answers whether coarse quantisation moves the alarm.  The crossing count on a
healthy hold-out (records between 10 % and 25 % of life, which take no part in the
calibration) answers whether coarse quantisation manufactures alarms.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
NVIS = 8
NOMINAL = 0.01
PERSIST = int(os.environ.get("PERSIST", 5))   # records; alarms are declared on a running median, see below

DB = {"idx": "max over bands, max over orders",
      "idx_med": "median over bands, max over orders",
      "LOR": "outer-race order only",
      "LIR": "inner-race order only",
      "LB": "ball order only"}


def residual(g, col):
    v = g[col].values.astype(float)
    if col in ("kurt", "rms"):
        v = 20.0 * np.log10(np.maximum(v, 1e-12))
    r = v - np.median(v[:NVIS])
    # persistence rule: a single-record excursion is not an alarm.  The running
    # median is applied to the residual so that the null is calibrated on exactly
    # the quantity that is thresholded.
    return pd.Series(r).rolling(PERSIST, center=True, min_periods=1).median().values


def main():
    d = pd.read_csv(os.path.join(RES, "xjtu_rul.csv"))
    d = d.sort_values(["bearing", "bits", "rec"])
    cols = ["idx", "idx_med", "kurt", "rms"] + [c for c in ("LOR", "LIR", "LB") if c in d]
    rows = []
    for (bearing, bits), g in d.groupby(["bearing", "bits"], sort=True):
        g = g.reset_index(drop=True)
        nrec = int(g["nrec"].iloc[0])
        for c in cols:
            r = residual(g, c)
            rows.append(pd.DataFrame(dict(bearing=bearing, bits=bits, mode=g["mode"].iloc[0],
                                          rec=g.rec.values, nrec=nrec, col=c, res=r,
                                          base=np.arange(len(g)) < NVIS)))
    R = pd.concat(rows, ignore_index=True)
    # Thresholds are calibrated per bit depth on that bit depth's own baseline, as on
    # CWRU (Section 5.1) and as specified for XJTU-SY (Section 5.2): the index sits
    # within 0.7 dB of its 16-bit curve but not on it (Section 6.5), so a threshold
    # carried over from 16 bits would penalise a coarse converter by that offset
    # rather than measure a change of shape.  The cost of the fixed-16-bit
    # alternative is reported in the text.
    thr = (R[R.base].groupby(["bits", "col"])["res"].quantile(1 - NOMINAL)
           .rename("thr").reset_index())
    R = R.merge(thr, on=["bits", "col"])

    # alarm on the non-baseline part
    later = R[~R.base]
    alarm = (later[later.res > later.thr]
             .groupby(["bearing", "bits", "col"], as_index=False)["rec"].min()
             .rename(columns={"rec": "alarm_rec"}))
    last = later.groupby(["bearing", "bits", "col"], as_index=False)["rec"].max() \
                .rename(columns={"rec": "last_rec"})
    A = last.merge(alarm, on=["bearing", "bits", "col"], how="left")
    A["nrec"] = later.groupby(["bearing", "bits", "col"])["nrec"].first().values
    A["detected"] = A.alarm_rec.notna()
    A["life"] = A.alarm_rec / (A.nrec - 1)

    # healthy hold-out crossings, 10-25 % of life
    hold = R[(~R.base) & (R.rec > 0.10 * R.nrec) & (R.rec < 0.25 * R.nrec)].copy()
    hold["cross"] = hold.res > hold.thr
    fa = (hold.groupby(["bearing", "bits", "col"], as_index=False)
          .agg(n=("cross", "size"), k=("cross", "sum")))

    A.to_csv(os.path.join(RES, "xjtu_alarm.csv"), index=False)
    fa.to_csv(os.path.join(RES, "xjtu_holdout.csv"), index=False)

    print("=== threshold (99th pct of the baseline residual, per bit depth) ===")
    print(thr.pivot(index="col", columns="bits", values="thr").round(2).to_string())
    for c in ("idx", "idx_med", "kurt", "rms"):
        if c not in set(A.col):
            continue
        print(f"\n=== {c}  ({DB.get(c, '')}) ===")
        tab = []
        for bits in sorted(A.bits.unique()):
            s = A[(A.bits == bits) & (A.col == c)]
            det = s[s.detected]
            tab.append(dict(bits=bits, detected=f"{len(det)}/{len(s)}",
                            life_med=det.life.median() if len(det) else np.nan,
                            life_min=det.life.min() if len(det) else np.nan,
                            life_max=det.life.max() if len(det) else np.nan))
        print(pd.DataFrame(tab).round(3).to_string(index=False))
        # shift relative to 16 bit, on bearings that alarm at both
        ref = A[(A.bits == 16) & (A.col == c)].set_index("bearing")
        sh = []
        for bits in sorted(A.bits.unique()):
            if bits == 16:
                continue
            s = A[(A.bits == bits) & (A.col == c)].set_index("bearing")
            common = [b for b in s.index if b in ref.index
                      and s.detected.loc[b] and ref.detected.loc[b]]
            if not common:
                continue
            drec = np.array([s.alarm_rec.loc[b] - ref.alarm_rec.loc[b] for b in common])
            dlife = np.array([s.life.loc[b] - ref.life.loc[b] for b in common])
            sh.append(dict(vs=f"{bits} vs 16", n=len(common),
                           drec_med=float(np.median(drec)),
                           dlife_med=float(np.median(dlife)),
                           dlife_max=float(np.max(np.abs(dlife)))))
        if sh:
            print(pd.DataFrame(sh).round(3).to_string(index=False))

    print("\n=== crossings on the healthy hold-out (10-25 % of life) ===")
    h = fa.groupby(["col", "bits"]).agg(k=("k", "sum"), n=("n", "sum"))
    h["per100"] = (100 * h.k / h.n).round(1)
    print(h[["k", "n", "per100"]].to_string())

    fam = A[(A.col == "idx") & A.detected].pivot(index="bearing", columns="bits", values="life")
    print("\n=== life fraction at alarm, index (max/max) ===")
    print(fam.round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
