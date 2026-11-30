"""Analysis of the CWRU acquisition-distortion grids (bits / clipping).

Three detectors, all calibrated on healthy windows of the same acquisition
condition so that every operating point has the same nominal false-alarm rate:

  COH  the coherence-domain detector: max over sub-bands of the harmonic
       peak-to-floor level, then max over the three bearing orders;
  KG   the classical one: fast kurtogram selects the band, the same harmonic
       level is read in that band;
  KURT the kurtogram's own statistic: max over sub-bands of the band kurtosis.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdsp as P

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["or", "ir", "b"]
TRUE = {"N": "or", "OR": "or", "IR": "ir", "B": "b"}
BANDS = P.make_bands(12000, width=1000, hop=500, lo=800, hi=5500)


def add_stats(df):
    df = df.copy()
    nb = len(BANDS)
    Lb = {(b, k): df[f"L{b}_{k}"] for b in range(nb) for k in KEYS}
    df["COH"] = pd.concat([pd.concat([Lb[(b, k)] for b in range(nb)], axis=1).max(axis=1)
                           for k in KEYS], axis=1).max(axis=1)
    df["COH_true"] = [max(Lb[(b, TRUE[c])][i] for b in range(nb))
                      for i, c in enumerate(df.cls)]
    df["COH_band"] = [int(np.nanargmax([Lb[(b, TRUE[c])][i] for b in range(nb)]))
                      for i, c in enumerate(df.cls)]
    df["KG"] = df[[f"kgL_{k}" for k in KEYS]].max(axis=1)
    df["KURT"] = df[[f"k{b}" for b in range(nb)]].max(axis=1)
    df["KURT_band"] = df[[f"k{b}" for b in range(nb)]].values.argmax(axis=1)
    return df


def sweep(df, by):
    rows = []
    for keys, g in df.groupby(by):
        h0 = g[g.cls == "N"]
        h1 = g[g.cls != "N"]
        if len(h0) < 12 or len(h1) < 12:
            continue
        r = dict(zip(by if isinstance(by, list) else [by], keys
                     if isinstance(keys, tuple) else (keys,)))
        for name in ("COH", "KG", "KURT"):
            thr = np.quantile(h0[name].dropna(), 0.99)
            r[f"auc_{name}"] = P.auc(h1[name], h0[name])
            r[f"pd_{name}"] = float((h1[name] > thr).mean())
            r[f"med1_{name}"] = float(h1[name].median())
            r[f"med0_{name}"] = float(h0[name].median())
        r["n0"], r["n1"] = len(h0), len(h1)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="bits")
    a = ap.parse_args()
    df = add_stats(pd.read_csv(os.path.join(HERE, "results", f"cwru_{a.mode}.csv")))
    pd.set_option("display.width", 200)
    axis = "bits" if a.mode == "bits" else "clip"
    s = sweep(df, ["snr", axis])
    s.to_csv(os.path.join(HERE, "results", f"cwru_{a.mode}_summary.csv"), index=False)
    cols = ["auc_COH", "pd_COH", "auc_KG", "pd_KG", "auc_KURT", "pd_KURT",
            "med1_COH", "med0_COH"]
    for snr, g in s.groupby("snr"):
        tag = "clean" if snr == -99 else f"SNR {snr:+.0f} dB"
        print(f"\n=== {a.mode}: {tag} ===")
        print(g[[axis] + cols].round(3).to_string(index=False))

    # per-class sensitivity at the true order
    rows = []
    for (snr, ax, cls), g in df.groupby(["snr", axis, "cls"]):
        if cls == "N":
            continue
        h0 = df[(df.snr == snr) & (df[axis] == ax) & (df.cls == "N")]
        thr = np.quantile(h0["COH_true"], 0.99)
        rows.append(dict(snr=snr, value=ax, cls=cls, med=float(g["COH_true"].median()),
                         pd99=float((g["COH_true"] > thr).mean()),
                         auc=P.auc(g["COH_true"], h0["COH_true"])))
    pc = pd.DataFrame(rows)
    pc.to_csv(os.path.join(HERE, "results", f"cwru_{a.mode}_per_class.csv"), index=False)
    print("\n=== per-class median level (dB), clean ===")
    print(pc[pc.snr == -99].pivot(index="value", columns="cls", values="med")
          .round(1).to_string())

    # band-selection behaviour
    bs = (df[df.snr == -99].groupby(["bits", "cls"])
          .agg(coh_band=("COH_band", "median"), kurt_band=("KURT_band", "median"),
               kg_lo=("kg_lo", "median"))
          .reset_index())
    print("\n=== selected sub-band index (0=800-1800 Hz ... 7=4300-5300 Hz) ===")
    print(bs.pivot(index="bits", columns="cls", values="coh_band").to_string())


if __name__ == "__main__":
    main()
