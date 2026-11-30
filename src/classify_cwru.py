"""Classification on CWRU under acquisition distortion.

Protocol: leave-one-load-out cross validation (train on three motor loads, test
on the fourth).  Windows of one recording never appear in both sides, so no
window-level leakage is possible; the protocol measures generalisation to an
unseen operating condition, which is the standard use of this benchmark.
A stricter leave-one-record-out variant is reported as a robustness check.

Feature families:
  CYCLIC    per-harmonic envelope-spectrum levels at the three bearing orders
  CONTRAST  the same, with the window mean removed (fault-type shape only)
  KURT      sub-band kurtosis, the kurtogram's own features
  KG        level read in the band the kurtogram selects
  TD        time-domain moments
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["or", "ir", "b"]
NB = 8
COLS = [f"P{k}{j}" for k in KEYS for j in range(1, 5)]


def prepare(df):
    df = df.copy()
    m = df[COLS].mean(axis=1)
    for c in COLS:
        df["cr_" + c] = df[c] - m
    return df


FAMS = {
    "CYCLIC": COLS,
    "CONTRAST": ["cr_" + c for c in COLS],
    "KURT": [f"k{b}" for b in range(NB)] + ["kurt_td"],
    "KG": [f"kgL_{k}" for k in KEYS],
    "TD": ["rms", "kurt_td"],
}


def cv(df, cols, y, split="load"):
    acc, f1 = [], []
    groups = df.load.values if split == "load" else df.file.values
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if y[te].size == 0 or np.unique(y[tr]).size < 2:
            continue
        model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
        model.fit(X[tr], y[tr])
        p = model.predict(X[te])
        acc.append(accuracy_score(y[te], p))
        f1.append(f1_score(y[te], p, average="macro"))
    return float(np.mean(acc)), float(np.mean(f1))


def main():
    df = prepare(pd.read_csv(os.path.join(HERE, "results", "cwru_bits.csv")))
    out = []
    for (snr, bits), g in df.groupby(["snr", "bits"]):
        y_type = pd.factorize(g.cls)[0]
        y_sev = pd.factorize(g.cls + g.sev.astype(str))[0]
        for name, cols in FAMS.items():
            for task, y in (("type", y_type), ("grade", y_sev)):
                a, f = cv(g, cols, y, "load")
                a2, f2 = cv(g, cols, y, "file")
                out.append(dict(snr=snr, bits=bits, family=name, task=task,
                                acc=a, f1=f, acc_file=a2, f1_file=f2))
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(HERE, "results", "cwru_classification.csv"), index=False)
    pd.set_option("display.width", 220)
    for (snr, task), g in res.groupby(["snr", "task"]):
        tag = "clean" if snr == -99 else f"pre-ADC SNR {snr:+.0f} dB"
        n = 4 if task == "type" else 10
        print(f"\n=== {n}-class {task} accuracy, {tag} (leave-one-load-out) ===")
        print(g.pivot(index="bits", columns="family", values="acc").round(3).to_string())


if __name__ == "__main__":
    main()
