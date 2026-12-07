"""Supplementary S2: a convolutional baseline on the same windows.

The manuscript compares two hand-designed statistics, one of which is invariant
and one of which is not.  A reviewer is entitled to ask whether a learned
front end simply absorbs the distortion.  This script trains a small 1-D
convolutional network on the raw quantised waveform, under the same
leave-one-load-out protocol as the rest of the paper, and reports its AUC
against bit depth next to the two statistics of Section 6.3.

Protocol.  Quantisation follows Section 5.3 exactly: one full scale per
8192-sample analysis window, taken as 1.02 times the window peak, with the
window then standardised to remove the record level.  The window is cut into
four 2048-sample segments only after quantisation, so the step size a segment
sees is set by the window it came from, not by its own peak.

Three controls are reported alongside the network.  The first is a pair of
scalar features of the prepared waveform, the asymmetry of its sign and its
zero-crossing rate, which are gain invariant by construction; they show how
much of the network's performance a single number already explains.  The
second is a label-shuffled retrain at two bit depths, which must return
AUC 0.5 if the split is honest.  The third is a cross-depth transfer, a
network trained at one bit depth and tested at another, which separates a
representation that needs amplitude from one that needs only spectral shape.

Run:  python src/supp_cnn.py [--epochs 25]
Writes results/supp_cnn.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

import bdsp as P
import bdata as D

torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

FS = D.FS_CWRU
BITS = (1, 2, 3, 4, 6, 8, 16)
WIN = 8192           # analysis window, as in run_cwru.py
SEG = 2048           # samples per training example
PER_WIN = WIN // SEG
LOADS = (0, 1, 2, 3)
SHUF_BITS = (1, 16)  # bit depths at which the label-shuffle control is run
TRANSFER = ((16, 1), (1, 16))   # (train, test) pairs for the cross-depth control


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(1, 16, 16, stride=4), nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 8, stride=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 8, stride=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 1))

    def forward(self, x):
        return self.body(x).squeeze(-1)


def load_windows():
    """8192-sample analysis windows, labelled, exactly as the paper cuts them."""
    wins, labels, loads = [], [], []
    for rec in D.iter_cwru():
        x = rec.x
        n_win = 36 if rec.cls == "N" else 14
        nmax = max(1, (x.size - WIN) // WIN + 1)
        starts = np.linspace(0, nmax - 1, min(n_win, nmax)).round().astype(int) * WIN
        for s0 in starts:
            w = x[s0:s0 + WIN]
            if w.size < WIN:
                continue
            wins.append(w)
            labels.append(0 if rec.cls == "N" else 1)
            loads.append(rec.load)
    return (np.asarray(wins, dtype=np.float32), np.asarray(labels, dtype=np.float32),
            np.asarray(loads))


def prepare(wins, bits):
    """Quantise per window at its own full scale, standardise, then cut.

    Returns segments of SEG samples; one full scale per WIN-sample window, as
    in Section 5.3, so the segment inherits the step size of its window.
    """
    out = np.empty_like(wins)
    for i, w in enumerate(wins):
        if bits >= 17:
            out[i] = w
        else:
            A = 1.02 * np.max(np.abs(w))
            out[i] = P.quantize(w, bits, 0.0, None, full_scale=A) * A
    m = out.mean(axis=1, keepdims=True)
    sd = out.std(axis=1, keepdims=True) + 1e-12
    out = (out - m) / sd
    return out.reshape(-1, PER_WIN, SEG).reshape(-1, SEG)


def sign_features(segs):
    """Gain-invariant scalars of the prepared waveform: duty asymmetry, ZCR."""
    s = np.sign(segs)
    s[s == 0] = 1.0
    duty = np.abs(s.mean(axis=1))
    zcr = 0.5 * np.mean(np.abs(np.diff(s, axis=1)) > 0, axis=1)
    return duty, zcr


def fit_predict(x_tr, y_tr, x_te, epochs, seed):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(x_tr).unsqueeze(1)
    yt = torch.from_numpy(y_tr)
    n = xt.shape[0]
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = lossf(net(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        out = []
        for i in range(0, x_te.shape[0], 512):
            out.append(net(torch.from_numpy(x_te[i:i + 512]).unsqueeze(1)).numpy())
    return np.concatenate(out)


def cv_scores(xb, y, loads, epochs, seed0, shuffle=False, rng=None):
    """Leave-one-load-out scores; labels are shuffled only inside the folds."""
    scores = np.full(len(y), np.nan)
    for load in LOADS:
        te = loads == load
        tr = ~te
        ytr = y[tr]
        if shuffle:
            ytr = ytr[rng.permutation(ytr.size)]
        scores[te] = fit_predict(xb[tr], ytr, xb[te], epochs, seed=seed0 + load)
    return scores


def auc_of(scores, y):
    return P.auc(scores[y == 1], scores[y == 0])


def cv_transfer(x_src, x_dst, y, loads, epochs, seed0):
    """Train on one bit depth, test on another, same leave-one-load-out folds."""
    scores = np.full(len(y), np.nan)
    for load in LOADS:
        te = loads == load
        tr = ~te
        scores[te] = fit_predict(x_src[tr], y[tr], x_dst[te], epochs, seed=seed0 + load)
    return scores


def orientation_free(a):
    return float(max(a, 1.0 - a))


def run(epochs=25, bits=BITS, shuffle_bits=SHUF_BITS):
    wins, labels, loads = load_windows()
    labels_seg = np.repeat(labels, PER_WIN)
    loads_seg = np.repeat(loads, PER_WIN)
    print("windows %d -> segments %d (faulty %d), %d per window"
          % (len(wins), labels_seg.size, int(labels_seg.sum()), PER_WIN))
    rows = []
    for b in bits:
        xb = prepare(wins, b)
        t0 = time.time()
        s = cv_scores(xb, labels_seg, loads_seg, epochs, seed0=b * 10)
        duty, zcr = sign_features(xb)
        row = dict(bits=b, auc=auc_of(s, labels_seg), n=int(labels_seg.size),
                   epochs=epochs,
                   auc_duty=orientation_free(auc_of(duty, labels_seg)),
                   auc_zcr=orientation_free(auc_of(zcr, labels_seg)),
                   auc_shuffled=np.nan)
        if b in shuffle_bits:
            rng = np.random.default_rng(1000 + b)
            ss = cv_scores(xb, labels_seg, loads_seg, epochs, seed0=b * 10,
                           shuffle=True, rng=rng)
            row["auc_shuffled"] = auc_of(ss, labels_seg)
        msg = ("  %2d bit  AUC %.3f  duty %.3f  zcr %.3f  shuffled %s  (%.0f s)"
               % (b, row["auc"], row["auc_duty"], row["auc_zcr"],
                  "%.3f" % row["auc_shuffled"] if row["auc_shuffled"] == row["auc_shuffled"]
                  else "   -", time.time() - t0))
        print(msg, flush=True)
        rows.append(row)
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, "supp_cnn.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, flush=True)

    trows = []
    for src, dst in TRANSFER:
        x_src = prepare(wins, src)
        x_dst = prepare(wins, dst)
        t0 = time.time()
        st = cv_transfer(x_src, x_dst, labels_seg, loads_seg, epochs, seed0=src * 100 + dst)
        a = auc_of(st, labels_seg)
        print("  train %2d bit -> test %2d bit  AUC %.3f  (%.0f s)"
              % (src, dst, a, time.time() - t0), flush=True)
        trows.append(dict(train_bits=src, test_bits=dst, auc=a, n=int(labels_seg.size)))
    if trows:
        tpath = os.path.join(RES, "supp_cnn_transfer.csv")
        with open(tpath, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(trows[0]))
            w.writeheader()
            w.writerows(trows)
        print("wrote", tpath, flush=True)
    return rows



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bits", type=int, nargs="*", default=None)
    a = ap.parse_args()
    run(a.epochs, tuple(a.bits) if a.bits else BITS)
