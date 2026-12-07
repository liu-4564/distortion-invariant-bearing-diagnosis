"""Figures for the supplementary material, drawn in the manuscript's language."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_figs as base          # rcParams, palette and save() live there
from plot_figs import C, save
base.plt.rcParams["savefig.dpi"] = 660   # printed at 168 mm, so >= 600 dpi

RES = base.RES
BITS = (1, 2, 3, 4, 6, 8, 16)
COLOUR = {1: "#a93226", 2: "#c0651f", 3: "#b7791f", 4: "#2d6a4f",
          6: "#1b4f72", 8: "#5b4b8a", 16: "#6b6b6b"}


def fig_s1():
    d = pd.read_csv(os.path.join(RES, "supp_synth.csv"))
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(6.9, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.32))

    # one bit predicts total loss by construction and two bits lands outside the
    # linear part of the prediction, so the scatter carries 3 bits and up
    for b in (3, 4, 6, 8):
        s = d[d.bits == b]
        ax.plot(s.predicted, s.measured, "o", ms=2.8, mfc=COLOUR[b], mec="none",
                alpha=0.6, label="%d bit" % b)
    ax.plot([-6, 0.5], [-6, 0.5], color="#999999", lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, color="#d5d5d5", lw=0.6, zorder=0)
    ax.set_xlim(-6.2, 0.5)
    ax.set_ylim(-1.7, 1.6)
    ax.set_xlabel("predicted loss (8), dB")
    ax.set_ylabel("measured loss, dB")
    ax.text(-5.9, 1.05, "above the line: prediction is pessimistic",
            fontsize=7.2, color="#7a4a2a")
    ax.legend(loc="lower left", ncol=2, fontsize=7.4, handletextpad=0.35,
              columnspacing=0.8, borderaxespad=0.2)
    ax.text(-0.20, 1.03, "(a)", transform=ax.transAxes, fontsize=9.6,
            fontweight="bold", va="bottom")

    for fl, mk, col in ((1.0, "o", C["kurt"]), (2.0, "s", C["coh"]), (4.0, "^", C["green"])):
        s = d[d.floor == fl]
        bb = [b for b in (2, 3, 4, 6, 8)]
        err = [np.median(np.abs(s[s.bits == b].measured - s[s.bits == b].predicted))
               for b in bb]
        bx.plot(bb, err, mk + "-", ms=3.4, lw=1.0, color=col,
                label="floor $\\times$%.0f" % fl)
    bx.set_xscale("log", base=2)
    bx.set_yscale("log")
    bx.set_xticks([2, 3, 4, 6, 8])
    bx.set_xticklabels(["2", "3", "4", "6", "8"])
    bx.set_xlabel("converter resolution, bits")
    bx.set_ylabel("median |error|, dB")
    bx.axhline(0.5, color="#999999", lw=0.7, ls=(0, (3, 2)))
    bx.legend(loc="lower left", fontsize=7.2, borderaxespad=0.2)
    bx.text(-0.28, 1.03, "(b)", transform=bx.transAxes, fontsize=9.6,
            fontweight="bold", va="bottom")
    save(fig, "supp_s1")
    plt.close(fig)
    print("wrote figs/supp_s1")


def fig_s2():
    """The learned baseline saturates, and the control says why.

    Panel (a) is the reason: the zero-crossing rate of the prepared segment,
    which quantisation to one bit does not move, separates the two classes on
    its own.  Panel (b) puts that scalar beside the network, the sign
    asymmetry and the label-shuffled retrain.
    """
    path = os.path.join(RES, "supp_cnn.csv")
    if not os.path.exists(path):
        print("no results/supp_cnn.csv yet; skipping S2")
        return
    c = pd.read_csv(path).sort_values("bits")

    import supp_cnn as cn          # same preparation the table was made from
    wins, y, _ = cn.load_windows()
    ys = np.repeat(y, cn.PER_WIN)
    zcr = {b: cn.sign_features(cn.prepare(wins, b))[1] for b in BITS}

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(6.9, 2.7), gridspec_kw=dict(width_ratios=[1, 1.1], wspace=0.30))

    # ---- (a) the two classes at every bit depth ---------------------------
    # a strip plot rather than two overlaid histograms: the question is whether
    # the gap between the classes closes as the converter coarsens, and a
    # vertical strip per bit depth answers it without an axis of counts
    rng = np.random.default_rng(0)
    for lab, col, name in ((0, C["coh"], "healthy"), (1, C["kg"], "faulty")):
        for i, b in enumerate(BITS):
            z = zcr[b][ys == lab]
            ax.plot(i + rng.uniform(-0.20, 0.20, z.size), z, ".", ms=1.5,
                    color=col, alpha=0.45, markeredgewidth=0,
                    label=name if i == 0 else None)
    ax.set_xticks(range(len(BITS)))
    ax.set_xticklabels([str(b) for b in BITS])
    ax.set_xlabel("converter resolution, bits")
    ax.set_ylabel("zero-crossing rate of the segment")
    ax.set_xlim(-0.55, len(BITS) - 0.45)
    ax.set_ylim(0.05, 0.35)
    ax.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax.legend(loc="upper center", fontsize=7.4, handletextpad=0.4, markerscale=6,
              borderaxespad=0.15, frameon=False, ncol=2, columnspacing=1.4)
    ax.text(-0.19, 1.03, "(a)", transform=ax.transAxes, fontsize=9.6,
            fontweight="bold", va="bottom")

    # ---- (b) the network against the scalars ------------------------------
    bx.axhline(0.5, color="#999999", lw=0.7, ls=(0, (3, 2)), zorder=0)
    bx.plot(c.bits, c.auc, "o-", color=C["green"], ms=3.6, lw=1.2, label="1-D CNN")
    bx.plot(c.bits, c.auc_zcr, "s--", color=C["kg"], ms=3.1, lw=0.9,
            label="zero-crossing rate")
    bx.plot(c.bits, c.auc_duty, "^-.", color=C["kurt"], ms=3.1, lw=0.9,
            label="sign asymmetry")
    sh = c[c.auc_shuffled == c.auc_shuffled]
    bx.plot(sh.bits, sh.auc_shuffled, "x", color="#a93226", ms=4.6, mew=1.0,
            label="labels shuffled")
    bx.set_xscale("log", base=2)
    bx.set_xticks(list(BITS))
    bx.set_xticklabels([str(b) for b in BITS])
    bx.set_xlabel("converter resolution, bits")
    bx.set_ylabel("AUC")
    bx.set_ylim(0.28, 1.05)
    bx.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    bx.legend(loc="lower center", fontsize=7.2, handletextpad=0.4, ncol=2,
              columnspacing=1.1, borderaxespad=0.15, frameon=False,
              labelspacing=0.3)
    bx.text(-0.30, 1.03, "(b)", transform=bx.transAxes, fontsize=9.6,
            fontweight="bold", va="bottom")
    save(fig, "supp_s2")
    plt.close(fig)
    print("wrote figs/supp_s2")



if __name__ == "__main__":
    fig_s1()
    fig_s2()
