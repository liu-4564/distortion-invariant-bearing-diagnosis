"""All figures for the manuscript.

One visual language throughout: serif type, hairline spines on the left and
bottom only, no box, no top or right tick marks, a restrained four-colour
palette plus two neutrals, panel tags set in bold inside the axes at the top
left, and every quantity that the text quotes printed on the panel rather than
left to the reader to estimate.
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdsp as P
import theory as T

# The figures are drawn at their own canvas width, between 141 and 178 mm, and
# printed at 168 mm, so a point either shrinks by up to 6 % or grows.  SCALE
# takes the average case up; MIN_PT is the floor that still clears 8 pt on the
# page for the widest canvas (178 mm, 5.8 % reduction: 8.6 x 0.942 = 8.1 pt).
SCALE = float(os.environ.get("FIG_SCALE", "1.12"))
MIN_PT = 8.6
# width at which the manuscript places the artwork, and therefore the printed
# width of the TIFF: it must stay at or under the 174 mm the guidelines allow
COLUMN_MM = 168.0


def _fs(x):
    return max(x * SCALE, MIN_PT)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.2 * SCALE,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#333333",
    "axes.labelsize": 9.2 * SCALE,
    "axes.labelcolor": "#1a1a1a",
    "xtick.labelsize": 8.4 * SCALE,
    "ytick.labelsize": 8.4 * SCALE,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.minor.size": 1.4,
    "legend.fontsize": 8.0 * SCALE,
    "legend.frameon": False,
    "legend.handlelength": 1.9,
    "lines.linewidth": 1.15,
    "lines.markersize": 3.6,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "figure.dpi": 130,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C = {
    "coh": "#1b4f72",
    "kg": "#a93226",
    "kurt": "#b7791f",
    "green": "#2d6a4f",
    "purple": "#5b4b8a",
    "ink": "#1a1a1a",
    "grey": "#6b6b6b",
    "pale": "#e8edf2",
    "cream": "#f7f1e3",
}
W1, W2 = 3.35, 6.9
TIFF = bool(os.environ.get("FIG_TIFF"))


def save(fig, name):
    """PDF (vector, fonts embedded), PNG (preview) and TIFF at 600 dpi.

    No EPS: the shaded bands use alpha, which the PostScript backend drops, so
    an EPS export would print the shading solid.  The PDF keeps it.
    """
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    if TIFF:
        from PIL import Image
        hi = os.path.join(FIG, "_" + name + ".png")
        # 720 rather than 600: bbox_inches="tight" crops the canvas, so a
        # figure drawn 175 mm wide lands at about 141 mm of pixels and would
        # fall below 600 dpi once production scales it to the 168 mm column
        fig.savefig(hi, dpi=720)
        im = Image.open(hi).convert("RGB")
        # the tag matters: without it production reads the raster as 1 dpi and
        # sizes the artwork at several metres wide.  It also fixes the printed
        # size: the tag is chosen so that the raster is exactly COLUMN mm wide
        # at 100 %, which is how the manuscript places it.  A flat 720 dpi tag
        # left seven of the nine figures at 176-178 mm, just over the 174 mm
        # limit in the guidelines.
        col_mm = min(im.width / 720.0 * 25.4, COLUMN_MM)
        dpi = im.width / (col_mm / 25.4)
        im.save(os.path.join(FIG, name + ".tif"), compression="tiff_lzw",
                dpi=(round(dpi, 1), round(dpi, 1)))
        os.remove(hi)
    plt.close(fig)
    print("wrote", name)


def clean(ax, grid="y", minor=False):
    """Hairline frame on two sides, faint grid, no tick marks sticking out."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(direction="out", length=2.6)
    if minor:
        ax.minorticks_on()
        ax.tick_params(which="minor", length=1.3)
    if grid in ("y", "both"):
        ax.yaxis.grid(True, color="#d8d8d8", lw=0.45, ls=(0, (1, 1.6)), zorder=0)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, color="#d8d8d8", lw=0.45, ls=(0, (1, 1.6)), zorder=0)
    ax.set_axisbelow(True)
    return ax


def tag(ax, s, x=0.02, y=0.98):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="top",
            fontsize=_fs(8.4), fontweight="bold", color=C["ink"], zorder=20)


def bitaxis(ax, bits, small=False):
    ax.set_xscale("log")
    ax.set_xticks(bits)
    ax.set_xticklabels([str(b) for b in bits])
    ax.set_xlim(0.85, 19)
    ax.set_xlabel("amplitude resolution (bits)")
    ax.minorticks_off()


# ------------------------------------------------------------------ fig 1 ----
def fig_framework():
    # The artwork is drawn at 174 mm and placed at 158 mm, so every point size
    # here loses 10 % in the journal.  The schematic therefore carries fewer
    # words than it used to and sets them a third larger: at 5.4 pt it was
    # unreadable in print.
    fig, ax = plt.subplots(figsize=(W2, 2.30))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.95)
    ax.axis("off")

    def card(x, y, w, h, fc="#ffffff", ec="#39485a", lw=0.7):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.09",
                                    fc=fc, ec=ec, lw=lw, zorder=2))

    def arrow(x1, x2, y):
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>",
                                     mutation_scale=7.5, lw=0.7, color="#39485a",
                                     shrinkA=0, shrinkB=0, zorder=4))

    def loc(x, y, w, h, pad=0.10):
        def m(u, v):
            u = np.asarray(u, float)
            v = np.asarray(v, float)
            return (x + pad + u * (w - 2 * pad), y + pad + v * (h - 2 * pad))
        return m

    Y, H, W = 1.72, 0.80, 1.15
    xs = [0.15 + i * (W + 0.30) for i in range(5)]

    card(xs[0], Y, W, H, fc=C["pale"])
    m = loc(xs[0], Y, W, H, 0.06)
    t = np.linspace(0, 1, 400)
    ax.plot(*m(t, 0.5 + 0.30 * np.sin(2 * np.pi * 7 * t) *
               (0.55 + 0.45 * np.sin(2 * np.pi * 1.1 * t))),
            color=C["coh"], lw=0.75, zorder=4)

    card(xs[1], Y, W, H, fc=C["cream"], ec="#8a6d3b")
    for i, sh in enumerate(("lin", "quant", "clip")):
        x0 = xs[1] + 0.06 + i * 0.345
        g0 = loc(x0, Y + 0.34, 0.30, 0.40, 0.01)
        u = np.linspace(0, 1, 200)
        if sh == "lin":
            v = u
        elif sh == "quant":
            v = (np.floor(u * 3) + 0.5) / 3
        else:
            v = np.clip((u - 0.5) * 2.7 + 0.5, 0.0, 1.0)
        ax.plot(*g0(u, v), color="#6d5527", lw=0.7, zorder=4)
        # no per-curve label: at 8 pt three words do not fit under 1.15 units
        # of canvas, and the caption names the three characteristics

    card(xs[2], Y, W, H)
    b = loc(xs[2], Y, W, H, 0.06)
    for i in range(4):
        yy = 0.20 + i * 0.20
        ax.plot(*b(np.array([0.04, 0.96]), np.array([yy, yy])), color=C["grey"], lw=0.5, zorder=4)
        x0 = b(0.26, 0)[0]
        ax.add_patch(Rectangle((x0, b(0, yy - 0.055)[1]), 0.34 * (b(1, 0)[0] - b(0, 0)[0]),
                               0.085, fc=C["coh"], alpha=0.32, ec="none", zorder=4))

    card(xs[3], Y, W, H)
    n = loc(xs[3], Y, W, H, 0.06)
    a = np.linspace(0, 1, 300)
    sp = (0.11 + 0.85 * np.exp(-((a - 0.15) / 0.020) ** 2)
          + 0.52 * np.exp(-((a - 0.40) / 0.017) ** 2)
          + 0.31 * np.exp(-((a - 0.65) / 0.015) ** 2)
          + 0.18 * np.exp(-((a - 0.90) / 0.014) ** 2)
          + 0.05 * np.random.default_rng(3).random(a.size))
    ax.plot(*n(a, sp), color=C["coh"], lw=0.65, zorder=4)
    ax.plot(*n(np.array([0.0, 1.0]), np.array([0.11, 0.11])), color=C["grey"],
            lw=0.4, ls=(0, (1, 1.5)), zorder=3)

    card(xs[4], Y, W, H)
    n2 = loc(xs[4], Y, W, H, 0.06)
    ax.plot(*n2(np.array([0.05, 0.95]), np.array([0.14, 0.14])), color=C["grey"], lw=0.4,
            ls=(0, (1, 1.5)), zorder=3)
    for k in range(1, 5):
        ax.plot(*n2(np.array([0.10 + k * 0.19, 0.10 + k * 0.19]),
                    np.array([0.14, 0.14 + 0.72 / k])), color=C["coh"], lw=1.1, zorder=4)

    card(7.28, Y, 2.68, H, fc="#eef4ef", ec="#2d6a4f")
    ax.plot([8.62, 8.62], [Y + 0.07, Y + H - 0.07], color="#9dbfae", lw=0.5, ls=(0, (2, 2)))
    ax.text(7.95, Y + H / 2, "$\\max_k$\ndetection", ha="center", va="center",
            fontsize=_fs(8.8), color="#2b5241", linespacing=1.35)
    ax.text(9.29, Y + H / 2, "$\\arg\\max_k$\nband choice", ha="center", va="center",
            fontsize=_fs(8.8), color="#2b5241", linespacing=1.35)

    for i in range(4):
        arrow(xs[i] + W + 0.03, xs[i + 1] - 0.03, Y + H / 2)
    arrow(xs[4] + W + 0.03, 7.25, Y + H / 2)

    labels = ("accelerometer\n$x(t)$", "memoryless\n$g(\\cdot)$",
              "filter bank\n$K$ bands", "normalised\nenvelope\nspectrum",
              "comb\n$L(\\alpha_0)$")
    for i, lab in enumerate(labels):
        for k, line in enumerate(lab.split("\n")):
            ax.text(xs[i] + W / 2, Y - 0.16 - 0.175 * k, line, ha="center",
                    va="center", fontsize=_fs(8.2), color=C["ink"])

    ax.add_patch(Rectangle((0.15, 0.22), 4.25, 0.86, fc="#fbf7ef", ec="none", zorder=1))
    ax.text(2.28, 0.65, "$h(\\rho)=\\sqrt{\\mathbb{E}\\,[g(\\rho Z)^{2}]}$,   "
                        "$\\eta(\\rho)=\\rho\\,h\\!'\\!(\\rho)/h(\\rho)$\n"
                        "the only channel through which $g$ acts",
            ha="center", va="center", fontsize=_fs(8.0), color="#6d5527", linespacing=1.7)
    ax.add_patch(Rectangle((4.60, 0.22), 5.25, 0.86, fc="#eef4ef", ec="none", zorder=1))
    ax.text(7.22, 0.65, "one $\\eta$ multiplies line and floor:\n"
                        "the ratio survives (8), kurtosis does not (10)",
            ha="center", va="center", fontsize=_fs(8.0), color="#2b5241", linespacing=1.7)

    ax.text(0.15, 2.80, "(a) acquisition", fontsize=_fs(9.4), fontweight="bold", color=C["ink"])
    ax.text(3.05, 2.80, "(b) statistic", fontsize=_fs(9.4), fontweight="bold", color=C["ink"])
    save(fig, "fig1_framework")


# ------------------------------------------------------------------ fig 2 ----
def fig_theory():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.05))
    rho = np.logspace(-2.4, 0, 120)

    ax = clean(axes[0], grid="both", minor=True)
    ax.loglog(rho, rho, color=C["grey"], lw=0.8, ls=(0, (1, 1.6)), label="linear")
    styles = {1: ("-", 1.0), 2: ((0, (4, 1.4)), 1.0), 3: ((0, (1.6, 1.2)), 1.0),
              4: ((0, (5, 1.2, 1, 1.2)), 0.55), 6: ("-", 0.45)}
    for b, (ls, al) in styles.items():
        ax.loglog(rho, T.h_quant(b, rho), color=C["coh"], ls=ls, lw=1.0, alpha=al,
                  label=f"$b={b}$")
    ax.set_xlabel("$\\rho/A$")
    ax.set_ylabel("$h(\\rho)/A$")
    ax.set_xlim(4e-3, 1.15)
    ax.set_ylim(4e-3, 1.8)
    ax.legend(loc="lower right", ncol=2, fontsize=_fs(6.2), columnspacing=0.7,
              handletextpad=0.35, borderpad=0.15, labelspacing=0.3,
              frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    tag(ax, "(a)")

    ax = clean(axes[1], grid="y", minor=True)
    ax.axhspan(-1.95, 0.05, color=C["green"], alpha=0.08, lw=0)
    for b, (ls, al) in styles.items():
        y = np.array([max(T.predicted_attenuation_db(b, r), -45) for r in rho])
        ax.semilogx(rho, y, color=C["kg"], ls=ls, lw=1.0, alpha=al)
    ax.axhline(0, color=C["grey"], lw=0.5, ls=(0, (1, 1.4)))
    ax.set_xlabel("$\\rho/A$")
    ax.set_ylabel("predicted modulation loss (dB)")
    ax.set_ylim(-42, 2.2)
    ax.set_xlim(4e-3, 1.1)
    ax.text(6.2e-3, -24, "$b=1$", fontsize=_fs(6.8), color=C["kg"])
    ax.text(6.2e-3, -13, "$b=2$", fontsize=_fs(6.8), color=C["kg"])
    ax.text(6.2e-3, -5.0, "$b=3$", fontsize=_fs(6.8), color=C["kg"])
    tag(ax, "(b)")

    ax = clean(axes[2], grid="y")
    bo = np.linspace(-6, 16, 90)
    y = np.array([T.clipping_attenuation_db(b) for b in bo])
    ax.plot(bo, y, color=C["kg"], lw=1.3)
    ax.fill_between(bo, y, 0, color=C["kg"], alpha=0.10, lw=0)
    ax.axhline(0, color=C["grey"], lw=0.5, ls=(0, (1, 1.4)))
    ax.axvspan(-3, 12, color=C["coh"], alpha=0.07, lw=0)
    ax.text(4.2, -16.4, "range swept in $\\S$6.4", fontsize=_fs(6.4), color=C["coh"],
            ha="center")
    ax.set_xlabel("clipping back-off (dB re $\\sigma_x$)")
    ax.set_ylabel("predicted modulation loss (dB)")
    ax.set_xlim(-6.5, 16.5)
    ax.set_ylim(-18.5, 1.8)
    ax.text(2.4, -8.2, "no plateau,\nno reversal\nof the ranking",
            fontsize=_fs(6.4), color=C["ink"], linespacing=1.4, ha="left", va="center")
    tag(ax, "(c)")
    fig.tight_layout(pad=0.35, w_pad=0.55)
    save(fig, "fig2_theory")


# ------------------------------------------------------------------ fig 3 ----
def fig_synthetic():
    bands = P.make_bands(12000, width=1000, hop=500, lo=800, hi=5500)
    f0 = 105.9
    rows = [("transient train, eq. (1)", T.burst_train, C["coh"]),
            ("modulated carrier, eq. (2)", T.am_signal, C["kg"])]
    bits = (16, 2, 1)
    NSEED = 8

    def level(gen, b, seed):
        x = gen(seed=seed)
        A = 1.02 * np.max(np.abs(x))
        y = P.quantize(x, b, full_scale=A) * A if b < 16 else x
        f, S = P.band_spectra(y, 12000, bands, 16384)
        L = [P.log_comb_db(P.comb_peaks(f, s, f0, 4)) for s in S]
        j = int(np.argmax(L))
        return L[j], f, S[j]

    fig, axes = plt.subplots(2, 3, figsize=(W2, 2.6), sharex=True, sharey=True)
    for r, (name, gen, col) in enumerate(rows):
        tab = {(b, s): level(gen, b, s) for b in bits for s in range(NSEED)}
        mean = {b: np.mean([tab[(b, s)][0] for s in range(NSEED)]) for b in bits}
        rep = min(range(NSEED), key=lambda s: abs(tab[(1, s)][0] - mean[1]))
        for c, b in enumerate(bits):
            ax = clean(axes[r, c], grid="y")
            _, f, s = tab[(b, rep)]
            m = f <= 700
            Sd = 10 * np.log10(np.maximum(s / np.median(s[m]), 1e-6))
            ax.plot(f[m], Sd[m], color=col, lw=0.6)
            for j in range(1, 5):
                ax.axvline(j * f0, color=C["grey"], lw=0.4, ls=(0, (1, 1.6)), zorder=0)
            ax.text(0.965, 0.90, f"$L$ = {mean[b]:.1f} dB", transform=ax.transAxes,
                    ha="right", va="top", fontsize=_fs(7.0), color=col, fontweight="bold")
            ax.set_ylim(-2, 21)
            ax.set_xlim(0, 700)
            ax.set_yticks([0, 10, 20])
            if r == 0:
                ax.set_title(f"{b}-bit", fontsize=_fs(7.6), pad=2.5)
            if c == 0:
                ax.set_ylabel("envelope spectrum\n(dB re local floor)", fontsize=_fs(7.6))
            if r == 1:
                ax.set_xlabel("$\\alpha$ (Hz)")
        # the row tag and the row title share one string: two separate texts at the
        # same anchor collide, which is what put the bold (a) on top of the title
        axes[r, 0].text(0.0, 1.33, "(a)" if r == 0 else "(b)", transform=axes[r, 0].transAxes,
                        fontsize=_fs(8.2), va="bottom", ha="left", fontweight="bold", color=C["ink"])
        axes[r, 0].text(0.105, 1.33, name, transform=axes[r, 0].transAxes, fontsize=_fs(7.2),
                        va="bottom", ha="left", color=col)
    fig.tight_layout(pad=0.30, h_pad=0.90, w_pad=0.30)
    fig.subplots_adjust(left=0.105, top=0.775, bottom=0.125)
    save(fig, "fig3_synthetic")


# ------------------------------------------------------------------ fig 4 ----
def fig_validation():
    d = pd.read_csv(os.path.join(RES, "theory_validation.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(W2, 4.05))

    ax = clean(axes[0, 0], grid="both")
    ax.axhspan(-5.2, 0.4, color=C["green"], alpha=0.06, lw=0)
    ax.plot([-45, 3], [-45, 3], color=C["grey"], lw=0.6, ls=(0, (1, 1.6)))
    ax.axvline(0, color=C["grey"], lw=0.5, ls=(0, (1, 1.6)))
    rng = np.random.default_rng(1)
    for b, mk, col in zip((1, 2, 3, 4, 6), "ovsD^",
                          (C["kg"], "#c56a3f", C["kurt"], C["green"], C["coh"])):
        s = d[(d.bits == b) & d.cls.isin(["OR", "IR"])]
        px = np.clip(s["pred"].values, -14.4, 2)
        ax.plot(px + rng.normal(0, 0.07, px.size), s["meas"].values, mk, ms=2.4,
                mfc="none", mew=0.55, color=col, alpha=0.55, label=f"$b={b}$")
    ax.set_xlim(-15.4, 2.2)
    ax.set_ylim(-8.0, 1.2)
    ax.set_xlabel("predicted loss (dB, clipped at $-14$)")
    ax.set_ylabel("measured loss (dB)")
    ax.text(-8.6, -7.5, "$b=1$: the prediction is total loss,\nthe measurement is 5 dB",
            fontsize=_fs(6.4), color=C["kg"], va="bottom", ha="left", linespacing=1.35)
    ax.legend(loc="center left", bbox_to_anchor=(0.03, 0.52), ncol=1,
              handletextpad=0.35, borderpad=0.2, labelspacing=0.35)
    tag(ax, "(a)")

    ax = clean(axes[0, 1], grid="y")
    g = d.groupby(["cls", "bits"]).agg(meas=("meas", "median"),
                                       q1=("meas", lambda v: v.quantile(.25)),
                                       q3=("meas", lambda v: v.quantile(.75)),
                                       pred=("pred", "median")).reset_index()
    for cls, col, mk in (("OR", C["coh"], "o"), ("IR", C["green"], "s"), ("B", C["kurt"], "^")):
        s = g[g.cls == cls]
        ax.fill_between(s["bits"], s["q1"], s["q3"], color=col, alpha=0.13, lw=0)
        ax.plot(s["bits"], s["meas"], mk + "-", color=col, mfc="white", mew=0.8, ms=4.2,
                label=f"{cls}, measured")
    s = g[g.cls == "OR"]
    ax.plot(s["bits"], s["pred"].clip(lower=-16), color=C["grey"], lw=0.9,
            ls=(0, (4, 1.5)), label="OR, predicted")
    ax.axhline(0, color=C["grey"], lw=0.5, ls=(0, (1, 1.6)))
    ax.set_ylim(-17.2, 1.2)
    ax.set_ylabel("median loss (dB)")
    ax.legend(loc="lower right", ncol=1, columnspacing=0.8, handletextpad=0.4,
              borderpad=0.2, labelspacing=0.28)
    bitaxis(ax, [1, 2, 3, 4, 6, 8])
    tag(ax, "(b)")

    # (c) Van Vleck: the one-bit autocorrelation against (2/pi) arcsin r
    z = np.load(os.path.join(RES, "arcsine_points.npz"))
    ax = clean(axes[1, 0], grid="both")
    ax.plot([0, 1], [0, 1], color=C["grey"], lw=0.6, ls=(0, (1, 1.6)))
    series = (("cwru", "CWRU windows", C["coh"], "s", 0.045, 2.2, 0.40, 2),
              ("burst", "transient train", C["kg"], "^", 0.091, 3.0, 0.75, 3),
              ("gauss", "Gaussian noise", C["green"], "o", 0.010, 2.4, 0.90, 4))
    for key, lab, col, mk, err, ms, al, zo in series:
        ax.plot(z[key + "_pred"], z[key + "_ry"], mk, ms=ms, mfc="none", mew=0.55,
                color=col, alpha=al, zorder=zo,
                label=f"{lab}, median err {err:.2f}")
    ax.set_xlim(-0.05, 1.02)
    ax.set_ylim(-0.05, 1.02)
    ax.set_xlabel("$(2/\\pi)\\arcsin r_x(\\tau)$")
    ax.set_ylabel("measured $R_y(\\tau)/R_y(0)$ at one bit")
    ax.legend(loc="upper left", fontsize=_fs(6.3), handletextpad=0.4, borderpad=0.2,
              labelspacing=0.25)
    tag(ax, "(c)")

    # (d) exact gain invariance at one bit
    gp = pd.read_csv(os.path.join(RES, "arcsine_gain.csv"))
    ax = clean(axes[1, 1], grid="y")
    for sc, col, mk, lab in ((1.0, C["grey"], None, "full scale"),
                             (0.5, C["kurt"], "s", "$-6$ dB"),
                             (0.2, C["kg"], "^", "$-14$ dB")):
        v = gp[gp.scale == sc].sort_values("bits")
        if mk is None:
            ax.axhline(0, color=col, lw=1.0, label=lab)
        else:
            ax.plot(v["bits"], v["dL"], mk + "-", color=col, mfc="white", mew=0.9, ms=4.4,
                    label=lab)
    ax.axvspan(0.85, 1.25, color=C["coh"], alpha=0.09, lw=0)
    ax.set_ylim(-5.6, 0.9)
    ax.set_ylabel("change in harmonic level (dB)")
    ax.legend(loc="lower right", fontsize=_fs(6.8), handletextpad=0.4, borderpad=0.2)
    ax.text(1.05, -3.15, "exactly invariant", fontsize=_fs(6.3),
            color=C["coh"], ha="left", va="center")
    bitaxis(ax, [1, 2, 3, 4, 6, 8, 16])
    tag(ax, "(d)")

    fig.tight_layout(pad=0.35, h_pad=0.85, w_pad=0.55)
    save(fig, "fig4_validation")


# ------------------------------------------------------------------ fig 5 ----
def fig_bandchoice():
    df = pd.read_csv(os.path.join(RES, "cwru_bits.csv"))
    df = df[df.snr == -99]
    centre = (df["kg_lo"] + df["kg_hi"]) / 2 / 1000
    bits = [1, 2, 3, 4, 6, 8, 16]

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.35))

    ax = clean(axes[0], grid="x")
    ax.axvspan(2.0, 5.0, color=C["green"], alpha=0.07, lw=0)
    ax.text(3.5, len(bits) - 0.42, "resonance of this rig", fontsize=_fs(6.4),
            color=C["green"], ha="center", va="top")
    for i, b in enumerate(bits):
        v = centre[df.bits == b].dropna().values
        v = v[np.isfinite(v)]
        kde_x = np.linspace(0, 6.5, 260)
        # simple gaussian kernel density, no scipy dependency on bandwidth rules
        h = 1.06 * np.std(v) * v.size ** (-1 / 5)
        dens = np.exp(-0.5 * ((kde_x[:, None] - v[None, :]) / h) ** 2).sum(1)
        dens = dens / dens.max() * 0.46
        y0 = len(bits) - 1 - i
        ax.fill_between(kde_x, y0, y0 + dens, color=C["kg"], alpha=0.22, lw=0)
        ax.plot(kde_x, y0 + dens, color=C["kg"], lw=0.8)
        ax.plot([np.median(v)], [y0 + 0.02], "|", color=C["ink"], ms=6, mew=1.0)
        ax.text(6.42, y0 + 0.06, f"{np.median(v):.2f}", fontsize=_fs(6.6), ha="right",
                color=C["ink"])
    ax.set_yticks(range(len(bits)))
    ax.set_yticklabels([f"{b}-bit" for b in reversed(bits)])
    ax.set_xlim(0, 6.5)
    ax.set_ylim(-0.45, len(bits) + 0.15)
    ax.set_xlabel("kurtogram-selected band centre (kHz)")
    tag(ax, "(a)", x=0.02, y=0.98)

    ax = clean(axes[1], grid="y")
    ax.axhspan(2.0, 5.0, color=C["green"], alpha=0.07, lw=0)
    med_kg = [np.median(centre[df.bits == b].values) for b in bits]
    ab = pd.read_csv(os.path.join(RES, "ablations.csv"))
    ab = ab[ab.nh == 4]
    TRUE = {"OR": "or", "IR": "ir", "B": "b"}
    ab = ab[[TRUE.get(c) == k for c, k in zip(ab.cls, ab.key)]]
    ab = ab[ab.cls != "N"]
    cb = [16, 8, 4, 2, 1]
    MED = 1.3   # centre of band 0 is (800+1800)/2 kHz, hop 0.5 kHz
    med_coh = [MED + 0.5 * np.median(ab[ab.bits == b].band.values) for b in cb]
    ax.plot(bits, med_kg, "o-", color=C["kg"], mfc="white", mew=0.9, ms=4.6,
            label="kurtogram")
    ax.plot(cb, med_coh, "s-", color=C["coh"], mfc="white", mew=0.9, ms=4.6,
            label="coherence comb")
    ax.text(3.55, 4.88, "resonance", fontsize=_fs(6.3), color=C["green"], ha="left")
    ax.set_ylim(0.95, 5.35)
    ax.set_ylabel("median selected band centre (kHz)")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
    bitaxis(ax, bits)
    ax.text(1.12, med_kg[0] - 0.34, "$1.55$", fontsize=_fs(6.6), color=C["kg"])
    ax.text(1.12, med_coh[-1] + 0.16, "$3.3$", fontsize=_fs(6.6), color=C["coh"])
    tag(ax, "(b)")
    fig.tight_layout(pad=0.35, w_pad=0.7)
    save(fig, "fig5_bandchoice")


# ------------------------------------------------------------------ fig 6 ----
def _roc(pos, neg):
    v = np.concatenate([pos, neg])
    lab = np.r_[np.ones(pos.size), np.zeros(neg.size)]
    o = np.argsort(-v)
    lab = lab[o]
    tp = np.cumsum(lab)
    fp = np.cumsum(1 - lab)
    return fp / neg.size, tp / pos.size


def fig_detection():
    s = pd.read_csv(os.path.join(RES, "cwru_bits_summary.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.15))

    ax = clean(axes[0], grid="y")
    for name, key, col, mk in (("coherence", "COH", C["coh"], "o"),
                               ("kurtogram", "KG", C["kg"], "s"),
                               ("kurtosis", "KURT", C["kurt"], "^")):
        v = s[s.snr == -99].sort_values("bits")
        ax.plot(v["bits"], v[f"auc_{key}"], mk + "-", color=col, mfc="white", mew=0.9,
                ms=4.4, label=name)
    ax.axhspan(0.854, 0.874, color=C["coh"], alpha=0.10, lw=0, label="$\\pm0.01$")
    ax.set_ylim(0.64, 1.0)
    ax.set_ylabel("AUC, fault versus healthy")
    ax.legend(loc="lower left", ncol=1, handlelength=1.6)
    bitaxis(ax, [1, 2, 3, 4, 6, 8, 16])
    tag(ax, "(a)")

    ax = clean(axes[1], grid="both")
    d = pd.read_csv(os.path.join(RES, "cwru_bits.csv"))
    d = d[d.snr == -99]
    Lall = [f"L{k}_{c}" for c in ("or", "ir", "b") for k in range(8)]
    for b, ls in ((16, (0, (4, 1.5))), (1, "-")):
        g = d[d.bits == b]
        sc = {}
        sc["COH"] = (g[Lall].max(axis=1).values, (g.cls == "N").values)
        sc["KG"] = (g[[f"kgL_{c}" for c in ("or", "ir", "b")]].max(axis=1).values,
                    (g.cls == "N").values)
        sc["KURT"] = (g[[f"k{k}" for k in range(8)]].max(axis=1).values, (g.cls == "N").values)
        # the three detectors share a panel with no markers, so in a greyscale
        # print only hue separates them; a distinct stroke weight per detector
        # keeps them apart in black and white as well
        for name, key, col, wt in (("coherence", "COH", C["coh"], 1.30),
                                   ("kurtogram", "KG", C["kg"], 1.00),
                                   ("kurtosis", "KURT", C["kurt"], 0.78)):
            v, isn = sc[key]
            fp, tp = _roc(v[~isn], v[isn])
            ax.plot(fp * 100, tp * 100, color=col, ls=ls, lw=wt * (1.0 if b == 1 else 0.85),
                    label=name if b == 1 else None)
    ax.set_xscale("log")
    ax.set_xlim(0.9, 30)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 2, 5, 10, 20])
    ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_xlabel("false alarm (\\%)")
    ax.set_ylabel("detection rate (\\%)")
    ax.text(1.05, 6, "solid: 1-bit\ndashed: 16-bit", fontsize=_fs(6.3), color=C["grey"],
            linespacing=1.35)
    ax.legend(loc="lower right", ncol=1, fontsize=_fs(6.8))
    tag(ax, "(b)")

    ax = clean(axes[2], grid="y")
    for name, key, col, mk in (("coherence", "COH", C["coh"], "o"),
                               ("kurtogram", "KG", C["kg"], "s"),
                               ("kurtosis", "KURT", C["kurt"], "^")):
        v = s[s.snr == -10.0].sort_values("bits")
        ax.plot(v["bits"], v[f"auc_{key}"], mk + "-", color=col, mfc="white", mew=0.9, ms=4.4)
    ax.set_ylim(0.40, 0.82)
    ax.set_ylabel("AUC at $-10$ dB SNR")
    bitaxis(ax, [1, 2, 3, 4, 6, 8, 16])
    tag(ax, "(c)")
    fig.tight_layout(pad=0.35, w_pad=0.65)
    save(fig, "fig6_detection")


# ------------------------------------------------------------------ fig 7 ----
def fig_classification():
    d = pd.read_csv(os.path.join(RES, "cwru_classification.csv"))
    d = d[d.snr == -99]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.2))

    ax = clean(axes[0], grid="x")
    fams = [("CYCLIC", "cyclic signature", C["coh"]), ("CONTRAST", "band contrast", C["purple"]),
            ("KG", "kurtogram band", C["kg"]), ("KURT", "band kurtosis", C["kurt"])]
    for i, (fam, lab, col) in enumerate(fams):
        a16 = d[(d.family == fam) & (d.bits == 16) & (d.task == "type")].acc.iloc[0]
        a1 = d[(d.family == fam) & (d.bits == 1) & (d.task == "type")].acc.iloc[0]
        ax.plot([a1, a16], [i, i], color=col, lw=1.6, alpha=0.45, zorder=2,
                solid_capstyle="round")
        ax.plot([a16], [i], "o", color="white", mec=col, mew=1.2, ms=5.4, zorder=3)
        ax.plot([a1], [i], "o", color=col, mec=col, ms=5.4, zorder=3)
        ax.text(a16 + 0.008, i + 0.20, f"{a16:.3f}", fontsize=_fs(6.3), color=col, ha="left")
        ax.text(a1 - 0.008, i - 0.26, f"{a1:.3f}", fontsize=_fs(6.3), color=col, ha="right")
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([f[1] for f in fams])
    ax.set_xlim(0.48, 0.86)
    ax.set_ylim(-0.6, len(fams) - 0.35)
    ax.set_xlabel("accuracy, four classes")
    ax.text(0.515, len(fams) - 0.55, "filled: 1-bit     open: 16-bit", fontsize=_fs(6.4),
            color=C["grey"])
    tag(ax, "(a)", x=0.02, y=0.98)

    ax = clean(axes[1], grid="y")
    for fam, col, mk, lab in (("CYCLIC", C["coh"], "o", "cyclic signature"),
                              ("KG", C["kg"], "s", "kurtogram band"),
                              ("KURT", C["kurt"], "^", "band kurtosis")):
        g = d[(d.task == "grade") & (d.family == fam)].sort_values("bits")
        ax.plot(g["bits"], g["acc"], marker=mk, color=col, mfc="white", mew=0.9,
                ms=4.4, label=lab)
    ax.set_ylim(0.30, 1.02)
    ax.set_ylabel("accuracy, twelve classes")
    ax.legend(loc="lower right", fontsize=_fs(6.8))
    bitaxis(ax, [1, 2, 3, 4, 6, 8, 16])
    ax.text(1.08, 0.318, "$0.354$", fontsize=_fs(6.5), color=C["kg"])
    ax.text(1.08, 0.800, "$0.783$", fontsize=_fs(6.5), color=C["kurt"])
    ax.annotate("kurtosis becomes a\nband-energy feature",
                xy=(2.6, 0.838), xytext=(6.35, 0.955), fontsize=_fs(6.4), color=C["kurt"],
                ha="right", linespacing=1.35,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=C["kurt"],
                                connectionstyle="arc3,rad=0.22"))
    tag(ax, "(b)")
    fig.tight_layout(pad=0.35, w_pad=0.6)
    save(fig, "fig7_classification")


# ------------------------------------------------------------------ fig 8 ----
def fig_clipping():
    s = pd.read_csv(os.path.join(RES, "cwru_clip_summary.csv"))
    s = s[s.snr == -99].sort_values("clip")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.2))

    ax = clean(axes[0], grid="y")
    for name, key, col, mk in (("coherence", "COH", C["coh"], "o"),
                               ("kurtogram", "KG", C["kg"], "s"),
                               ("kurtosis", "KURT", C["kurt"], "^")):
        ax.plot(s["clip"], s[f"auc_{key}"], mk + "-", color=col, mfc="white", mew=0.9,
                ms=4.4, label=name)
    ax.invert_xaxis()
    ax.set_ylim(0.64, 0.96)
    ax.set_xlabel("clipping back-off (dB re $\\sigma_x$)")
    ax.set_ylabel("AUC")
    ax.legend(loc="lower right")
    ax.annotate("", xy=(-3, 0.903), xytext=(3.0, 0.86), textcoords="data",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=C["coh"],
                                connectionstyle="arc3,rad=0.25"))
    ax.text(6.6, 0.845, "$\\Delta$ 0.055", fontsize=_fs(6.5), color=C["coh"])
    ax.annotate("", xy=(6, 0.685), xytext=(9.6, 0.72), textcoords="data",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=C["kurt"],
                                connectionstyle="arc3,rad=-0.2"))
    ax.text(10.1, 0.700, "$\\Delta$ 0.180", fontsize=_fs(6.5), color=C["kurt"], ha="right")
    tag(ax, "(a)")

    ax = clean(axes[1], grid="y")
    base = s["med1_COH"].iloc[-1]
    ax.plot(s["clip"], s["med1_COH"] - base, "o-", color=C["coh"], mfc="white", mew=0.9,
            ms=4.4, label="harmonic level")
    ax.plot(s["clip"], s["med0_COH"] - base, "s--", color=C["coh"], alpha=0.55, mfc="white",
            mew=0.9, ms=4.0, label="guard-ring floor")
    bo = np.linspace(-3, 12, 40)
    ax.plot(bo, [T.clipping_attenuation_db(b) for b in bo], color=C["kg"], lw=1.1,
            ls=(0, (4, 1.5)), label="predicted, eq. (8)")
    ax.invert_xaxis()
    ax.set_ylim(-13, 0.8)
    ax.set_xlabel("clipping back-off (dB re $\\sigma_x$)")
    ax.set_ylabel("change from the 12 dB setting (dB)")
    ax.legend(loc="lower left", fontsize=_fs(6.8))
    ax.text(-2.6, -1.15, "$-1.7$ dB", fontsize=_fs(6.6), color=C["coh"], ha="right")
    ax.text(4.9, -9.9, "conservative:\nthe floor falls with the line",
            ha="left", va="center", fontsize=_fs(6.4), color=C["kg"])
    tag(ax, "(b)")
    fig.tight_layout(pad=0.35, w_pad=0.6)
    save(fig, "fig8_clipping")


# ------------------------------------------------------------------ fig 9 ----
def fig_xjtu():
    rp = os.path.join(RES, "xjtu_rul.csv")
    ap = os.path.join(RES, "xjtu_alarm.csv")
    if not (os.path.exists(rp) and os.path.exists(ap)):
        print("xjtu results missing, skipped")
        return
    d = pd.read_csv(rp)
    a = pd.read_csv(ap)
    a["mode"] = a.bearing.map(d.drop_duplicates("bearing").set_index("bearing")["mode"])
    BEAR = "Bearing1_1"
    fig, axes = plt.subplots(2, 2, figsize=(W2, 3.85))
    ax1, ax2, ax3, ax4 = axes.ravel()
    STY = ((16, "-", C["coh"], 1.25), (4, (0, (4, 1.4)), C["green"], 1.0),
           (2, (0, (1.6, 1.2)), C["kurt"], 1.0), (1, "-", C["kg"], 0.9))

    g = d[d.bearing == BEAR]
    for ax in (ax1, ax2):
        clean(ax, grid="y")
    for bits, ls, c, lw in STY:
        s = g[g.bits == bits].set_index("rec")
        life = s.index.values / (s["nrec"].iloc[0] - 1)
        ax1.plot(life, s.idx - s.idx.iloc[:8].median(), color=c, lw=lw,
                 linestyle=ls, label=f"{bits} bit")
        ax2.plot(life, s["kurt"] / s["kurt"].iloc[:8].median(), color=c, lw=lw,
                 linestyle=ls)
    ax1.axhline(0, color=C["grey"], lw=0.45, ls=(0, (1, 1.4)))
    ax1.set_ylim(-2.0, 16.0)
    ax1.set_ylabel("cyclic index (dB re baseline)")
    ax1.set_xlabel("fraction of life")
    ax1.legend(loc="upper left", ncol=2, fontsize=_fs(6.6), columnspacing=0.9,
               handletextpad=0.4, borderpad=0.2)
    ax1.set_title(f"(a) {BEAR}, outer race", fontsize=_fs(7.8), pad=2.5)
    ax2.axhline(1, color=C["grey"], lw=0.45, ls=(0, (1, 1.4)))
    ax2.axhspan(0.85, 1.15, color=C["grey"], alpha=0.10, lw=0)
    ax2.set_ylim(0.55, 3.25)
    ax2.set_ylabel("band kurtosis (re baseline)")
    ax2.set_xlabel("fraction of life")
    ax2.set_title("(b) the same records, kurtosis", fontsize=_fs(7.8), pad=2.5)
    ax2.text(0.97, 0.70, "baseline band", fontsize=_fs(6.2), color=C["grey"], ha="right")

    POS = [0, 1, 2, 3]
    LBL = ["16", "4", "2", "1"]
    BITS = [16, 4, 2, 1]
    for ax in (ax3, ax4):
        clean(ax, grid="y")
    for name, c, col, mk in (("cyclic index", "idx", C["coh"], "o"),
                             ("band kurtosis", "kurt", C["kurt"], "^")):
        s = a[(a.col == c) & a.detected & (a["mode"] != "CAGE")]
        med = [s[s.bits == b].life.median() for b in BITS]
        for i, b in enumerate(BITS):
            v = s[s.bits == b].life.values
            jit = 0.10 * np.linspace(-1, 1, max(v.size, 2))[:v.size]
            ax3.plot(np.full(v.size, POS[i]) + jit, v, mk, ms=2.4, mfc="none",
                     mec=col, mew=0.5, alpha=0.35)
        ax3.plot(POS, med, "-", color=col, lw=1.5, marker=mk, mfc="white", mew=1.0,
                 ms=5.0, label=name, zorder=5)
    ax3.set_xticks(POS)
    ax3.set_xticklabels(LBL)
    ax3.set_xlabel("bit depth")
    ax3.set_ylabel("alarm, fraction of life")
    ax3.set_ylim(-0.03, 1.05)
    # no legend here: the two series are labelled in panel (d), and a box would
    # hide the individual failure markers that carry the scatter
    ax3.set_title("(c) alarm location, twelve race failures", fontsize=_fs(7.8), pad=2.5)

    f = pd.read_csv(os.path.join(RES, "xjtu_holdout.csv"))
    h = f.groupby(["col", "bits"]).agg(k=("k", "sum"), n=("n", "sum"))
    for c, col, lab, mk, dy, va in (
            ("idx", C["coh"], "cyclic index", "o", -0.40, "top"),
            ("kurt", C["kurt"], "band kurtosis", "^", 0.45, "bottom")):
        y = [100 * h.loc[(c, b), "k"] / h.loc[(c, b), "n"] for b in BITS]
        ax4.plot(POS, y, "-", color=col, lw=1.4, marker=mk, mfc="white", mew=1.0, ms=4.8,
                 label=lab)
        for i, ha, dx in ((0, "left", 0.16), (len(y) - 1, "right", -0.16)):
            ax4.text(POS[i] + dx, y[i] + dy, f"{y[i]:.1f}", fontsize=_fs(6.4),
                     color=col, ha=ha, va=va)
    ax4.set_xticks(POS)
    ax4.set_xticklabels(LBL)
    ax4.set_xlabel("bit depth")
    ax4.set_ylabel("crossings per 100 records")
    ax4.set_ylim(-1.1, 13.3)
    ax4.legend(loc="center right", bbox_to_anchor=(1.0, 0.68), fontsize=_fs(6.8))
    ax4.set_title("(d) false alarms on the early-life hold-out", fontsize=_fs(7.8), pad=2.5)
    fig.tight_layout(pad=0.35, h_pad=0.9, w_pad=0.6)
    save(fig, "fig9_xjtu")


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if "all" in which or "1" in which:
        fig_framework()
    if "all" in which or "2" in which:
        fig_theory()
    if "all" in which or "3" in which:
        fig_synthetic()
    if "all" in which or "4" in which:
        fig_validation()
    if "all" in which or "5" in which:
        fig_bandchoice()
    if "all" in which or "6" in which:
        fig_detection()
    if "all" in which or "7" in which:
        fig_classification()
    if "all" in which or "8" in which:
        fig_clipping()
    if "all" in which or "9" in which:
        fig_xjtu()
