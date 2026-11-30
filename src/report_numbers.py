"""Collect every number quoted in Sections 6 and 7 from the archived CSVs.

The manuscript must be regenerable from results/ alone, so this script prints a
single report that the text is written against.  It does not recompute any
signal processing; it only reduces the stored per-window scores.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results")
OUT = []


def say(*a):
    line = " ".join(str(x) for x in a)
    OUT.append(line)
    print(line)


def auc(pos, neg):
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    s = pd.Series(allv)
    ranks = s.rank(method="average").values
    r1 = ranks[: len(pos)].sum()
    return (r1 - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# ---------------------------------------------------------------- detection
d = pd.read_csv(os.path.join(R, "cwru_bits.csv"))
d = d[(d["snr"] == -99.0) & (d["clip"].isna() | (d["clip"] == -99.0))]
KEEP = [1, 2, 3, 4, 6, 8, 16]
say("=== blind detection, clean (Table 4) ===")
for b in KEEP:
    g = d[d["bits"] == b]
    say(f"b={b:2d}  n0={int((g.cls=='N').sum())} n1={int((g.cls!='N').sum())}  "
        f"COH max={g.Lavg_or.max():.2f} {g.Lavg_ir.max():.2f} {g.Lavg_b.max():.2f}")

summ = pd.read_csv(os.path.join(R, "cwru_bits_summary.csv"))
say("\n=== summary AUC / Pd (clean) ===")
s = summ[(summ.snr == -99.0) & summ.bits.isin(KEEP)]
say(s[["bits", "auc_COH", "pd_COH", "auc_KG", "pd_KG", "auc_KURT", "pd_KURT"]]
    .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

say("\n=== per-class AUC, recomputed from per-window scores ===")
cols = {c: [f"L{k}_{c}" for k in range(8)] for c in ("or", "ir", "b")}
rows = []
for b in sorted(d["bits"].unique()):
    g = d[d["bits"] == b]
    h = g[g.cls == "N"]
    row = {"bits": b}
    for c in ("or", "ir", "b"):
        v = g[cols[c]].max(axis=1)
        vh = h[cols[c]].max(axis=1)
        row[c] = auc(v[g.cls != "N"][: 0].tolist(), []) if False else np.nan
        row[c] = auc(v[g.cls != "N"].values, vh.values)
        # within class only: that fault type against healthy
        row[c + "_1"] = auc(v[g.cls == {"or": "OR", "ir": "IR", "b": "B"}[c]].values, vh.values)
    rows.append(row)
pc = pd.DataFrame(rows)
say(pc[["bits", "or_1", "ir_1", "b_1"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

say("\n=== same, but blind max over bands and orders ===")
Lall = [f"L{k}_{c}" for c in ("or", "ir", "b") for k in range(8)]
for b in sorted(d["bits"].unique()):
    g = d[d["bits"] == b]
    v = g[Lall].max(axis=1)
    out = [f"b={b:2d}"]
    for c, nm in (("OR", "or"), ("IR", "ir"), ("B", "b")):
        out.append(f"{c} {auc(v[g.cls==c].values, v[g.cls=='N'].values):.3f}")
    say("  ".join(out))

# ------------------------------------------------------------ band choices
say("\n=== band selection (Tables 3) ===")
for b in sorted(d["bits"].unique()):
    g = d[d["bits"] == b]
    ctr = (g.kg_lo + g.kg_hi) / 2.0
    idx = g[Lall].values.argmax(axis=1) % 8
    say(f"b={b:2d}  kg centre median {ctr.median()/1e3:.2f} kHz, "
        f"IQR {ctr.quantile(.25)/1e3:.2f}-{ctr.quantile(.75)/1e3:.2f}, "
        f"share>2kHz {(ctr>2000).mean():.2f} | coh band median {np.median(idx):.0f}")

# --------------------------------------------------------- classification
say("\n=== classification (Table 5) ===")
cl = pd.read_csv(os.path.join(R, "cwru_classification.csv"))
cl = cl[cl.snr == -99.0]
cl = cl[cl.bits.isin(KEEP)]
piv = cl.pivot_table(index="bits", columns=["task", "family"], values="acc")
say(piv.round(3).to_string())
say("\n-- leave-one-record-out --")
piv2 = cl.pivot_table(index="bits", columns=["task", "family"], values="acc_file")
say(piv2.round(3).to_string())

# ------------------------------------------------------------------ clip
say("\n=== clipping (Table / Fig 8) ===")
cp = pd.read_csv(os.path.join(R, "cwru_clip_summary.csv"))
say(cp[["clip", "auc_COH", "pd_COH", "auc_KG", "pd_KG", "auc_KURT", "pd_KURT"]]
    .sort_values("clip").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
say(f"COH range {cp.auc_COH.min():.3f}-{cp.auc_COH.max():.3f} "
    f"({cp.auc_COH.max()-cp.auc_COH.min():.3f})")
say(f"KURT range {cp.auc_KURT.min():.3f}-{cp.auc_KURT.max():.3f} "
    f"({cp.auc_KURT.max()-cp.auc_KURT.min():.3f})")
say(f"KG range {cp.auc_KG.min():.3f}-{cp.auc_KG.max():.3f} "
    f"({cp.auc_KG.max()-cp.auc_KG.min():.3f})")

# --------------------------------------------------------------- noise
say("\n=== additive noise (-10 dB) ===")
n = summ[(summ.snr == -10.0) & summ.bits.isin(KEEP)]
say(n[["bits", "auc_COH", "auC_KG" if "auC_KG" in n else "auc_KG", "auc_KURT"]]
    .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ------------------------------------------------------------- ablation
say("\n=== ablations ===")
ab = pd.read_csv(os.path.join(R, "ablations.csv"))
say(ab.keys() if hasattr(ab, "keys") else "")
say("bits present:", sorted(ab.bits.unique())[:20])
say("dith values:", sorted(ab.dith.unique()))
say("nh values:", sorted(ab.nh.unique()))
say("bands:", sorted(ab.band.unique()))
say("rows", len(ab))

# ---------------------------------------------------------- theory check
say("\n=== theory validation ===")
tv = pd.read_csv(os.path.join(R, "theory_validation.csv"))
say(tv.columns.tolist())
say(tv.head(4).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

with open(os.path.join(R, "report_numbers.txt"), "w") as f:
    f.write("\n".join(OUT))
print("\nwrote results/report_numbers.txt")
