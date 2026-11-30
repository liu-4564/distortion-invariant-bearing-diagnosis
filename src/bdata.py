"""Dataset access: CWRU 12 kHz drive-end set and XJTU-SY run-to-failure set.

CWRU file table follows the official 12k Drive End Bearing Fault Data page.
Kinematics are those of the 6205-2RS JEM SKF deep-groove ball bearing used in
the drive-end position (orders multiplied by the shaft rotation frequency).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import scipy.io as sio

#: Data locations.  Point BCS_DATA at a directory that holds ``cwru12k/`` and
#: ``XJTU-SY_Bearing_Datasets/``; the individual variables override it.
_DATA = os.environ.get("BCS_DATA", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data"))

CWRU_ROOT = os.environ.get("BCS_CWRU", os.path.join(_DATA, "cwru12k"))
XJTU_ROOT = os.environ.get("BCS_XJTU", os.path.join(_DATA, "XJTU-SY_Bearing_Datasets"))
PADERBORN = os.environ.get("BCS_PADERBORN", os.path.join(_DATA, "paderborn"))

FS_CWRU = 12000.0
FS_XJTU = 25600.0

#: 6205-2RS JEM SKF, drive end (orders)
#: 6205-2RS JEM SKF: 9 rolling elements, d_b = 7.94 mm, D_p = 39.04 mm, contact
#: angle 0.  These are the *physical* orders: BSF is the ball spin rate, and the
#: ball defect rate is 2 x BSF = 4.7135, which is the value quoted as "BSF" in the
#: CWRU documentation and applied by f_fault below.  Writing 4.7135 here as well
#: would square the factor of two and put the comb on the second harmonic.
ORDERS = {"OR": 3.5848, "IR": 5.4152, "B": 2.3567, "FTF": 0.3983}

RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}

#: (file stem, class, severity in inches, load in hp)
CWRU_TABLE = [
    ("97", "N", 0, 0), ("98", "N", 0, 1), ("99", "N", 0, 2), ("100", "N", 0, 3),
    ("105", "IR", 7, 0), ("106", "IR", 7, 1), ("107", "IR", 7, 2), ("108", "IR", 7, 3),
    ("118", "B", 7, 0), ("119", "B", 7, 1), ("120", "B", 7, 2), ("121", "B", 7, 3),
    ("130", "OR", 7, 0), ("131", "OR", 7, 1), ("132", "OR", 7, 2), ("133", "OR", 7, 3),
    ("169", "IR", 14, 0), ("170", "IR", 14, 1), ("171", "IR", 14, 2), ("172", "IR", 14, 3),
    ("185", "B", 14, 0), ("186", "B", 14, 1), ("187", "B", 14, 2), ("188", "B", 14, 3),
    ("197", "OR", 14, 0), ("198", "OR", 14, 1), ("199", "OR", 14, 2), ("200", "OR", 14, 3),
    ("209", "IR", 21, 0), ("210", "IR", 21, 1), ("211", "IR", 21, 2), ("212", "IR", 21, 3),
    ("222", "B", 21, 0), ("223", "B", 21, 1), ("224", "B", 21, 2), ("225", "B", 21, 3),
    ("234", "OR", 21, 0), ("235", "OR", 21, 1), ("236", "OR", 21, 2), ("237", "OR", 21, 3),
    ("3001", "IR", 28, 0), ("3002", "IR", 28, 1), ("3003", "IR", 28, 2), ("3004", "IR", 28, 3),
    ("3005", "B", 28, 0), ("3006", "B", 28, 1), ("3007", "B", 28, 2), ("3008", "B", 28, 3),
]


@dataclass
class Record:
    x: np.ndarray       # drive-end acceleration, 12 kHz
    fs: float
    cls: str            # N / IR / B / OR
    severity: int       # thousandths of an inch, 0 for healthy
    load: int           # hp
    rpm: int
    name: str

    @property
    def fr(self) -> float:
        return self.rpm / 60.0

    @property
    def f_fault(self) -> float:
        """Characteristic frequency of this fault type (Hz); OR for healthy probes."""
        key = self.cls if self.cls in ("IR", "B", "OR") else "OR"
        if key == "B":
            return 2.0 * ORDERS["B"] * self.fr     # rolling-element defect: 2xBSF
        return ORDERS[key] * self.fr

    @property
    def label4(self) -> int:
        return {"N": 0, "IR": 1, "B": 2, "OR": 3}[self.cls]

    @property
    def label10(self) -> int:
        return {("N", 0): 0, ("IR", 7): 1, ("B", 7): 2, ("OR", 7): 3,
                ("IR", 14): 4, ("B", 14): 5, ("OR", 14): 6,
                ("IR", 21): 7, ("B", 21): 8, ("OR", 21): 9}[
            (self.cls, self.severity) if self.severity else ("N", 0)]


def load_cwru(stem: str) -> np.ndarray:
    d = sio.loadmat(os.path.join(CWRU_ROOT, stem + ".mat"))
    for k in ("X%03d_DE_time" % int(stem) if stem.isdigit() and len(stem) <= 3 else None,
              f"X{stem}_DE_time"):
        if k and k in d:
            return np.asarray(d[k], float).ravel()
    for k, v in d.items():
        if k.endswith("DE_time"):
            return np.asarray(v, float).ravel()
    raise KeyError(stem)


def iter_cwru(classes=("N", "IR", "B", "OR"), loads=(0, 1, 2, 3), severities=None):
    for stem, cls, sev, load in CWRU_TABLE:
        if cls not in classes or load not in loads:
            continue
        if severities is not None and cls != "N" and sev not in severities:
            continue
        if cls != "N" and sev == 28 and cls == "OR":
            continue
        yield Record(load_cwru(stem), FS_CWRU, cls, sev, load, RPM[load], stem)


# ---------------------------------------------------------------- XJTU-SY ----
XJTU_COND = {"35Hz12kN": (35.0, 12), "37.5Hz11kN": (37.5, 11), "40Hz10kN": (40.0, 10)}
#: XJTU-SY LDK UER204 kinematics, computed from the geometry rather than copied
#: from the CWRU bearing: 8 rolling elements, pitch diameter 34.55 mm, ball
#: diameter 7.94 mm, contact angle 0.  Orders relative to the shaft:
#:   BPFO = (n/2)(1 - d/D)      = 3.0808
#:   BPFI = (n/2)(1 + d/D)      = 4.9192
#:   BSF  = (D/2d)(1 - (d/D)^2) = 4.1217     (the comb uses 2 x BSF = 8.2434)
#:   FTF  = (1/2)(1 - d/D)      = 0.3851
XJTU_ORD = {"OR": 3.0808, "IR": 4.9192, "B": 4.1217, "CAGE": 0.3851}
XJTU_MODE = {
    "Bearing1_1": "OR", "Bearing1_2": "OR", "Bearing1_3": "OR",
    "Bearing1_4": "CAGE", "Bearing1_5": "IR",
    "Bearing2_1": "IR", "Bearing2_2": "OR", "Bearing2_3": "CAGE",
    "Bearing2_4": "OR", "Bearing2_5": "CAGE",
    "Bearing3_1": "OR", "Bearing3_2": "IR", "Bearing3_3": "IR",
    "Bearing3_4": "OR", "Bearing3_5": "OR",
}


def xjtu_list(cond="35Hz12kN"):
    base = os.path.join(XJTU_ROOT, cond)
    out = []
    for b in sorted(os.listdir(base)):
        d = os.path.join(base, b)
        if os.path.isdir(d):
            files = sorted([f for f in os.listdir(d) if f.endswith(".csv")],
                           key=lambda s: int(re.findall(r"(\d+)", s)[0]))
            out.append((b, [os.path.join(d, f) for f in files]))
    return out


def load_xjtu(path, channel=0):
    import pandas as pd
    a = pd.read_csv(path, header=0).values
    return np.ascontiguousarray(a[:, channel]).astype(float)
