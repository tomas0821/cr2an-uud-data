#!/usr/bin/env python3
"""Fit the elastic tensor from the stress-strain campaign (plan step 3).

For each compound: read the final stress tensor of every strained run,
subtract the reference stress, fit sigma_i vs engineering strain per
pattern -> column of C (Voigt, GPa). Reports the full effective tensor,
hexagonal averages, Born stability, and VRH moduli (via pymatgen).

QE sign convention is verified empirically: C11 must be positive; if the
fit yields negative, the global sign is flipped (and reported).
"""

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# usage: elastic_analysis.py [calc subdir] [state label] [comma-separated compounds]
#   default: 03_elastic, AFM-ip (July production)
#   checker GS:  elastic_analysis.py 07_checker/elastic "checker U=0"
#   NM control:  elastic_analysis.py 06_referee "NM U=0" nm_elastic
BASE = ROOT / "calculations" / (sys.argv[1] if len(sys.argv) > 1 else "03_elastic")
LABEL = sys.argv[2] if len(sys.argv) > 2 else "AFM-ip U=0"
COMPS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["Cr2AlN", "Cr2GaN"]
MAGS = {"m10": -0.010, "m05": -0.005, "p05": 0.005, "p10": 0.010}
PATTERNS = ["xx", "yy", "zz", "yz", "xz", "xy"]
KBAR_GPA = 0.1


def last_stress_kbar(pwout: Path):
    text = pwout.read_text(errors="ignore")
    blocks = re.findall(
        r"total   stress .*?\n((?:\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n){3})",
        text)
    if not blocks:
        return None
    rows = [[float(x) for x in line.split()] for line in blocks[-1].strip().splitlines()]
    return np.array([r[3:6] for r in rows])  # kbar columns


def voigt(sig):
    return np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[1, 2], sig[0, 2], sig[0, 1]])


def fit_compound(comp):
    ref = voigt(last_stress_kbar(BASE / comp / "ref" / "pw.out")) * KBAR_GPA
    C = np.zeros((6, 6))
    for j, pat in enumerate(PATTERNS):
        eps, sigs = [], []
        for tag, d in MAGS.items():
            f = BASE / comp / f"e{pat}_{tag}" / "pw.out"
            s = last_stress_kbar(f)
            if s is None:
                print(f"  WARNING: missing/failed {comp}/e{pat}_{tag}")
                continue
            eps.append(d)
            sigs.append(voigt(s) * KBAR_GPA - ref)
        eps, sigs = np.array(eps), np.array(sigs)
        for i in range(6):
            C[i, j] = np.polyfit(eps, sigs[:, i], 1)[0]
    if C[0, 0] < 0:  # QE prints stress with opposite sign convention
        C = -C
        print("  (global sign flipped: QE stress convention)")
    return (C + C.T) / 2


def report(comp, C):
    print(f"\n=== {comp} — effective elastic tensor (GPa), {LABEL} ===")
    for row in C:
        print("  " + " ".join(f"{v:8.1f}" for v in row))
    hexavg = {
        "C11": (C[0, 0] + C[1, 1]) / 2, "C12": C[0, 1],
        "C13": (C[0, 2] + C[1, 2]) / 2, "C33": C[2, 2],
        "C44": (C[3, 3] + C[4, 4]) / 2, "C66": C[5, 5],
    }
    print("  hexagonal averages: " +
          "  ".join(f"{k}={v:.0f}" for k, v in hexavg.items()) +
          f"  [(C11-C12)/2={0.5 * (hexavg['C11'] - hexavg['C12']):.0f} vs C66]")
    print(f"  in-plane anisotropy: C11xx={C[0, 0]:.0f} vs C22yy={C[1, 1]:.0f} GPa"
          f" ({100 * (C[0, 0] - C[1, 1]) / C[1, 1]:+.1f}%)")
    ev = np.linalg.eigvalsh(C)
    print(f"  Born stability: eigenvalues {np.round(ev, 1)} -> "
          + ("STABLE" if ev.min() > 0 else "UNSTABLE"))
    # Transversely isotropic (hexagonal) projection about z (Browaeys & Chevrot,
    # GJI 159, 667 (2004)): invariant under in-plane rotation, so it is the right
    # "hexagonal" set when the magnetic order puts the orthorhombic axes at 30/60 deg
    # to x (checker cell: C16, C26 ~ 20 GPa). Simple averages above kept as legacy.
    c11h = 3 / 8 * (C[0, 0] + C[1, 1]) + C[0, 1] / 4 + C[5, 5] / 2
    c12h = 1 / 8 * (C[0, 0] + C[1, 1]) + 3 / 4 * C[0, 1] - C[5, 5] / 2
    proj = {"C11": c11h, "C12": c12h, "C13": (C[0, 2] + C[1, 2]) / 2, "C33": C[2, 2],
            "C44": (C[3, 3] + C[4, 4]) / 2, "C66": (c11h - c12h) / 2}
    print("  hexagonal projection: " + "  ".join(f"{k}={v:.0f}" for k, v in proj.items()))
    # VRH directly from the full 6x6 tensor (no symmetry assumed); numpy only
    S = np.linalg.inv(C)
    bv = (C[0, 0] + C[1, 1] + C[2, 2] + 2 * (C[0, 1] + C[0, 2] + C[1, 2])) / 9
    gv = (C[0, 0] + C[1, 1] + C[2, 2] - (C[0, 1] + C[0, 2] + C[1, 2])
          + 3 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15
    br = 1 / (S[0, 0] + S[1, 1] + S[2, 2] + 2 * (S[0, 1] + S[0, 2] + S[1, 2]))
    gr = 15 / (4 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4 * (S[0, 1] + S[0, 2] + S[1, 2])
               + 3 * (S[3, 3] + S[4, 4] + S[5, 5]))
    B, G = (bv + br) / 2, (gv + gr) / 2
    E = 9 * B * G / (3 * B + G)
    nu = (3 * B - 2 * G) / (2 * (3 * B + G))
    print(f"  VRH: B={B:.0f} G={G:.0f} E={E:.0f} GPa, nu={nu:.3f}, "
          f"B/G={B / G:.2f} ({'ductile' if B / G > 1.75 else 'brittle'}); "
          f"Cauchy (projection) C13-C44={proj['C13'] - proj['C44']:+.0f}, "
          f"C12-C66={proj['C12'] - proj['C66']:+.0f} GPa")
    hexavg.update({"B": B, "G": G, "E": E, "nu": nu, "proj": proj})
    return hexavg


def main():
    out = []
    for comp in COMPS:
        C = fit_compound(comp)
        report(comp, C)
        np.savetxt(BASE / f"C_{comp}.txt", C, fmt="%9.2f",
                   header=f"{comp} effective elastic tensor (GPa), Voigt, {LABEL}")
    print(f"\ntensors saved to {BASE}/C_*.txt")


if __name__ == "__main__":
    main()
