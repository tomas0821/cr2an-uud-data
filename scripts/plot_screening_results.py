#!/usr/bin/env python3
"""Magnetic-ordering screening results: dE per ordering, 2x2 small multiples.

Single-hue bars (magnitude job); unconverged runs in neutral gray with an
explicit 'not stabilizable' annotation. Output: figures/screening_dE.png
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "calculations" / "01_magnetic_screening" / "screening_results.csv"
RY_MEV = 13605.693123

BLUE, GRAY, SURFACE = "#2a78d6", "#b8b5b0", "#fcfcfb"
INK, MUTED = "#3a3a38", "#8a8781"
ORDER = ["afmip", "afm1", "afm2", "afm3", "fm", "nm"]
LABEL = {"afmip": "AFM-ip", "afm1": "AFM-1", "afm2": "AFM-2",
         "afm3": "AFM-3", "fm": "FM", "nm": "NM"}
TITLES = {"Cr2AlN_u0": "Cr$_2$AlN — U = 0", "Cr2AlN_u3": "Cr$_2$AlN — U = 3 eV",
          "Cr2GaN_u0": "Cr$_2$GaN — U = 0", "Cr2GaN_u3": "Cr$_2$GaN — U = 3 eV"}


def main():
    rows = list(csv.DictReader(open(CSV)))
    groups = ["Cr2AlN_u0", "Cr2AlN_u3", "Cr2GaN_u0", "Cr2GaN_u3"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), facecolor=SURFACE)
    for ax, g in zip(axes.flat, groups):
        sub = {r["config"]: r for r in rows if r["group"] == g and r["E_Ry_per_fu"]}
        emin = min(float(r["E_Ry_per_fu"]) for r in sub.values() if r["converged"] == "True")
        configs = [c for c in ORDER if c in sub]
        de = [(float(sub[c]["E_Ry_per_fu"]) - emin) * RY_MEV for c in configs]
        conv = [sub[c]["converged"] == "True" for c in configs]
        y = range(len(configs))[::-1]
        colors = [BLUE if ok else GRAY for ok in conv]
        ax.barh(list(y), de, height=0.55, color=colors, zorder=3)
        for yi, d, ok, c in zip(y, de, conv, configs):
            note = f"{d:.0f}" if ok else f"({d:.0f}) not stabilizable"
            if d == 0:
                note = "0 — ground state"
            ax.text(d + max(de) * 0.02, yi, note, va="center", fontsize=8.5,
                    color=INK if ok else MUTED)
        ax.set_yticks(list(y), [LABEL[c] for c in configs], fontsize=9, color=INK)
        ax.set_title(TITLES[g], fontsize=10.5, color=INK, loc="left")
        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, max(de) * 1.42)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8, colors=MUTED)
        ax.xaxis.grid(True, color="#e8e6e2", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("ΔE  (meV / f.u.)", fontsize=9, color=MUTED)
    fig.suptitle("Magnetic-ordering screening: relative energies (vc-relax, QE 7.5, PBE±U)",
                 fontsize=12, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = ROOT / "figures" / "screening_dE.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
