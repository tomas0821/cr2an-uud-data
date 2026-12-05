#!/usr/bin/env python3
"""3D visualization of the unstable Gamma optical mode of Cr2GaN.

Atoms of the 16-atom AFM-ip cell with displacement arrows of the
-6.65 THz eigenvector (from gamma_mode0_disp.npy). Spin colors as in
the magnetic-orderings figure; arrow length exaggerated for clarity.
Output: figures/soft_mode_Cr2GaN.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parent.parent
UP, DOWN = "#2a78d6", "#e34948"
SURFACE, INK, MUTED = "#fcfcfb", "#3a3a38", "#8a8781"
COL = {"Ga": "#c9b8a0", "N": "#4a4a48"}
EXAG = 12.0  # arrow exaggeration factor


def main():
    at = read(ROOT / "calculations/01_magnetic_screening/Cr2GaN_u0/afmip/pw.out", index=-1)
    disp = np.load(ROOT / "calculations/04_phonons/Cr2GaN/gamma_mode0_disp.npy")
    fracs = at.get_scaled_positions()
    cell = at.cell.array

    fig = plt.figure(figsize=(7.5, 5.5), facecolor=SURFACE)
    ax = fig.add_subplot(111, projection="3d", facecolor=SURFACE)
    for s0 in [np.zeros(3), cell[0], cell[1], cell[0] + cell[1]]:
        ax.plot(*zip(s0, s0 + cell[2]), color="#d8d6d2", lw=0.8, zorder=0)
    for zoff in [np.zeros(3), cell[2]]:
        for a, b in [(np.zeros(3), cell[0]), (np.zeros(3), cell[1]),
                     (cell[0], cell[0] + cell[1]), (cell[1], cell[0] + cell[1])]:
            ax.plot(*zip(a + zoff, b + zoff), color="#d8d6d2", lw=0.8, zorder=0)

    for i, (a, f) in enumerate(zip(at, fracs)):
        x, y, z = at.positions[i]
        if a.symbol == "Cr":
            c = UP if f[0] < 0.5 else DOWN
            ax.scatter(x, y, z, s=110, c=c, edgecolors="white", linewidths=0.6,
                       depthshade=False, zorder=3)
        else:
            ax.scatter(x, y, z, s=140 if a.symbol == "Ga" else 60,
                       c=COL[a.symbol], edgecolors="white", linewidths=0.5,
                       depthshade=False, zorder=2)
        d = disp[i] * EXAG
        if np.linalg.norm(disp[i]) > 0.02:
            ax.quiver(x, y, z, d[0], d[1], d[2], color=INK,
                      arrow_length_ratio=0.25, lw=2.0, zorder=5)

    ax.set_box_aspect((1.4, 1.2, 2.4))
    ax.set_axis_off()
    ax.view_init(elev=8, azim=-55)
    ax.set_title("Cr$_2$GaN: unstable $\\Gamma$ optical mode (−6.65 THz)\n"
                 "black arrows = N off-centering eigenvector (×12)",
                 fontsize=10, color=INK)
    handles = [
        plt.Line2D([], [], marker="o", ls="none", ms=8, mfc=UP, mec=UP, label="Cr ↑"),
        plt.Line2D([], [], marker="o", ls="none", ms=8, mfc=DOWN, mec=DOWN, label="Cr ↓"),
        plt.Line2D([], [], marker="o", ls="none", ms=8, mfc=COL["Ga"], mec="#aaa", label="Ga"),
        plt.Line2D([], [], marker="o", ls="none", ms=5, mfc=COL["N"], mec="#aaa", label="N"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    out = ROOT / "figures" / "soft_mode_Cr2GaN.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
