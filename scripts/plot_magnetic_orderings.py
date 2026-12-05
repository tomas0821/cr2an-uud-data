#!/usr/bin/env python3
"""3D illustration of the five magnetic orderings screened for Cr2AN.

One panel per ordering. Cr atoms carry collinear spin arrows (blue = up,
red = down — diverging pair from the validated reference palette; arrow
direction is the redundant non-color channel). A and N atoms are neutral
grays. Geometry: Cr2GaN initial cell, 2x2x1 in-plane repeat so the
in-plane stripe pattern of afmip is visible.

Output: figures/magnetic_orderings.png (dpi 200)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parent.parent

UP, DOWN = "#2a78d6", "#e34948"
SURFACE = "#fcfcfb"
COL = {"Cr": "#9aa3b2", "Ga": "#c9b8a0", "Al": "#c9b8a0", "N": "#4a4a48"}
SIZE = {"Cr": 130, "Ga": 170, "Al": 170, "N": 45}

ORDERINGS = {  # spin sign per Cr plane, planes sorted by fractional z
    "FM": [+1, +1, +1, +1],
    "AFM-1 (inter-slab)": [+1, -1, -1, +1],
    "AFM-2 (intra-slab)": [+1, +1, -1, -1],
    "AFM-3 (alternating)": [+1, -1, +1, -1],
}


def cr_spin(atoms, frac, i, panel):
    """Spin sign for Cr atom i in the repeated cell."""
    if panel == "AFM-ip (in-plane stripes)":
        # stripe by position along a1 in the original cell: alternate columns
        return +1 if (frac[i, 0] * 2) % 2 < 1 else -1
    zs = sorted({round(z, 3) for j, z in enumerate(frac[:, 2]) if atoms[j].symbol == "Cr"})
    return ORDERINGS[panel][zs.index(round(frac[i, 2], 3))]


def draw(ax, atoms, panel):
    cell = atoms.cell.array
    frac = atoms.get_scaled_positions()
    pos = atoms.get_positions()
    # recessive cell edges of the repeated box
    for s0 in [np.zeros(3), cell[0], cell[1], cell[0] + cell[1]]:
        ax.plot(*zip(s0, s0 + cell[2]), color="#d8d6d2", lw=0.8, zorder=0)
    for zoff in [np.zeros(3), cell[2]]:
        for a, b in [(np.zeros(3), cell[0]), (np.zeros(3), cell[1]),
                     (cell[0], cell[0] + cell[1]), (cell[1], cell[0] + cell[1])]:
            ax.plot(*zip(a + zoff, b + zoff), color="#d8d6d2", lw=0.8, zorder=0)
    for i, at in enumerate(atoms):
        x, y, z = pos[i]
        if at.symbol == "Cr":
            s = cr_spin(atoms, frac, i, panel)
            c = UP if s > 0 else DOWN
            ax.scatter(x, y, z, s=SIZE["Cr"], c=c, edgecolors="#ffffff",
                       linewidths=0.7, depthshade=False, zorder=3)
            ax.quiver(x, y, z - s * 1.1, 0, 0, s * 2.2, color=c,
                      arrow_length_ratio=0.38, lw=2.2, zorder=4)
        else:
            ax.scatter(x, y, z, s=SIZE[at.symbol], c=COL[at.symbol],
                       edgecolors="#ffffff", linewidths=0.5,
                       depthshade=False, zorder=2)
    ax.set_box_aspect((1.4, 1.2, 2.6))
    ax.set_axis_off()
    ax.set_title(panel, fontsize=10, color="#3a3a38", pad=0)
    ax.view_init(elev=8, azim=-55)


def main():
    unit = read(ROOT / "structures" / "Cr2GaN.cif")
    rep = unit * (2, 2, 1)
    fig = plt.figure(figsize=(14, 4.6), facecolor=SURFACE)
    panels = list(ORDERINGS) + ["AFM-ip (in-plane stripes)"]
    for k, panel in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 5, k, projection="3d", facecolor=SURFACE)
        draw(ax, rep, panel)
    handles = [
        plt.Line2D([], [], marker="^", ls="none", ms=9, mfc=UP, mec=UP, label="Cr spin up"),
        plt.Line2D([], [], marker="v", ls="none", ms=9, mfc=DOWN, mec=DOWN, label="Cr spin down"),
        plt.Line2D([], [], marker="o", ls="none", ms=9, mfc=COL["Ga"], mec="#aaa", label="A (Al/Ga)"),
        plt.Line2D([], [], marker="o", ls="none", ms=5, mfc=COL["N"], mec="#aaa", label="N"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle("Magnetic orderings screened for Cr$_2$AN (211 MAX phase, P6$_3$/mmc)",
                 fontsize=12, color="#3a3a38")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.10, wspace=0.02)
    out = ROOT / "figures" / "magnetic_orderings.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
