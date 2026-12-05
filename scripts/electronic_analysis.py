#!/usr/bin/env python3
"""Step-6 analysis: spin-resolved bands + DOS from the QE outputs.

Usage: electronic_analysis.py <Cr2AlN|Cr2GaN>

Bands come straight from tmp/<comp>.save/data-file-schema.xml of the
'bands' run (bands.x post-processor is bypassed — it dies on the
magnetic supercell symmetry). E_F from nscf.out (tetrahedra). DOS from
dos.x output (E, up, down columns).
"""

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HA_EV = 27.211386245988
BLUE, RED = "#2a78d6", "#e34948"
SURFACE, INK, MUTED = "#fcfcfb", "#3a3a38", "#8a8781"
LABELS = ["$\\Gamma$", "X", "S", "Y", "$\\Gamma$", "Z"]
SEGMENTS = [40, 40, 40, 40, 40]  # points per segment as generated (5 x 40 + 1 = 201 points)


def main():
    comp = sys.argv[1]
    d = ROOT / "calculations" / "05_electronic" / comp

    ef = float(re.search(r"the Fermi energy is\s+([-\d.]+) ev",
                         (d / "nscf.out").read_text()).group(1))

    # ---- DOS ----
    dos = np.loadtxt(d / "dos.dat", comments="#")
    E, up, dw = dos[:, 0] - ef, dos[:, 1], dos[:, 2]
    # E_F must lie strictly inside the dos.x window: a window that ends
    # below E_F silently clamps N(E_F) to the edge value (this happened
    # with emax=15 eV vs E_F=16.19 eV for Cr2GaN — audit BL-1).
    margin = 1.0  # eV
    if E[0] > -margin or E[-1] < margin:
        sys.exit(f"ERROR: dos.dat window [{dos[0,0]:.2f}, {dos[-1,0]:.2f}] eV "
                 f"does not bracket E_F = {ef:.3f} eV by {margin} eV — "
                 f"rerun dos.x with a wider emin/emax.")
    nup = float(np.interp(0.0, E, up))
    ndw = float(np.interp(0.0, E, dw))
    pol = (nup - ndw) / (nup + ndw) if (nup + ndw) > 0 else 0
    print(f"{comp}: E_F = {ef:.4f} eV; N_up(EF) = {nup:.2f}, N_dw(EF) = {ndw:.2f} states/eV")
    print(f"  spin polarization at E_F: {100*pol:.1f}%  "
          f"({'half-metallic' if min(nup, ndw) < 0.05 else 'ordinary metal' if abs(pol) < 0.05 else 'partially polarized'})")

    # ---- bands from XML ----
    xml = ET.parse(d / "tmp" / f"{comp}.save" / "data-file-schema.xml")
    bs = xml.getroot().find(".//band_structure")
    lsda = bs.find("lsda").text.strip() == "true"
    nbnd_up = int(bs.find("nbnd_up").text) if lsda else int(bs.find("nbnd").text)
    ks = bs.findall("ks_energies")
    eig = np.array([[float(x) for x in k.find("eigenvalues").text.split()]
                    for k in ks]) * HA_EV - ef
    kpts = np.array([[float(x) for x in k.find("k_point").text.split()] for k in ks])
    # cumulative path distance
    dk = np.linalg.norm(np.diff(kpts, axis=0), axis=1)
    x = np.concatenate([[0], np.cumsum(dk)])
    ticks = [x[0]] + list(x[np.cumsum(SEGMENTS)])

    fig, (axb, axd) = plt.subplots(1, 2, figsize=(9.4, 4.4), facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [2.1, 1]}, sharey=True)
    for b in range(nbnd_up):
        axb.plot(x, eig[:, b], color=BLUE, lw=0.8, alpha=0.9)
    if lsda:
        for b in range(nbnd_up, eig.shape[1]):
            axb.plot(x, eig[:, b], color=RED, lw=0.8, alpha=0.7, ls=(0, (4, 2)))
    axb.set_xticks(ticks, LABELS, fontsize=9, color=INK)
    axb.axhline(0, color="#b8b5b0", lw=0.9)
    axb.set_ylim(-4, 4)
    axb.set_xlim(x[0], x[-1])
    axb.set_ylabel("E − E$_F$ (eV)", fontsize=9, color=MUTED)
    axd.plot(up, E, color=BLUE, lw=1.2, label="spin ↑")
    axd.plot(-dw, E, color=RED, lw=1.2, label="spin ↓ (mirrored)")
    axd.axhline(0, color="#b8b5b0", lw=0.9)
    axd.axvline(0, color="#e8e6e2", lw=0.8)
    # x-limits from the plotted energy window only, so semicore peaks
    # (e.g. Ga-3d at E-E_F ~ -14 eV) don't squash the panel
    win = (E > -4) & (E < 4)
    xmax = 1.15 * max(up[win].max(), dw[win].max())
    axd.set_xlim(-xmax, xmax)
    axd.set_xlabel("DOS (states/eV)", fontsize=9, color=MUTED)
    axd.legend(frameon=False, fontsize=8, loc="upper right")
    for ax in (axb, axd):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.yaxis.grid(True, color="#eeece8", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"{comp} — spin-resolved bands & DOS, AFM-ip ground state (U = 0); "
                 f"P(E$_F$) = {100*pol:.0f}%", fontsize=10.5, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ROOT / "figures" / f"electronic_{comp}.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"  figure: {out}")


if __name__ == "__main__":
    main()
