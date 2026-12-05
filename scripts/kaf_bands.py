#!/usr/bin/env python3
"""K-AF spin-resolved band structure + DOS (plan v3 claim C8), 2026-12-02.

Usage: kaf_bands.py <Cr2AlN|Cr2GaN>     (run with ~/.venvs/ia-libro/bin/python)

Inputs (calculations/11_kpol/electronic/<comp>/):
  bands/bands.xml   : copy of the 'bands' run's tmp/<prefix>.save/data-file-schema.xml (eigenvalues; *.save/ is
                      git-ignored, so the harvest copies it here). bands.x is bypassed: it dies on these magnetic cells
  bands/bands.in                               : the crystal_b path, for the tick positions
  nscf.out                                     : E_F (tetrahedra), the same reference as the DOS
  <prefix>.dos                                 : dos.x output (E, up, down, integrated), states/eV per cell
Prints N(E_F) per spin per f.u. and a spin-splitting diagnostic: for every k on the path, the largest
|E_up(n) - E_dn(n)| among bands within +-1 eV of E_F. A compensated AFM whose two spin sublattices are related by a
symmetry that leaves k fixed has ~0 splitting everywhere; a finite splitting at generic k needs a symmetry analysis
before any statement is made about it.
Writes figures/electronic_<comp>_K-AF.png.
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HA_EV = 27.211386245988
NFU = 6                                   # sqrt3 x sqrt3 x 1 cell, 24 atoms
BLUE, RED = "#2a78d6", "#e34948"
SURFACE, INK, MUTED = "#fcfcfb", "#3a3a38", "#8a8781"
TEX = {"G": "$\\Gamma$"}


def main():
    comp = sys.argv[1]
    d = ROOT / "calculations" / "11_kpol" / "electronic" / comp
    prefix = re.search(r"prefix = '([^']+)'", (d / "nscf.in").read_text()).group(1)
    ef = float(re.findall(r"the Fermi energy is\s+([-\d.]+) ev", (d / "nscf.out").read_text())[-1])

    # path ticks from the crystal_b block: cumulative point counts
    kb = re.search(r"K_POINTS crystal_b\n(\d+)\n((?:.*\n?)+)", (d / "bands" / "bands.in").read_text())
    rows = kb.group(2).strip().splitlines()[: int(kb.group(1))]
    counts = [int(r.split()[3]) for r in rows]
    labels = [TEX.get(r.split("!")[-1].strip(), r.split("!")[-1].strip()) for r in rows]
    idx = np.concatenate([[0], np.cumsum(counts[:-1])])

    # eigenvalues
    root = ET.parse(d / "bands" / "bands.xml").getroot()
    bs = root.find(".//band_structure")
    assert bs.find("lsda").text.strip() == "true"
    nup = int(bs.find("nbnd_up").text)
    ks = bs.findall("ks_energies")
    eig = np.array([[float(x) for x in k.find("eigenvalues").text.split()] for k in ks]) * HA_EV - ef
    kc = np.array([[float(x) for x in k.find("k_point").text.split()] for k in ks])   # cartesian, 2pi/alat
    assert len(ks) == idx[-1] + 1, (len(ks), idx[-1] + 1)
    up, dn = eig[:, :nup], eig[:, nup:]
    x = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(kc, axis=0), axis=1))])

    # spin-splitting diagnostic near E_F
    win = (np.abs(up) < 1.0) | (np.abs(dn) < 1.0)
    split = np.where(win, np.abs(up - dn), 0.0).max(axis=1)
    kmax = int(split.argmax())
    seg = min(int(np.searchsorted(idx, kmax, side="right")) - 1, len(rows) - 2)
    print(f"{comp}: E_F = {ef:.4f} eV (nscf, tetrahedra); {len(ks)} k-points, nbnd {nup}/spin")
    print(f"  spin splitting within +-1 eV of E_F: max {1000 * split.max():.1f} meV at k #{kmax} "
          f"({rows[seg].split('!')[-1].strip()}->{rows[seg + 1].split('!')[-1].strip()}), "
          f"median {1000 * np.median(split):.1f} meV")
    ncross = sum(int(((b[:-1] < 0) != (b[1:] < 0)).sum()) for b in up.T)
    print(f"  E_F crossings along the path (spin up): {ncross}")
    # energy window: the highest bands of a finite-nbnd run are incomplete (and the last ones are where Davidson leaves
    # unconverged roots), so the plot stops below the minimum of band nbnd-2 along the path
    etop = min(up[:, nup - 3].min(), dn[:, nup - 3].min())
    # the DOS comes from the nscf run, whose nbnd can be smaller (Cr2AlN: QE default 130); its top band's minimum along
    # the path is an upper bound on its completeness limit over the BZ, hence the 0.15 eV margin
    nb_nscf = int(re.search(r"number of Kohn-Sham states=\s+(\d+)", (d / "nscf.out").read_text()).group(1))
    edos = min(up[:, nb_nscf - 1].min(), dn[:, nb_nscf - 1].min()) - 0.15 if nb_nscf <= nup else np.inf
    ytop = min(3.0, np.floor(etop * 4) / 4)
    print(f"  bands complete up to {etop:+.2f} eV (band {nup - 2}); DOS (nscf nbnd {nb_nscf}) to ~{edos:+.2f} eV; "
          f"plot window [-3, {ytop:+.2f}] eV")
    degen = split.max() < 0.005

    # DOS (per f.u., per spin); same nbnd as the nscf run, so it is masked above the same completeness limit
    dos = np.loadtxt(d / f"{prefix}.dos", comments="#")
    E, dup, ddn = dos[:, 0] - ef, dos[:, 1] / NFU, dos[:, 2] / NFU
    assert E[0] < -1 and E[-1] > 1, "dos window does not bracket E_F"
    print(f"  N(E_F) per f.u.: up {np.interp(0, E, dup):.3f}, down {np.interp(0, E, ddn):.3f} states/eV/spin")
    m = (E >= -3) & (E <= min(ytop, edos))

    fig, (axb, axd) = plt.subplots(1, 2, figsize=(9.6, 4.6), facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [2.4, 1]}, sharey=True)
    for b in range(nup):
        axb.plot(x, up[:, b], color=BLUE, lw=0.8, alpha=0.9)
        if not degen:
            axb.plot(x, dn[:, b], color=RED, lw=0.8, alpha=0.75, ls=(0, (4, 2)))
    for t in x[idx[1:-1]]:
        axb.axvline(t, color="#d8d6d2", lw=0.7)
    axb.set_xticks(x[idx], labels, fontsize=9, color=INK)
    axb.axhline(0, color="#b8b5b0", lw=0.9)
    axb.set_ylim(-3, ytop)
    axb.set_xlim(x[0], x[-1])
    axb.set_ylabel("E − E$_F$ (eV)", fontsize=9, color=MUTED)
    if degen:
        axd.plot(dup[m], E[m], color=BLUE, lw=1.2)
        axd.fill_betweenx(E[m], 0, dup[m], color=BLUE, alpha=0.15)
        axd.set_xlim(0, 1.15 * dup[m].max())
    else:
        axd.plot(dup[m], E[m], color=BLUE, lw=1.2, label="spin ↑")
        axd.plot(-ddn[m], E[m], color=RED, lw=1.2, label="spin ↓ (mirrored)")
        axd.axvline(0, color="#e8e6e2", lw=0.8)
        xm = 1.15 * max(dup[m].max(), ddn[m].max())
        axd.set_xlim(-xm, xm)
    axd.axhline(0, color="#b8b5b0", lw=0.9)
    if edos < ytop:
        axd.axhline(edos, color=MUTED, lw=0.6, ls=":")
        axd.text(axd.get_xlim()[1] * 0.97, edos + 0.06, f"DOS run complete\nto {edos:+.1f} eV (nbnd {nb_nscf})",
                 fontsize=7, color=MUTED, ha="right", va="bottom")
    axd.set_xlabel("DOS per spin (states/eV/f.u.)" if degen else "DOS (states/eV/f.u.)", fontsize=9, color=MUTED)
    if not degen:
        axd.legend(frameon=False, fontsize=8, loc="upper right")
    for ax in (axb, axd):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.yaxis.grid(True, color="#eeece8", lw=0.6)
        ax.set_axisbelow(True)
    note = (f"bands spin-degenerate (|ε↑ − ε↓| ≤ {1000 * split.max():.1f} meV near E$_F$)" if degen
            else "spin ↑ solid, ↓ dashed")
    fig.suptitle(f"{comp} — bands & DOS, K-AF ground state (U = 0); {note}",
                 fontsize=10.5, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ROOT / "figures" / f"electronic_{comp}_K-AF.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"  figure: {out}")


if __name__ == "__main__":
    main()
