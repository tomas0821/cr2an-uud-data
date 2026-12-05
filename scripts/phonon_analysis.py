#!/usr/bin/env python3
"""Collect phonon forces and run the dynamical-stability analysis.

Usage: phonon_analysis.py <Cr2AlN|Cr2GaN> [calc subdir] [state label]
  default subdir 04_phonons (July AFM-ip); checker GS: 07_checker/phonon "checker"
  (run with ~/.venvs/ia-libro/bin/python: phonopy is not in the system python)

- Reads forces from calculations/04_phonons/<comp>/disp-*/pw.out (ASE
  parses QE output; atom order matches the generated inputs).
- Produces force constants, checks for imaginary modes on a dense mesh
  (the dynamical-stability gate), computes DOS + band structure along a
  simple path in the magnetic-cell BZ, and thermal properties.
- Saves phonopy_params.yaml (with force sets) and a band+DOS figure.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import phonopy
from ase.io import read

ROOT = Path(__file__).resolve().parent.parent
BLUE, SURFACE, INK, MUTED = "#2a78d6", "#fcfcfb", "#3a3a38", "#8a8781"
THZ_MEV = 4.135667696


def main():
    comp = sys.argv[1]
    sub = sys.argv[2] if len(sys.argv) > 2 else "04_phonons"
    state = sys.argv[3] if len(sys.argv) > 3 else "AFM-ip"
    base = ROOT / "calculations" / sub / comp
    ph = phonopy.load(base / "phonopy_disp.yaml", produce_fc=False)

    ndisp = len(ph.displacements)
    forces = []
    for i in range(1, ndisp + 1):
        f = base / f"disp-{i:03d}" / "pw.out"
        at = read(f, index=-1)
        forces.append(at.get_forces())
    ph.forces = np.array(forces)
    ph.produce_force_constants()
    ph.symmetrize_force_constants()

    # stability check on a dense mesh
    ph.run_mesh([12, 12, 6])
    freqs = ph.get_mesh_dict()["frequencies"]  # THz
    fmin = freqs.min()
    n_imag = int((freqs < -0.1).sum())  # tolerance: 0.1 THz numerical noise
    verdict = "DYNAMICALLY STABLE" if n_imag == 0 else f"UNSTABLE ({n_imag} imaginary points)"
    print(f"{comp}: min frequency {fmin:.3f} THz on 12x12x6 mesh -> {verdict}")

    # thermal properties (for step 5)
    ph.run_total_dos()
    ph.run_thermal_properties(t_min=0, t_max=1000, t_step=10)
    tp = ph.get_thermal_properties_dict()
    i300 = np.argmin(np.abs(tp["temperatures"] - 300))
    print(f"  at 300 K: F_vib = {tp['free_energy'][i300]:.2f} kJ/mol, "
          f"S = {tp['entropy'][i300]:.1f} J/K/mol, Cv = {tp['heat_capacity'][i300]:.1f} J/K/mol")
    np.savetxt(base / "thermal_properties.dat",
               np.column_stack([tp["temperatures"], tp["free_energy"],
                                tp["entropy"], tp["heat_capacity"]]),
               header="T(K) F_vib(kJ/mol) S(J/K/mol) Cv(J/K/mol)")

    # band structure along a simple magnetic-cell path (hexagonal path if the
    # magnetic cell is (near-)hexagonal, e.g. the 2x2x1 checker cell)
    a, b = ph.unitcell.cell[0], ph.unitcell.cell[1]
    gamma = np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    # pseudo-hexagonal test: relative |a|/|b| tolerance, so the ~1.7 % distorted K-AF cells (Cr2GaN |a|-|b| = 0.08 A)
    # get the same Gamma-M-K-Gamma-A path as Cr2AlN; rectangular AFM-ip cells still fall through to the orthorhombic path
    if abs(gamma - 120) < 2 and abs(np.linalg.norm(a) - np.linalg.norm(b)) / np.linalg.norm(a) < 0.03:
        pts = {"G": [0, 0, 0], "M": [0.5, 0, 0], "K": [1 / 3, 1 / 3, 0], "A": [0, 0, 0.5]}
        path = [[pts["G"], pts["M"], pts["K"], pts["G"], pts["A"]]]
        labels = ["$\\Gamma$", "M", "K", "$\\Gamma$", "A"]
    else:
        pts = {"G": [0, 0, 0], "X": [0.5, 0, 0], "Y": [0, 0.5, 0], "Z": [0, 0, 0.5],
               "S": [0.5, 0.5, 0]}
        path = [[pts["G"], pts["X"], pts["S"], pts["Y"], pts["G"], pts["Z"]]]
        labels = ["$\\Gamma$", "X", "S", "Y", "$\\Gamma$", "Z"]
    from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections
    qpoints, connections = get_band_qpoints_and_path_connections(path, npoints=51)
    ph.run_band_structure(qpoints, path_connections=connections, labels=labels)
    band = ph.get_band_structure_dict()

    fig, (axb, axd) = plt.subplots(1, 2, figsize=(9, 4), facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [2.2, 1]}, sharey=True)
    xoff, ticks = 0.0, [0.0]
    for dists, fs in zip(band["distances"], band["frequencies"]):
        axb.plot(dists + xoff - dists[0], fs, color=BLUE, lw=0.9)
        xoff += dists[-1] - dists[0]
        ticks.append(xoff)
    axb.set_xticks(ticks[: len(labels)], labels, fontsize=9, color=INK)
    axb.axhline(0, color="#d8d6d2", lw=0.8)
    axb.set_ylabel("Frequency (THz)", fontsize=9, color=MUTED)
    axb.set_xlim(0, xoff)
    dos = ph.get_total_dos_dict()
    axd.plot(dos["total_dos"], dos["frequency_points"], color=BLUE, lw=1.2)
    axd.fill_betweenx(dos["frequency_points"], 0, dos["total_dos"],
                      color=BLUE, alpha=0.15)
    axd.set_xlabel("DOS", fontsize=9, color=MUTED)
    for ax in (axb, axd):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.yaxis.grid(True, color="#eeece8", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"{comp} phonons — {state} magnetic ground state (U = 0): {verdict}",
                 fontsize=10.5, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ROOT / "figures" / (f"phonons_{comp}.png" if state == "AFM-ip"
                              else f"phonons_{comp}_{state}.png")
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    ph.save(base / "phonopy_params.yaml", settings={"force_sets": True})
    print(f"  figure: {out}")


if __name__ == "__main__":
    main()
