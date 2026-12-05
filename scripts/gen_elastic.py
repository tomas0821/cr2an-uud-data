#!/usr/bin/env python3
"""Generate stress-strain inputs for the elastic tensor (plan step 3).

Method: finite strains on the U=0 AFM-ip ground-state supercells (as
relaxed, i.e. including the spontaneous magnetostructural in-plane
distortion), ions relaxed at each strained cell ('relax' + tstress),
Cij from linear fits of stress vs strain.

6 patterns (xx, yy, zz, yz, xz, xy) x magnitudes (+-0.5%, +-1%) + one
unstrained reference = 25 runs per compound, 50 total.
Shears use tensor strain eps_ij = delta/2 so slopes are vs engineering
strain: C44 = d sigma_yz / d gamma_yz, etc.
"""

from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "calculations" / "03_elastic"
PSEUDO_DIR = "/home/tomas.rojas_s/pseudo"
PSEUDO = {
    "Cr": ("Cr.pbe-spn-kjpaw_psl.1.0.0.UPF", 51.996),
    "Al": ("Al.pbe-n-kjpaw_psl.1.0.0.UPF", 26.982),
    "Ga": ("Ga.pbe-dn-kjpaw_psl.1.0.0.UPF", 69.723),
    "N": ("N.pbe-n-kjpaw_psl.1.0.0.UPF", 14.007),
}

MAGS = {"m10": -0.010, "m05": -0.005, "p05": 0.005, "p10": 0.010}


def strain_matrix(pattern, d):
    e = np.zeros((3, 3))
    ij = {"xx": (0, 0), "yy": (1, 1), "zz": (2, 2),
          "yz": (1, 2), "xz": (0, 2), "xy": (0, 1)}[pattern]
    if ij[0] == ij[1]:
        e[ij] = d
    else:
        e[ij] = e[ij[::-1]] = d / 2
    return e


def spin_label(atom, frac_x):
    if atom.symbol != "Cr":
        return atom.symbol
    return "Cr1" if frac_x < 0.5 else "Cr2"


def pw_input(name, a_elem, cell, labels, fracs):
    types = list(dict.fromkeys(labels))
    lines = [
        "&CONTROL", "  calculation = 'relax'", f"  prefix = '{name}'",
        f"  pseudo_dir = '{PSEUDO_DIR}'", "  outdir = './tmp'",
        "  tstress = .true.", "  tprnfor = .true.",
        "  etot_conv_thr = 1.0d-5", "  forc_conv_thr = 1.0d-4", "  nstep = 200", "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(labels)}", f"  ntyp = {len(types)}",
        "  ecutwfc = 70.0", "  ecutrho = 560.0",
        "  occupations = 'smearing'", "  smearing = 'marzari-vanderbilt'",
        "  degauss = 0.015", "  nspin = 2",
    ]
    for i, t in enumerate(types, 1):
        if t == "Cr1":
            lines.append(f"  starting_magnetization({i}) = 0.4")
        elif t == "Cr2":
            lines.append(f"  starting_magnetization({i}) = -0.4")
    lines += [
        "/", "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_mode = 'local-TF'",
        "  mixing_beta = 0.2", "  electron_maxstep = 300", "/", "&IONS", "/",
        "ATOMIC_SPECIES",
    ]
    for t in types:
        upf, mass = PSEUDO["Cr" if t.startswith("Cr") else t]
        lines.append(f"  {t}  {mass}  {upf}")
    lines.append("CELL_PARAMETERS angstrom")
    for v in cell:
        lines.append(f"  {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}")
    lines.append("ATOMIC_POSITIONS crystal")
    for t, f in zip(labels, fracs):
        lines.append(f"  {t}  {f[0]:.8f} {f[1]:.8f} {f[2]:.8f}")
    lines += ["K_POINTS automatic", "  6 12 2 0 0 0"]
    return "\n".join(lines) + "\n"


def main():
    runs = []
    for comp, a_elem in [("Cr2AlN", "Al"), ("Cr2GaN", "Ga")]:
        at = read(ROOT / "calculations" / "01_magnetic_screening" / f"{comp}_u0" / "afmip" / "pw.out",
                  index=-1)
        cell0 = at.cell.array
        fracs = at.get_scaled_positions()
        labels = [spin_label(a, f[0]) for a, f in zip(at, fracs)]

        jobs = {"ref": np.zeros((3, 3))}
        for pat in ["xx", "yy", "zz", "yz", "xz", "xy"]:
            for tag, d in MAGS.items():
                jobs[f"e{pat}_{tag}"] = strain_matrix(pat, d)

        for name, e in jobs.items():
            cell = cell0 @ (np.eye(3) + e)
            d = OUT / comp / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "pw.in").write_text(pw_input(f"{comp}_{name}", a_elem, cell, labels, fracs))
            runs.append(f"{comp}/{name}")
    (OUT / "runs.txt").write_text("\n".join(runs) + "\n")
    print(f"{len(runs)} inputs written under {OUT}")


if __name__ == "__main__":
    main()
