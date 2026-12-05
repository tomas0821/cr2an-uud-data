#!/usr/bin/env python3
"""Generate step-6 electronic-structure chains (scf -> nscf/DOS -> bands).

One directory per compound under calculations/05_electronic/<comp>/ with
scf.in, nscf.in (dense mesh, tetrahedra for DOS), bands.in (magnetic-cell
path), plus dos.in / projwfc.in / bands_pp.in post-processing inputs and
a chained SLURM script. Ground states: Cr2GaN = N-off-centered distorted
cell; Cr2AlN = as-relaxed AFM-ip cell. U = 0 limb.
"""

from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "calculations" / "05_electronic"
PSEUDO_DIR = "/home/tomas.rojas_s/pseudo"
PSEUDO = {
    "Cr": ("Cr.pbe-spn-kjpaw_psl.1.0.0.UPF", 51.996),
    "Al": ("Al.pbe-n-kjpaw_psl.1.0.0.UPF", 26.982),
    "Ga": ("Ga.pbe-dn-kjpaw_psl.1.0.0.UPF", 69.723),
    "N": ("N.pbe-n-kjpaw_psl.1.0.0.UPF", 14.007),
}
SOURCE = {
    "Cr2AlN": "calculations/01_magnetic_screening/Cr2AlN_u0/afmip/pw.out",
    "Cr2GaN": "calculations/04_phonons/Cr2GaN_mode0_relax/pw.out",
}
# magnetic-cell path, same as phonons
BANDS_PATH = [
    ("0.0 0.0 0.0", 40, "G"), ("0.5 0.0 0.0", 40, "X"), ("0.5 0.5 0.0", 40, "S"),
    ("0.0 0.5 0.0", 40, "Y"), ("0.0 0.0 0.0", 40, "G"), ("0.0 0.0 0.5", 1, "Z"),
]


def common_system(atoms, labels, types, extra):
    L = ["&SYSTEM", "  ibrav = 0", f"  nat = {len(labels)}", f"  ntyp = {len(types)}",
         "  ecutwfc = 70.0", "  ecutrho = 560.0", "  nspin = 2"] + extra
    for i, t in enumerate(types, 1):
        if t == "Cr1":
            L.append(f"  starting_magnetization({i}) = 0.4")
        elif t == "Cr2":
            L.append(f"  starting_magnetization({i}) = -0.4")
    return L + ["/"]


def blocks(atoms, labels, types):
    L = ["ATOMIC_SPECIES"]
    for t in types:
        upf, m = PSEUDO["Cr" if t.startswith("Cr") else t]
        L.append(f"  {t}  {m}  {upf}")
    L.append("CELL_PARAMETERS angstrom")
    for v in atoms.cell.array:
        L.append(f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    L.append("ATOMIC_POSITIONS crystal")
    for t, f in zip(labels, atoms.get_scaled_positions()):
        L.append(f"  {t}  {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}")
    return L


def control(calc, prefix):
    return ["&CONTROL", f"  calculation = '{calc}'", f"  prefix = '{prefix}'",
            f"  pseudo_dir = '{PSEUDO_DIR}'", "  outdir = './tmp'", "/"]


def electrons(diag=None):
    L = ["&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_mode = 'local-TF'",
         "  mixing_beta = 0.2", "  electron_maxstep = 300"]
    if diag:
        L.append(f"  diagonalization = '{diag}'")
    return L + ["/"]


def main():
    for comp, src in SOURCE.items():
        at = read(ROOT / src, index=-1)
        fracs = at.get_scaled_positions()
        # stripe labels from the same x<0.5 rule used everywhere
        labels = [("Cr1" if f[0] < 0.5 else "Cr2") if a.symbol == "Cr" else a.symbol
                  for a, f in zip(at, fracs)]
        types = list(dict.fromkeys(labels))
        d = OUT / comp
        d.mkdir(parents=True, exist_ok=True)

        scf = (control("scf", comp) + common_system(at, labels, types,
               ["  occupations = 'smearing'", "  smearing = 'marzari-vanderbilt'",
                "  degauss = 0.015"]) + electrons() + blocks(at, labels, types)
               + ["K_POINTS automatic", "  6 12 2 0 0 0"])
        (d / "scf.in").write_text("\n".join(scf) + "\n")

        nscf = (control("nscf", comp) + common_system(at, labels, types,
                ["  occupations = 'tetrahedra_opt'", "  nosym = .false."])
                + electrons("cg") + blocks(at, labels, types)
                + ["K_POINTS automatic", "  12 24 4 0 0 0"])
        (d / "nscf.in").write_text("\n".join(nscf) + "\n")

        bands = (control("bands", comp) + common_system(at, labels, types,
                 ["  occupations = 'smearing'", "  smearing = 'marzari-vanderbilt'",
                  "  degauss = 0.015", "  nbnd = 140"]) + electrons("cg")
                 + blocks(at, labels, types) + ["K_POINTS crystal_b",
                 f"  {len(BANDS_PATH)}"]
                 + [f"  {q} {n} ! {lab}" for q, n, lab in BANDS_PATH])
        (d / "bands.in").write_text("\n".join(bands) + "\n")

        (d / "dos.in").write_text(
            f"&DOS\n  prefix = '{comp}'\n  outdir = './tmp'\n"
            "  fildos = 'dos.dat'\n  emin = -15, emax = 15, deltae = 0.02\n/\n")
        (d / "projwfc.in").write_text(
            f"&PROJWFC\n  prefix = '{comp}'\n  outdir = './tmp'\n"
            "  filpdos = 'pdos'\n  emin = -15, emax = 15, deltae = 0.02\n/\n")
        (d / "bands_up.in").write_text(
            f"&BANDS\n  prefix = '{comp}'\n  outdir = './tmp'\n"
            "  filband = 'bands_up.dat'\n  spin_component = 1\n/\n")
        (d / "bands_dw.in").write_text(
            f"&BANDS\n  prefix = '{comp}'\n  outdir = './tmp'\n"
            "  filband = 'bands_dw.dat'\n  spin_component = 2\n/\n")

        (d / "job.slurm").write_text(f"""#!/bin/bash
#SBATCH --job-name=max_elec_{comp}
#SBATCH --partition=serial
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --output=slurm-%j.out

module load qe/7.5-cpu
cd "$SLURM_SUBMIT_DIR"

mpirun -np 16 pw.x -nk 4 -inp scf.in > scf.out || exit 1
mpirun -np 16 pw.x -nk 4 -inp nscf.in > nscf.out || exit 1
mpirun -np 16 dos.x -inp dos.in > dos_run.out
mpirun -np 16 projwfc.x -inp projwfc.in > projwfc_run.out
mpirun -np 16 pw.x -nk 4 -inp bands.in > bands.out || exit 1
mpirun -np 16 bands.x -inp bands_up.in > bands_up_run.out
mpirun -np 16 bands.x -inp bands_dw.in > bands_dw_run.out
""")
    print("electronic-structure chains written for", ", ".join(SOURCE))


if __name__ == "__main__":
    main()
