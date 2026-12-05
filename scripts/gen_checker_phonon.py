#!/usr/bin/env python3
"""Generate phonopy displacement supercells for the AFM-ip ground state.

Usage: gen_phonon_disp.py <Cr2AlN|Cr2GaN>

- Unit cell: the relaxed U=0 AFM-ip 16-atom magnetic cell (as relaxed,
  incl. spontaneous distortion), magnetic moments passed to phonopy so
  the displacement set respects the true (magnetic) symmetry.
- Supercell: 2x4x1 of the magnetic cell (~11 x 11.5 x 13 A, 128 atoms).
- Each displaced supercell -> QE scf input with Cr1/Cr2 stripe labels
  (by magmom sign), k = 3 3 2 (matches the 6 12 2 unit-cell sampling).
- Saves phonopy_disp.yaml for the force-collection step.
"""

import sys
from pathlib import Path

import numpy as np
from ase.io import read
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

ROOT = Path(__file__).resolve().parent.parent
PSEUDO_DIR = "/home/tomas.rojas_s/pseudo"
PSEUDO = {
    "Cr": ("Cr.pbe-spn-kjpaw_psl.1.0.0.UPF", 51.996),
    "Al": ("Al.pbe-n-kjpaw_psl.1.0.0.UPF", 26.982),
    "Ga": ("Ga.pbe-dn-kjpaw_psl.1.0.0.UPF", 69.723),
    "N": ("N.pbe-n-kjpaw_psl.1.0.0.UPF", 14.007),
}
MOMENT = 2.0  # sign pattern is what matters for symmetry


def scf_input(name, symbols, magmoms, cell, fracs):
    labels = []
    for s, m in zip(symbols, magmoms):
        labels.append(("Cr1" if m > 0 else "Cr2") if s == "Cr" else s)
    types = list(dict.fromkeys(labels))
    lines = [
        "&CONTROL", "  calculation = 'scf'", f"  prefix = '{name}'",
        f"  pseudo_dir = '{PSEUDO_DIR}'", "  outdir = './tmp'",
        "  tprnfor = .true.", "  disk_io = 'none'", "/",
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
        "  mixing_beta = 0.2", "  electron_maxstep = 300", "/",
        "ATOMIC_SPECIES",
    ]
    for t in types:
        upf, mass = PSEUDO["Cr" if t.startswith("Cr") else t]
        lines.append(f"  {t}  {mass}  {upf}")
    lines.append("CELL_PARAMETERS angstrom")
    for v in cell:
        lines.append(f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    lines.append("ATOMIC_POSITIONS crystal")
    for t, f in zip(labels, fracs):
        lines.append(f"  {t}  {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}")
    lines += ["K_POINTS automatic", "  3 3 2 0 0 0"]
    return "\n".join(lines) + "\n"


def main():
    comp = sys.argv[1]
    tag = sys.argv[3] if len(sys.argv) > 3 else comp
    out = ROOT / "calculations" / "07_checker/phonon" / tag
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else (
        ROOT / "calculations" / "01_magnetic_screening" / f"{comp}_u0" / "afmip" / "pw.out")
    at = read(src, index=-1)
    fracs = at.get_scaled_positions()
    magmoms = [(MOMENT if (f[0] < 0.5) == (f[1] < 0.5) else -MOMENT) if a.symbol == "Cr" else 0.0
               for a, f in zip(at, fracs)]
    ucell = PhonopyAtoms(symbols=at.get_chemical_symbols(), cell=at.cell.array,
                         scaled_positions=fracs, magnetic_moments=magmoms)
    ph = Phonopy(ucell, supercell_matrix=np.diag([2, 2, 1]), primitive_matrix='P')
    print(f"{comp}: magnetic space-group symmetry -> "
          f"{ph.symmetry.get_international_table()}")
    ph.generate_displacements(distance=0.01)
    scells = ph.supercells_with_displacements
    print(f"{len(scells)} displacements, supercell {len(scells[0])} atoms")

    # phonopy supercell atom order: use its own magnetic moments
    sc_ref = ph.supercell
    sc_moms = sc_ref.magnetic_moments

    runs = []
    for i, sc in enumerate(scells, 1):
        name = f"disp-{i:03d}"
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "pw.in").write_text(scf_input(
            f"{comp}_{name}", sc.symbols, sc_moms,
            sc.cell, sc.scaled_positions))
        runs.append(f"{tag}/{name}")
    (out.parent / f"runs_{tag}.txt").write_text("\n".join(runs) + "\n")
    ph.save(out / "phonopy_disp.yaml", settings={"force_sets": False})
    print(f"inputs in {out}, run list runs_{comp}.txt")


if __name__ == "__main__":
    main()
