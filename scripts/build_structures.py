#!/usr/bin/env python3
"""Build initial 211 MAX-phase structures for Cr2AlN and Cr2GaN.

Space group P6_3/mmc (No. 194), Wyckoff positions:
  M (Cr) at 4f (1/3, 2/3, z_M)   z_M ~ 0.086 in 211 MAX phases
  A      at 2d (1/3, 2/3, 3/4)
  X (N)  at 2a (0, 0, 0)

Lattice parameters are INITIAL GUESSES only (full cell+ion relaxation
follows in calculations/01_magnetic_screening):
  Cr2GaN: experimental values (synthesized compound, Beckmann et al. era;
          cross-check against the Intermetallics SDW paper's Table 1
          before publication-quality runs).
  Cr2AlN: hypothetical -> start from experimental Cr2AlC cell with the
          A-site substituted; N in place of C shrinks the cell slightly,
          which the relaxation will pick up.

Outputs CIF and (VASP5-format, also readable by many tools) POSCAR files
into structures/.
"""

from pathlib import Path

from ase.io import write
from ase.spacegroup import crystal

STRUCT_DIR = Path(__file__).resolve().parent.parent / "structures"

# name -> (A element, a [Angstrom], c [Angstrom], z_M)
INITIAL_GUESSES = {
    "Cr2AlN": ("Al", 2.860, 12.82, 0.086),  # Cr2AlC experimental cell
    "Cr2GaN": ("Ga", 2.875, 12.77, 0.086),  # Cr2GaN experimental (verify vs. lit.)
}


def build(name: str, a_elem: str, a: float, c: float, z_m: float):
    atoms = crystal(
        symbols=["Cr", a_elem, "N"],
        basis=[(1 / 3, 2 / 3, z_m), (1 / 3, 2 / 3, 3 / 4), (0, 0, 0)],
        spacegroup=194,
        cellpar=[a, a, c, 90, 90, 120],
    )
    assert len(atoms) == 8, f"{name}: expected 8-atom 211 cell, got {len(atoms)}"
    return atoms


def main():
    STRUCT_DIR.mkdir(exist_ok=True)
    for name, (a_elem, a, c, z_m) in INITIAL_GUESSES.items():
        atoms = build(name, a_elem, a, c, z_m)
        write(STRUCT_DIR / f"{name}.cif", atoms)
        write(STRUCT_DIR / f"POSCAR_{name}", atoms, format="vasp", direct=True)
        formula = atoms.get_chemical_formula()
        print(f"{name}: {formula}, a={a} c={c} z_M={z_m}, {len(atoms)} atoms")


if __name__ == "__main__":
    main()
