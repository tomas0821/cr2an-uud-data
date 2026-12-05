#!/usr/bin/env python3
"""Generate QE pw.x inputs for the magnetic-ordering screening (plan step 1).

Runs: {Cr2AlN, Cr2GaN} x {u0, u3} x {nm, fm, afm1, afm2, afm3, afmip}
  - nm only at U = 0 (NM+U is not a meaningful screening limb)
  - u3 = U(Cr-3d) = 3.0 eV, PLACEHOLDER literature value: verify against the
    Cr2ZnN precedent paper (DOI 10.1016/j.physb.2026.418907) before publishing.

Collinear orderings, labelled by the four Cr planes sorted by z
(z ~ 0.086, 0.414, 0.586, 0.914; slabs: {0.086, 0.914} around N(z=0),
{0.414, 0.586} around N(z=1/2), separated by A layers at z = 1/4, 3/4):
  fm    all planes up
  afm1  inter-slab AFM: slab 1 up, slab 2 down          [+ - - +] (z-ordered)
  afm2  intra-slab AFM: planes across N antialigned     [+ + - -]
  afm3  alternating along z                             [+ - + -]
  afmip in-plane AFM stripes, 2x1x1 supercell, FM stacking

Unit cells: ibrav=4, vc-relax with cell_dofree='ibrav' (hexagonal preserved).
afmip supercell: ibrav=0, vc-relax with cell_dofree='all' (screening level).
"""

from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "calculations" / "01_magnetic_screening"

BOHR = 0.529177210903  # Angstrom

PSEUDO = {
    "Cr": ("Cr.pbe-spn-kjpaw_psl.1.0.0.UPF", 51.996),
    "Al": ("Al.pbe-n-kjpaw_psl.1.0.0.UPF", 26.982),
    "Ga": ("Ga.pbe-dn-kjpaw_psl.1.0.0.UPF", 69.723),
    "N": ("N.pbe-n-kjpaw_psl.1.0.0.UPF", 14.007),
}
PSEUDO_DIR = "/home/tomas.rojas_s/pseudo"

U_EV = 3.0  # PLACEHOLDER — see module docstring
START_MAG = 0.4

# spin sign per Cr plane, planes sorted by scaled z
ORDERINGS = {
    "fm": [+1, +1, +1, +1],
    "afm1": [+1, -1, -1, +1],
    "afm2": [+1, +1, -1, -1],
    "afm3": [+1, -1, +1, -1],
}


def cr_plane_index(atoms):
    """Return, for each atom, its Cr-plane index (0-3 by z) or None."""
    zs = atoms.get_scaled_positions()[:, 2]
    cr_z = sorted({round(z, 3) for a, z in zip(atoms, zs) if a.symbol == "Cr"})
    assert len(cr_z) == 4, f"expected 4 Cr planes, got {cr_z}"
    out = []
    for a, z in zip(atoms, zs):
        out.append(cr_z.index(round(z, 3)) if a.symbol == "Cr" else None)
    return out


def assign_spins(atoms, config):
    """Return per-atom spin (+1/-1/0) for the given ordering."""
    if config == "afmip":
        spins = []
        for a in atoms:
            if a.symbol != "Cr":
                spins.append(0)
            else:  # stripe by position along the doubled axis
                spins.append(+1 if a.scaled_position[0] < 0.5 else -1)
        return spins
    planes = cr_plane_index(atoms)
    signs = ORDERINGS[config]
    return [signs[p] if p is not None else 0 for p in planes]


def species_and_labels(atoms, spins, magnetic):
    """Map atoms to type labels; Cr split into Cr1(up)/Cr2(down) if needed."""
    labels = []
    for a, s in zip(atoms, spins):
        if a.symbol == "Cr" and magnetic:
            labels.append("Cr1" if s >= 0 else "Cr2")
        else:
            labels.append(a.symbol)
    types = list(dict.fromkeys(labels))  # unique, order-preserving
    return labels, types


def pw_input(atoms, name, config, u_ev):
    magnetic = config != "nm"
    spins = assign_spins(atoms, config) if magnetic else [0] * len(atoms)
    labels, types = species_and_labels(atoms, spins, magnetic)
    supercell = config == "afmip"

    cell = atoms.cell.array
    a_len = np.linalg.norm(cell[0]) if not supercell else None
    c_len = cell[2, 2]

    lines = [
        "&CONTROL",
        "  calculation = 'vc-relax'",
        f"  prefix = '{name}_{config}'",
        f"  pseudo_dir = '{PSEUDO_DIR}'",
        "  outdir = './tmp'",
        "  etot_conv_thr = 1.0d-5",
        "  forc_conv_thr = 1.0d-4",
        "  nstep = 200",
        "/",
        "&SYSTEM",
    ]
    if supercell:
        lines += ["  ibrav = 0"]
    else:
        lines += [
            "  ibrav = 4",
            f"  celldm(1) = {a_len / BOHR:.8f}",
            f"  celldm(3) = {c_len / a_len:.8f}",
        ]
    lines += [
        f"  nat = {len(atoms)}",
        f"  ntyp = {len(types)}",
        "  ecutwfc = 70.0",
        "  ecutrho = 560.0",
        "  occupations = 'smearing'",
        "  smearing = 'marzari-vanderbilt'",
        "  degauss = 0.015",
    ]
    if magnetic:
        lines += ["  nspin = 2"]
        for i, t in enumerate(types, start=1):
            if t == "Cr1":
                lines += [f"  starting_magnetization({i}) = {START_MAG}"]
            elif t == "Cr2":
                lines += [f"  starting_magnetization({i}) = {-START_MAG}"]
    lines += [
        "/",
        "&ELECTRONS",
        "  conv_thr = 1.0d-8",
        "  mixing_mode = 'local-TF'",
        "  mixing_beta = 0.2",
        "  electron_maxstep = 300",
        "/",
        "&IONS",
        "/",
        "&CELL",
        f"  cell_dofree = '{'all' if supercell else 'ibrav'}'",
        "/",
        "ATOMIC_SPECIES",
    ]
    for t in types:
        base = "Cr" if t.startswith("Cr") else t
        upf, mass = PSEUDO[base]
        lines += [f"  {t}  {mass}  {upf}"]

    if supercell:
        lines += ["CELL_PARAMETERS angstrom"]
        for v in cell:
            lines += [f"  {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}"]

    lines += ["ATOMIC_POSITIONS crystal"]
    for lab, pos in zip(labels, atoms.get_scaled_positions()):
        lines += [f"  {lab}  {pos[0]:.8f} {pos[1]:.8f} {pos[2]:.8f}"]

    kmesh = "6 12 2" if supercell else "12 12 2"
    lines += ["K_POINTS automatic", f"  {kmesh} 0 0 0"]

    if u_ev > 0:
        lines += ["HUBBARD (ortho-atomic)"]
        for t in types:
            if t.startswith("Cr"):
                lines += [f"  U {t}-3d {u_ev:.1f}"]

    return "\n".join(lines) + "\n"


def main():
    runs = []
    for name in ["Cr2AlN", "Cr2GaN"]:
        unit = read(ROOT / "structures" / f"{name}.cif")
        super_ = unit * (2, 1, 1)
        for utag, u_ev in [("u0", 0.0), ("u3", U_EV)]:
            configs = ["nm", "fm", "afm1", "afm2", "afm3", "afmip"]
            if utag != "u0":
                configs.remove("nm")
            for config in configs:
                atoms = super_ if config == "afmip" else unit
                d = OUT / f"{name}_{utag}" / config
                d.mkdir(parents=True, exist_ok=True)
                (d / "pw.in").write_text(pw_input(atoms, name, config, u_ev))
                runs.append(f"{name}_{utag}/{config}")
    (OUT / "runs.txt").write_text("\n".join(runs) + "\n")
    print(f"{len(runs)} inputs written under {OUT}")


if __name__ == "__main__":
    main()
