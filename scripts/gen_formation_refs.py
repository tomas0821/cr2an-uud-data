#!/usr/bin/env python3
"""Generate QE inputs for formation-energy reference systems (plan step 2).

All settings match the U = 0 screening limb (PBE, PSLibrary PAW, 70/560 Ry,
MV smearing 0.015 Ry, local-TF mixing) so energies are directly combinable
with the AFM-ip ground-state energies from 01_magnetic_screening.

Systems:
  cr_bcc_afm  bcc Cr, 2-atom cubic cell, G-type-along-body-diagonal AFM
              (checkerboard corner/center) — standard Cr metal reference
  al_fcc      fcc Al primitive cell, NM
  ga_alpha    alpha-Ga, Cmca(64), 8-atom conventional cell, NM
  n2          N2 molecule in a 12 A box (gas reference; E_N = E(N2)/2)
  crn_rs_afm  rocksalt CrN, 8-atom cube, AFM-[001] (screening-level proxy
              for the true AFM-[110]/Pnma ground state)
  cr2n_eps    eps-Cr2N, P-31m(162), 9 atoms, FM start (relaxes freely)
  aln_wz      wurtzite AlN, NM
  gan_wz      wurtzite GaN, NM

Formation energy (later, per f.u. of Cr2AN):
  dHf = E(Cr2AN) - 2*E(Cr) - E(A) - 0.5*E(N2)
"""

from pathlib import Path

from ase.spacegroup import crystal

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "calculations" / "02_relax_formation"
BOHR = 0.529177210903
PSEUDO_DIR = "/home/tomas.rojas_s/pseudo"
PSEUDO = {
    "Cr": ("Cr.pbe-spn-kjpaw_psl.1.0.0.UPF", 51.996),
    "Al": ("Al.pbe-n-kjpaw_psl.1.0.0.UPF", 26.982),
    "Ga": ("Ga.pbe-dn-kjpaw_psl.1.0.0.UPF", 69.723),
    "N": ("N.pbe-n-kjpaw_psl.1.0.0.UPF", 14.007),
}

ga = crystal(["Ga"], [(0, 0.1549, 0.0810)], spacegroup=64,
             cellpar=[4.523, 7.661, 4.524, 90, 90, 90])
cr2n = crystal(["Cr", "N", "N"], [(0.3299, 0, 0.2528), (0, 0, 0), (1 / 3, 2 / 3, 0.5)],
               spacegroup=162, cellpar=[4.800, 4.800, 4.472, 90, 90, 120])

# name -> dict(system lines, species [(label, base, mag)], positions [(label, x,y,z)], kmesh, relax_only)
SYSTEMS = {
    "cr_bcc_afm": dict(
        ibrav=1, celldm={1: 2.87 / BOHR},
        species=[("Cr1", "Cr", 0.4), ("Cr2", "Cr", -0.4)],
        pos=[("Cr1", 0, 0, 0), ("Cr2", 0.5, 0.5, 0.5)],
        kmesh="12 12 12",
    ),
    "al_fcc": dict(
        ibrav=2, celldm={1: 4.05 / BOHR},
        species=[("Al", "Al", None)],
        pos=[("Al", 0, 0, 0)],
        kmesh="14 14 14",
    ),
    "ga_alpha": dict(
        ibrav=8, celldm={1: 4.523 / BOHR, 2: 7.661 / 4.523, 3: 4.524 / 4.523},
        species=[("Ga", "Ga", None)],
        pos=[("Ga", *p) for p in ga.get_scaled_positions()],
        kmesh="8 5 8",
    ),
    "n2": dict(
        ibrav=1, celldm={1: 12.0 / BOHR},
        species=[("N", "N", None)],
        pos=[("N", 0, 0, 0), ("N", 0, 0, 1.10 / 12.0)],
        kmesh=None, relax_only=True,
    ),
    "crn_rs_afm": dict(
        ibrav=1, celldm={1: 4.15 / BOHR},
        species=[("Cr1", "Cr", 0.4), ("Cr2", "Cr", -0.4), ("N", "N", None)],
        pos=[("Cr1", 0, 0, 0), ("Cr1", 0.5, 0.5, 0),
             ("Cr2", 0.5, 0, 0.5), ("Cr2", 0, 0.5, 0.5),
             ("N", 0.5, 0, 0), ("N", 0, 0.5, 0), ("N", 0, 0, 0.5), ("N", 0.5, 0.5, 0.5)],
        kmesh="10 10 10",
    ),
    "cr2n_eps": dict(
        ibrav=4, celldm={1: 4.800 / BOHR, 3: 4.472 / 4.800},
        species=[("Cr", "Cr", 0.3), ("N", "N", None)],
        pos=[(a.symbol, *p) for a, p in zip(cr2n, cr2n.get_scaled_positions())],
        kmesh="8 8 8",
    ),
    "aln_wz": dict(
        ibrav=4, celldm={1: 3.11 / BOHR, 3: 4.98 / 3.11},
        species=[("Al", "Al", None), ("N", "N", None)],
        pos=[("Al", 1 / 3, 2 / 3, 0), ("Al", 2 / 3, 1 / 3, 0.5),
             ("N", 1 / 3, 2 / 3, 0.382), ("N", 2 / 3, 1 / 3, 0.882)],
        kmesh="12 12 8",
    ),
    "gan_wz": dict(
        ibrav=4, celldm={1: 3.19 / BOHR, 3: 5.19 / 3.19},
        species=[("Ga", "Ga", None), ("N", "N", None)],
        pos=[("Ga", 1 / 3, 2 / 3, 0), ("Ga", 2 / 3, 1 / 3, 0.5),
             ("N", 1 / 3, 2 / 3, 0.377), ("N", 2 / 3, 1 / 3, 0.877)],
        kmesh="12 12 8",
    ),
}


def pw_input(name, s):
    relax_only = s.get("relax_only", False)
    magnetic = any(m is not None for _, _, m in s["species"])
    lines = [
        "&CONTROL",
        f"  calculation = '{'relax' if relax_only else 'vc-relax'}'",
        f"  prefix = '{name}'",
        f"  pseudo_dir = '{PSEUDO_DIR}'",
        "  outdir = './tmp'",
        "  etot_conv_thr = 1.0d-5",
        "  forc_conv_thr = 1.0d-4",
        "  nstep = 200",
        "/",
        "&SYSTEM",
        f"  ibrav = {s['ibrav']}",
    ]
    lines += [f"  celldm({i}) = {v:.8f}" for i, v in s["celldm"].items()]
    lines += [
        f"  nat = {len(s['pos'])}",
        f"  ntyp = {len(s['species'])}",
        "  ecutwfc = 70.0",
        "  ecutrho = 560.0",
        "  occupations = 'smearing'",
        "  smearing = 'marzari-vanderbilt'",
        "  degauss = 0.015",
    ]
    if magnetic:
        lines += ["  nspin = 2"]
        for i, (_, _, m) in enumerate(s["species"], start=1):
            if m is not None:
                lines += [f"  starting_magnetization({i}) = {m}"]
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
    ]
    if not relax_only:
        lines += ["&CELL", "  cell_dofree = 'ibrav'", "/"]
    lines += ["ATOMIC_SPECIES"]
    for label, base, _ in s["species"]:
        upf, mass = PSEUDO[base]
        lines += [f"  {label}  {mass}  {upf}"]
    lines += ["ATOMIC_POSITIONS crystal"]
    for label, x, y, z in s["pos"]:
        lines += [f"  {label}  {x:.8f} {y:.8f} {z:.8f}"]
    if s["kmesh"]:
        lines += ["K_POINTS automatic", f"  {s['kmesh']} 0 0 0"]
    else:
        lines += ["K_POINTS gamma"]
    return "\n".join(lines) + "\n"


def main():
    runs = []
    for name, s in SYSTEMS.items():
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "pw.in").write_text(pw_input(name, s))
        runs.append(name)
    (OUT / "runs.txt").write_text("\n".join(runs) + "\n")
    print(f"{len(runs)} inputs written under {OUT}")


if __name__ == "__main__":
    main()
