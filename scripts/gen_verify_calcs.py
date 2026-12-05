#!/usr/bin/env python3
"""Verification bundle for the new 2x2x1 in-plane ground state (06_referee/verify).

All runs use the SAME 32-atom 2x2x1 cell and 6x6x2 mesh as inplane/checker so
energies are directly comparable, removing cell-size/k-mesh systematics:
  afmip22      stripe q=(1/2,0), in-phase everywhere  (matched-cell control of the
               published GS -- comparison against inplane/checker is then exact)
  aslab22      stripe q=(1/2,0), anti-phase between the two Cr-N-Cr slabs
               (the remaining M-star stacking never screened)
  checker_u15  checker state at U_eff = 1.5 eV
  checker_u3   checker state at U_eff = 3.0 eV
"""
import math
import os
import re

BOHR = 0.529177210903
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALC = os.path.join(ROOT, "calculations")
OUT = os.path.join(CALC, "06_referee")
SCREEN = os.path.join(CALC, "01_magnetic_screening")

PSEUDO = {
    "Cr": ("51.996", "Cr.pbe-spn-kjpaw_psl.1.0.0.UPF"),
    "Al": ("26.982", "Al.pbe-n-kjpaw_psl.1.0.0.UPF"),
    "Ga": ("69.723", "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF"),
    "N": ("14.007", "N.pbe-n-kjpaw_psl.1.0.0.UPF"),
}
A_ELEM = {"Cr2AlN": "Al", "Cr2GaN": "Ga"}


def parse_input_geom(pw_in):
    text = open(pw_in).read()
    a = float(re.search(r"celldm\(1\) = ([\d.]+)", text).group(1)) * BOHR
    coa = float(re.search(r"celldm\(3\) = ([\d.]+)", text).group(1))
    cell = [[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, a * coa]]
    m = re.search(r"ATOMIC_POSITIONS crystal\n((?:\s*\S+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\n)+)", text)
    sites = []
    for row in m.group(1).strip().splitlines():
        p = row.split()
        sites.append((p[0], [float(x) for x in p[1:4]]))
    return cell, sites


def write_pw(path, prefix, species, cell, sites, kmesh, mag, hubbard=None):
    os.makedirs(path, exist_ok=True)
    sys_lines = ["&SYSTEM", "  ibrav = 0", f"  nat = {len(sites)}",
                 f"  ntyp = {len(species)}", "  ecutwfc = 70.0", "  ecutrho = 560.0",
                 "  occupations = 'smearing'", "  smearing = 'marzari-vanderbilt'",
                 "  degauss = 0.015", "  nspin = 2"]
    for i, (lab, _el) in enumerate(species, 1):
        if lab in mag:
            sys_lines.append(f"  starting_magnetization({i}) = {mag[lab]}")
    sys_lines.append("/")
    spec = "\n".join(f"  {lab}  {PSEUDO[el][0]}  {PSEUDO[el][1]}" for lab, el in species)
    cell_s = "\n".join("  %.8f %.8f %.8f" % tuple(v) for v in cell)
    pos_s = "\n".join("  %s  %.8f %.8f %.8f" % (s, *p) for s, p in sites)
    body = f"""&CONTROL
  calculation = 'vc-relax'
  prefix = '{prefix}'
  pseudo_dir = '/home/tomas.rojas_s/pseudo'
  outdir = './tmp'
  etot_conv_thr = 1.0d-5
  forc_conv_thr = 1.0d-4
  nstep = 200
/
{chr(10).join(sys_lines)}
&ELECTRONS
  conv_thr = 1.0d-8
  mixing_mode = 'local-TF'
  mixing_beta = 0.2
  electron_maxstep = 300
/
&IONS
/
&CELL
  cell_dofree = 'all'
/
ATOMIC_SPECIES
{spec}
CELL_PARAMETERS angstrom
{cell_s}
ATOMIC_POSITIONS crystal
{pos_s}
K_POINTS automatic
  {kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0
"""
    if hubbard:
        body += "HUBBARD (ortho-atomic)\n" + "\n".join(f"  {l}" for l in hubbard) + "\n"
    open(os.path.join(path, "pw.in"), "w").write(body)


def build_22(pcell, psites, sign_fn):
    """2x2x1 supercell; sign_fn(ix, iy, z_parent) -> True for spin-up Cr."""
    cell = [[v * 2 for v in pcell[0]], [v * 2 for v in pcell[1]], list(pcell[2])]
    sites = []
    for ix in range(2):
        for iy in range(2):
            for lab, p in psites:
                f = [(p[0] + ix) / 2, (p[1] + iy) / 2, p[2]]
                if lab.startswith("Cr"):
                    sites.append(("Cr1" if sign_fn(ix, iy, p[2]) else "Cr2", f))
                else:
                    sites.append((lab, f))
    return cell, sites


def slab(z):  # slab A: Cr around N at z=0; slab B: around N at z=1/2
    return 0 if (z < 0.25 or z > 0.75) else 1


CONFIGS = {
    "afmip22": (lambda ix, iy, z: ix == 0, None),
    "aslab22": (lambda ix, iy, z: (ix == 0) ^ (slab(z) == 1), None),
    "checker_u15": (lambda ix, iy, z: (ix + iy) % 2 == 0, "1.5"),
    "checker_u3": (lambda ix, iy, z: (ix + iy) % 2 == 0, "3.0"),
}

runs = {}
for comp in ("Cr2AlN", "Cr2GaN"):
    a_el = A_ELEM[comp]
    pcell, psites = parse_input_geom(os.path.join(SCREEN, f"{comp}_u0", "nm", "pw.in"))
    assert len(psites) == 8
    species = [("Cr1", "Cr"), (a_el, a_el), ("N", "N"), ("Cr2", "Cr")]
    for name, (sign_fn, u) in CONFIGS.items():
        cell, sites = build_22(pcell, psites, sign_fn)
        n1 = sum(1 for s, _ in sites if s == "Cr1")
        n2 = sum(1 for s, _ in sites if s == "Cr2")
        assert n1 == n2 == 8, (comp, name, n1, n2)
        hub = [f"U Cr1-3d {u}", f"U Cr2-3d {u}"] if u else None
        path = os.path.join(OUT, "verify", comp, name)
        write_pw(path, f"{comp}_{name}", species, cell, sites, (6, 6, 2),
                 mag={"Cr1": 0.4, "Cr2": -0.4}, hubbard=hub)
        bundle = f"verify_{comp}_{'u' if u else 'u0'}"
        runs.setdefault(bundle, []).append(f"verify/{comp}/{name}")

SLURM = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=mpi
#SBATCH --qos=cpu
#SBATCH --account=c4139
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --output=slurm-%j.out

module load qe/7.5-cpu
BASE="$SLURM_SUBMIT_DIR"
while read -r RUN; do
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    [ -f pw.out ] && grep -q "JOB DONE" pw.out && continue
    srun --input=none --mpi=pmix pw.x -nk 8 -inp pw.in > pw.out
done < "$BASE/runs_{name}.txt"
"""
for name, lst in runs.items():
    open(os.path.join(OUT, f"runs_{name}.txt"), "w").write("\n".join(lst) + "\n")
    open(os.path.join(OUT, f"job_{name}.slurm"), "w").write(SLURM.format(name=name))
    print(f"{name}: {len(lst)} runs -> {lst}")
