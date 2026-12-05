#!/usr/bin/env python3
"""WP2A of REVIVAL_PLAN_2026-12-01.md: close the U = 0 ground-state search.

Builds calculations/08_gs_closure/:

  kpoint/<comp>/<pattern>_r<shift>   sqrt3 x sqrt3 R30 supercell (24 atoms, 3 Cr per plane)
      K-point (q = (1/3,1/3,0)) three-colour states; the measured SDW of Cr2GaN is
      k = (0.365,0.365,0) (Mao et al., CPL 39, 097501 (2022)), i.e. close to K.
      colour c = (n1 + n2 + shift*[upper plane of the slab]) mod 3, n = primitive-cell index
      patterns (starting_magnetization per colour 0/1/2):
        sdw  +0.4 / -0.2 / -0.2   sinusoidal modulation sampled at K (compensated)
        uud  +0.4 / +0.4 / -0.4   up-up-down ferrimagnet
        ud0  0.0  / +0.4 / -0.4   up-down-zero (compensated)
      shift 0 / 1: two registries of the pattern between the two Cr planes of a slab.
      (At the nearest-neighbour level both registries give every Cr one cross-N neighbour
      of each colour; they can differ only through further neighbours.)
      k = 7x7x2 (Gamma-centred), the density-equivalent of the 12x12x2 production mesh.

  cslab22/<comp>   the checker state with the two Cr2N slabs in anti-phase (the
      inter-slab stacking of the checker; aslab22 for the old stripe never converged).
      Started from the relaxed checker geometry; mixing_beta 0.1, mixing_ndim 12,
      400 SCF steps.

All settings otherwise identical to 06_referee/inplane and verify (PBE PAW 70/560 Ry,
MV 0.015 Ry, local-TF, vc-relax cell_dofree='all', U = 0), so energies per f.u.
compare directly with the checker (-28/-44 meV/f.u. vs AFM-ip).
Also writes 07_checker/runs_ckph_missing_{a,b}.txt + job scripts for the 6 phonon
displacements that never reached scratch in August.
"""
import math
import os
import re

import numpy as np

BOHR = 0.529177210903
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALC = os.path.join(ROOT, "calculations")
OUT = os.path.join(CALC, "08_gs_closure")
SCREEN = os.path.join(CALC, "01_magnetic_screening")
INPLANE = os.path.join(CALC, "06_referee", "inplane")

PSEUDO = {
    "Cr": ("51.996", "Cr.pbe-spn-kjpaw_psl.1.0.0.UPF"),
    "Al": ("26.982", "Al.pbe-n-kjpaw_psl.1.0.0.UPF"),
    "Ga": ("69.723", "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF"),
    "N": ("14.007", "N.pbe-n-kjpaw_psl.1.0.0.UPF"),
}
A_ELEM = {"Cr2AlN": "Al", "Cr2GaN": "Ga"}
CR_MAG = {"Cr1": 0.4, "Cr2": -0.4, "Cr3": -0.2, "Cr4": 0.0}


def parse_input_geom(pw_in):
    text = open(pw_in).read()
    a = float(re.search(r"celldm\(1\) = ([\d.]+)", text).group(1)) * BOHR
    coa = float(re.search(r"celldm\(3\) = ([\d.]+)", text).group(1))
    cell = np.array([[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, a * coa]])
    m = re.search(r"ATOMIC_POSITIONS crystal\n((?:\s*\S+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\n)+)", text)
    sites = [(r.split()[0], np.array([float(x) for x in r.split()[1:4]]))
             for r in m.group(1).strip().splitlines()]
    return cell, sites


def parse_ibrav0_input(pw_in):
    text = open(pw_in).read()
    m = re.search(r"CELL_PARAMETERS angstrom\n((?:.*\n){3})", text)
    cell = np.array([[float(x) for x in l.split()] for l in m.group(1).strip().splitlines()])
    m = re.search(r"ATOMIC_POSITIONS crystal\n((?:\s*\S+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\n)+)", text)
    sites = [(r.split()[0], np.array([float(x) for x in r.split()[1:4]]))
             for r in m.group(1).strip().splitlines()]
    return cell, sites


def parse_final(pw_out):
    text = open(pw_out, errors="ignore").read()
    blk = text.split("Begin final coordinates")[-1].split("End final coordinates")[0]
    m = re.search(r"CELL_PARAMETERS \((angstrom|alat=\s*([\d.]+))\)\n((?:.*\n){3})", blk)
    scale = 1.0 if m.group(1) == "angstrom" else float(m.group(2)) * BOHR
    cell = np.array([[float(x) for x in l.split()] for l in m.group(3).strip().splitlines()]) * scale
    m = re.search(r"ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)", blk)
    sites = [(r.split()[0], np.array([float(x) for x in r.split()[1:4]]))
             for r in m.group(1).strip().splitlines()]
    return cell, sites


def write_pw(path, prefix, species, cell, sites, kmesh, electrons):
    os.makedirs(path, exist_ok=True)
    sys_lines = ["&SYSTEM", "  ibrav = 0", f"  nat = {len(sites)}",
                 f"  ntyp = {len(species)}", "  ecutwfc = 70.0", "  ecutrho = 560.0",
                 "  occupations = 'smearing'", "  smearing = 'marzari-vanderbilt'",
                 "  degauss = 0.015", "  nspin = 2"]
    for i, (lab, _el) in enumerate(species, 1):
        if lab in CR_MAG:
            sys_lines.append(f"  starting_magnetization({i}) = {CR_MAG[lab]}")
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
{electrons}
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
    open(os.path.join(path, "pw.in"), "w").write(body)


ELEC_STD = "  conv_thr = 1.0d-8\n  mixing_mode = 'local-TF'\n  mixing_beta = 0.2\n  electron_maxstep = 300"
ELEC_SLOW = ("  conv_thr = 1.0d-8\n  mixing_mode = 'local-TF'\n  mixing_beta = 0.1\n"
             "  mixing_ndim = 12\n  electron_maxstep = 400")

PATTERNS = {  # colour -> species label (see CR_MAG)
    "sdw": {0: "Cr1", 1: "Cr3", 2: "Cr3"},
    "uud": {0: "Cr1", 1: "Cr1", 2: "Cr2"},
    "ud0": {0: "Cr4", 1: "Cr1", 2: "Cr2"},
}
S_R3 = np.array([[2, 1, 0], [-1, 1, 0], [0, 0, 1]])   # sqrt3 x sqrt3 R30, det = 3
COSETS = [(0, 0), (1, 0), (2, 0)]


def build_r3(pcell, psites, pattern, shift):
    cell = S_R3 @ pcell
    inv = np.linalg.inv(cell)
    sites = []
    for n1, n2 in COSETS:
        for lab, p in psites:
            cart = (p + np.array([n1, n2, 0])) @ pcell
            f = np.mod(cart @ inv, 1.0)
            f[np.abs(f - 1.0) < 1e-8] = 0.0
            if lab.startswith("Cr"):
                upper = p[0] > 0.5          # tau = (2/3,1/3): the other Cr plane of each slab
                colour = (n1 + n2 + (shift if upper else 0)) % 3
                sites.append((PATTERNS[pattern][colour], f))
            else:
                sites.append((lab, f))
    return cell, sites


def check_colouring(cell, sites):
    """Every Cr: 6 in-plane NN, none of its own colour label pattern (sanity)."""
    cr = [(s, f @ cell) for s, f in sites if s.startswith("Cr")]
    a = np.linalg.norm(cell[0]) / math.sqrt(3)
    shifts = [np.array([i, j, 0]) @ cell for i in (-1, 0, 1) for j in (-1, 0, 1)]
    for s, r in cr:
        nn = [s2 for s2, r2 in cr for sh in shifts
              if abs(np.linalg.norm(r2 + sh - r) - a) < 0.05 and abs((r2 + sh - r)[2]) < 0.3]
        assert len(nn) == 6, len(nn)


def slab(z):
    return 0 if (z < 0.25 or z > 0.75) else 1


runs = {}
for comp in ("Cr2AlN", "Cr2GaN"):
    a_el = A_ELEM[comp]
    pcell, psites = parse_input_geom(os.path.join(SCREEN, f"{comp}_u0", "nm", "pw.in"))
    assert len(psites) == 8

    # --- K-point screen
    for pattern in PATTERNS:
        for shift in (0, 1):
            cell, sites = build_r3(pcell, psites, pattern, shift)
            assert len(sites) == 24
            check_colouring(cell, sites)
            labels = sorted({s for s, _ in sites if s.startswith("Cr")})
            species = [(l, "Cr") for l in labels] + [(a_el, a_el), ("N", "N")]
            name = f"{pattern}_r{shift}"
            path = os.path.join(OUT, "kpoint", comp, name)
            write_pw(path, f"{comp}_k_{name}", species, cell, sites, (7, 7, 2), ELEC_STD)
            runs.setdefault(f"gs_kpt_{comp}", []).append(f"kpoint/{comp}/{name}")

    # --- checker with slabs in anti-phase, from the relaxed checker geometry
    src_in = os.path.join(INPLANE, comp, "checker", "pw.in")
    _, in_sites = parse_ibrav0_input(src_in)
    rcell, rsites = parse_final(os.path.join(INPLANE, comp, "checker", "pw.out"))
    assert [s for s, _ in in_sites] == [s for s, _ in rsites]
    new_sites, n_up = [], 0
    for (lab, fin), (_, frel) in zip(in_sites, rsites):
        if lab.startswith("Cr"):
            ix, iy = int(fin[0] * 2 + 1e-6), int(fin[1] * 2 + 1e-6)
            up_checker = (ix + iy) % 2 == 0
            assert up_checker == (lab == "Cr1"), (comp, fin, lab)   # input is the checker
            up = up_checker ^ (slab(fin[2]) == 1)
            n_up += up
            new_sites.append(("Cr1" if up else "Cr2", frel))
        else:
            new_sites.append((lab, frel))
    assert n_up == 8
    species = [("Cr1", "Cr"), (a_el, a_el), ("N", "N"), ("Cr2", "Cr")]
    path = os.path.join(OUT, "cslab22", comp)
    write_pw(path, f"{comp}_cslab22", species, rcell, new_sites, (6, 6, 2), ELEC_SLOW)
    runs.setdefault("gs_cslab", []).append(f"cslab22/{comp}")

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
    srun --input=none --mpi=pmix pw.x -nk {nk} -inp pw.in > pw.out
done < "$BASE/runs_{name}.txt"
"""
for name, lst in runs.items():
    open(os.path.join(OUT, f"runs_{name}.txt"), "w").write("\n".join(lst) + "\n")
    open(os.path.join(OUT, f"job_{name}.slurm"), "w").write(SLURM.format(name=name, nk=8))
    print(f"{name}: {len(lst)} runs -> {lst}")

# --- phonon displacements that never reached scratch in August (07_checker)
CK = os.path.join(CALC, "07_checker")
missing = sorted(f"phonon/{c}/{d}" for c in ("Cr2AlN", "Cr2GaN")
                 for d in os.listdir(os.path.join(CK, "phonon", c))
                 if d.startswith("disp-") and not os.path.exists(os.path.join(CK, "phonon", c, d, "pw.out")))
halves = {"ckph_missing_a": [m for m in missing if "Cr2GaN" in m][:3]}
halves["ckph_missing_b"] = [m for m in missing if m not in halves["ckph_missing_a"]]
for name, lst in halves.items():
    open(os.path.join(CK, f"runs_{name}.txt"), "w").write("\n".join(lst) + "\n")
    open(os.path.join(CK, f"job_{name}.slurm"), "w").write(SLURM.format(name=name, nk=8))
    print(f"{name}: {len(lst)} runs -> {lst}")
