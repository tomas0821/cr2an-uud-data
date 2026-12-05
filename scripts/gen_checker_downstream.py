#!/usr/bin/env python3
"""Downstream property decks on the confirmed 2x2x1 checker ground state.

Builds calculations/07_checker/:
  elastic/<comp>/{ref,e??_???}   24-strain + ref set, ionic relax + stress
  electronic/<comp>/             scf -> nscf (tetrahedra, doubled mesh) ->
                                 dos.x/projwfc.x with the WIDE window
plus split run lists and SLURM bundles (mpi / cpu QOS / account c4139).

Unit cells: final vc-relaxed checker cells from 06_referee/inplane/<comp>/checker.
Labels (Cr1/Cr2 checker pattern) are carried through from the relaxed output.
"""
import os
import re

BOHR = 0.529177210903
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALC = os.path.join(ROOT, "calculations")
OUT = os.path.join(CALC, "07_checker")
SRC = os.path.join(CALC, "06_referee", "inplane")

PSEUDO = {
    "Cr": ("51.996", "Cr.pbe-spn-kjpaw_psl.1.0.0.UPF"),
    "Al": ("26.982", "Al.pbe-n-kjpaw_psl.1.0.0.UPF"),
    "Ga": ("69.723", "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF"),
    "N": ("14.007", "N.pbe-n-kjpaw_psl.1.0.0.UPF"),
}
A_ELEM = {"Cr2AlN": "Al", "Cr2GaN": "Ga"}


def parse_final(pw_out):
    text = open(pw_out, errors="ignore").read()
    blk = text.split("Begin final coordinates")[-1].split("End final coordinates")[0]
    m = re.search(r"CELL_PARAMETERS \((angstrom|alat=\s*[\d.]+)\)\n"
                  r"((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\n){3})", blk)
    scale = 1.0 if m.group(1) == "angstrom" else float(m.group(1).split("=")[1]) * BOHR
    cell = [[float(x) * scale for x in row.split()] for row in m.group(2).strip().splitlines()]
    m = re.search(r"ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)", blk)
    sites = [(r.split()[0], [float(x) for x in r.split()[1:4]])
             for r in m.group(1).strip().splitlines()]
    return cell, sites


def pw_input(calc, prefix, species, cell, sites, kmesh, extra_control="",
             occupations="  occupations = 'smearing'\n  smearing = 'marzari-vanderbilt'\n  degauss = 0.015"):
    sys_mag = []
    for i, (lab, _el) in enumerate(species, 1):
        if lab == "Cr1":
            sys_mag.append(f"  starting_magnetization({i}) = 0.4")
        elif lab == "Cr2":
            sys_mag.append(f"  starting_magnetization({i}) = -0.4")
    spec = "\n".join(f"  {lab}  {PSEUDO[el][0]}  {PSEUDO[el][1]}" for lab, el in species)
    cell_s = "\n".join("  %.10f %.10f %.10f" % tuple(v) for v in cell)
    pos_s = "\n".join("  %s  %.10f %.10f %.10f" % (s, *p) for s, p in sites)
    ions = "&IONS\n/\n" if calc == "relax" else ""
    return f"""&CONTROL
  calculation = '{calc}'
  prefix = '{prefix}'
  pseudo_dir = '/home/tomas.rojas_s/pseudo'
  outdir = './tmp'
  tstress = .true.
  tprnfor = .true.
{extra_control}/
&SYSTEM
  ibrav = 0
  nat = {len(sites)}
  ntyp = {len(species)}
  ecutwfc = 70.0
  ecutrho = 560.0
{occupations}
  nspin = 2
{chr(10).join(sys_mag)}
/
&ELECTRONS
  conv_thr = 1.0d-8
  mixing_mode = 'local-TF'
  mixing_beta = 0.2
  electron_maxstep = 300
/
{ions}ATOMIC_SPECIES
{spec}
CELL_PARAMETERS angstrom
{cell_s}
ATOMIC_POSITIONS crystal
{pos_s}
K_POINTS automatic
  {kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0
"""


STRAINS = {"exx": (0, 0), "eyy": (1, 1), "ezz": (2, 2),
           "exy": (0, 1), "exz": (0, 2), "eyz": (1, 2)}
MAGS = {"m10": -0.01, "m05": -0.005, "p05": 0.005, "p10": 0.01}

bundles = {}
for comp in ("Cr2AlN", "Cr2GaN"):
    a_el = A_ELEM[comp]
    cell, sites = parse_final(os.path.join(SRC, comp, "checker", "pw.out"))
    assert len(sites) == 32
    labs = [l for l, _ in sites]
    assert labs.count("Cr1") == labs.count("Cr2") == 8
    species = [(lab, "Cr" if lab.startswith("Cr") else lab)
               for lab in dict.fromkeys(labs)]

    # ---- elastic
    relax_extra = "  etot_conv_thr = 1.0d-5\n  forc_conv_thr = 1.0d-4\n  nstep = 200\n"
    runs = []
    d = os.path.join(OUT, "elastic", comp, "ref")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "pw.in"), "w").write(pw_input(
        "relax", f"{comp}_ck_ref", species, cell, sites, (6, 6, 2), relax_extra))
    runs.append(f"elastic/{comp}/ref")
    for sname, (i, j) in STRAINS.items():
        for tag, dd in MAGS.items():
            eps = [[0.0] * 3 for _ in range(3)]
            if i == j:
                eps[i][i] = dd
            else:
                eps[i][j] = eps[j][i] = dd / 2
            ncell = [[cell[r][c] + sum(cell[r][k] * eps[k][c] for k in range(3))
                      for c in range(3)] for r in range(3)]
            d = os.path.join(OUT, "elastic", comp, f"{sname}_{tag}")
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "pw.in"), "w").write(pw_input(
                "relax", f"{comp}_ck_{sname}_{tag}", species, ncell, sites,
                (6, 6, 2), relax_extra))
            runs.append(f"elastic/{comp}/{sname}_{tag}")
    for b in range(3):
        bundles[f"ckel_{comp}_{b}"] = runs[b::3]

    # ---- electronic
    d = os.path.join(OUT, "electronic", comp)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "scf.in"), "w").write(pw_input(
        "scf", f"{comp}_ck", species, cell, sites, (6, 6, 2)))
    open(os.path.join(d, "nscf.in"), "w").write(pw_input(
        "nscf", f"{comp}_ck", species, cell, sites, (12, 12, 4),
        occupations="  occupations = 'tetrahedra_opt'"))
    for exe, card, fields in (("dos", "DOS", "  fildos = '{c}_ck.dos'"),
                              ("projwfc", "PROJWFC", "  filpdos = '{c}_ck'")):
        open(os.path.join(d, f"{exe}.in"), "w").write(f"""&{card}
  prefix = '{comp}_ck'
  outdir = './tmp'
{fields.format(c=comp)}
  emin = -20.0
  emax = 25.0
  deltae = 0.01
/
""")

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
for name, lst in bundles.items():
    open(os.path.join(OUT, f"runs_{name}.txt"), "w").write("\n".join(lst) + "\n")
    open(os.path.join(OUT, f"job_{name}.slurm"), "w").write(SLURM.format(name=name))
    print(f"{name}: {len(lst)} runs")

open(os.path.join(OUT, "job_ckelec.slurm"), "w").write("""#!/bin/bash
#SBATCH --job-name=ckelec
#SBATCH --partition=mpi
#SBATCH --qos=cpu
#SBATCH --account=c4139
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --output=slurm-%j.out

module load qe/7.5-cpu
BASE="$SLURM_SUBMIT_DIR"
for COMP in Cr2AlN Cr2GaN; do
    cd "$BASE/electronic/$COMP" || continue
    srun --input=none --mpi=pmix pw.x -nk 8 -inp scf.in > scf.out
    srun --input=none --mpi=pmix pw.x -nk 8 -inp nscf.in > nscf.out
    srun --input=none --mpi=pmix -n 8 dos.x -inp dos.in > dos.out
    srun --input=none --mpi=pmix -n 8 projwfc.x -inp projwfc.in > projwfc.out
done
""")
print("ckelec: 2x (scf+nscf+dos+projwfc)")
