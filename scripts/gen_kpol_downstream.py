#!/usr/bin/env python3
"""Downstream decks on the final Cr2AlN ground state (Gate A re-decided 2026-12-01 19:53): the polarized K state
(K-point up-up-down planes stacked antiparallel across N; all Cr magnetic, M = 0), relaxed in
calculations/08_gs_closure/kpoint/Cr2AlN/polS (species CrA..CrF, seeds in its pw.in).

Usage: gen_kpol_downstream.py <Cr2AlN|Cr2GaN> [source run name, default polS]
Builds calculations/11_kpol/:
  elastic/<comp>/{ref,e??_???}   24 strains (+-0.5, +-1 %) + ref, 'relax' + tstress, k 7x7x2; same strain convention
                                 as 07_checker / 10_ud0, so elastic_analysis.py applies unchanged
  electronic/<comp>/             scf 7x7x2 -> nscf 14x14x4 tetrahedra_opt nosym -> dos.x / projwfc.x (-20..25 eV,
                                 qe/7.5-cpu module on the GPU node, ulimit -s unlimited for projwfc)
  phonon/<comp>/disp-NNN         phonopy 2x2x1 (96 atoms), 0.01 A, site moments passed to phonopy (magnetic
                                 symmetry); supercell labels from phonopy's s2u map; k 4x4x2, disk_io none
GPU jobs: one A100 each, validated qe/7.5-gpu recipe; elastic in 4 bundles, phonons in bundles of <= 8.
Run with a python that has phonopy:  ~/.venvs/ia-libro/bin/python scripts/gen_kpol_downstream.py Cr2AlN
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
COMP = sys.argv[1]
SRCNAME = sys.argv[2] if len(sys.argv) > 2 else 'polS'
SRC = CALC / '08_gs_closure' / 'kpoint' / COMP / SRCNAME
OUT = Path(os.environ['OUTDIR']) if os.environ.get('OUTDIR') else CALC / '11_kpol'   # OUTDIR: build elsewhere, copy parts
BOHR = 0.529177210903
PSEUDO = {'Cr': ('51.996', 'Cr.pbe-spn-kjpaw_psl.1.0.0.UPF'), 'Al': ('26.982', 'Al.pbe-n-kjpaw_psl.1.0.0.UPF'),
          'Ga': ('69.723', 'Ga.pbe-dn-kjpaw_psl.1.0.0.UPF'), 'N': ('14.007', 'N.pbe-n-kjpaw_psl.1.0.0.UPF')}
KMESH = (7, 7, 2)


def element(lab):
    return 'Cr' if lab.startswith('Cr') else lab


def parse(pw_out, pw_in):
    text = pw_out.read_text(errors='ignore')
    assert 'JOB DONE' in text
    blk = text.split('Begin final coordinates')[-1].split('End final coordinates')[0]
    m = re.search(r'CELL_PARAMETERS \((angstrom|alat=\s*([\d.]+))\)\n((?:.*\n){3})', blk)
    scale = 1.0 if m.group(1) == 'angstrom' else float(m.group(2)) * BOHR
    cell = np.array([[float(x) for x in l.split()] for l in m.group(3).strip().splitlines()]) * scale
    m = re.search(r'ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)', blk)
    rows = [r.split() for r in m.group(1).strip().splitlines()]
    labels = [r[0] for r in rows]
    frac = np.array([[float(x) for x in r[1:4]] for r in rows])
    # seeds per species from the source input (keeps the SCF in the same basin)
    tin = pw_in.read_text()
    species = [l.split()[0] for l in tin.split('ATOMIC_SPECIES')[1].split('CELL_PARAMETERS')[0].strip().splitlines()]
    seeds = {species[int(i) - 1]: float(v) for i, v in re.findall(r'starting_magnetization\((\d+)\) = ([-\d.]+)', tin)}
    # final site moments (for phonopy's magnetic symmetry)
    last = text.split('Magnetic moment per site')[-1].splitlines()[1:1 + len(labels)]
    mom = np.array([float(l.split('magn=')[1].split()[0]) for l in last])
    return cell, labels, frac, seeds, mom


def pw_input(calc, prefix, labels, cell, frac, kmesh, seeds, extra_control='', extra_system='',
             occupations="  occupations = 'smearing'\n  smearing = 'marzari-vanderbilt'\n  degauss = 0.015",
             ions=False, stress=True):
    species = list(dict.fromkeys(labels))
    mag = [f'  starting_magnetization({i}) = {seeds[s]}' for i, s in enumerate(species, 1) if s in seeds]
    spec = '\n'.join(f'  {s}  {PSEUDO[element(s)][0]}  {PSEUDO[element(s)][1]}' for s in species)
    cell_s = '\n'.join('  %.10f %.10f %.10f' % tuple(v) for v in cell)
    pos_s = '\n'.join('  %s  %.10f %.10f %.10f' % (s, *f) for s, f in zip(labels, frac))
    return f"""&CONTROL
  calculation = '{calc}'
  prefix = '{prefix}'
  pseudo_dir = '/home/tomas.rojas_s/pseudo'
  outdir = './tmp'
{'  tstress = .true.' + chr(10) if stress else ''}  tprnfor = .true.
{extra_control}/
&SYSTEM
  ibrav = 0
  nat = {len(labels)}
  ntyp = {len(species)}
  ecutwfc = 70.0
  ecutrho = 560.0
{occupations}
  nspin = 2
{chr(10).join(mag)}
{extra_system}/
&ELECTRONS
  conv_thr = 1.0d-8
  mixing_mode = 'local-TF'
  mixing_beta = 0.2
  electron_maxstep = 300
/
{'&IONS' + chr(10) + '/' + chr(10) if ions else ''}ATOMIC_SPECIES
{spec}
CELL_PARAMETERS angstrom
{cell_s}
ATOMIC_POSITIONS crystal
{pos_s}
K_POINTS automatic
  {kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0
"""


HEAD = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks={ntasks}
#SBATCH --cpus-per-task={cpt}
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH --time={time}
#SBATCH --output=slurm-%j.out
module purge
module load qe/7.5-gpu
source /opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/hpcx-init-ompi.sh && hpcx_load
export PMIX_INSTALL_PREFIX=$OPAL_PREFIX OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,smcuda
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
BASE="$SLURM_SUBMIT_DIR"
echo "$(date) host $(hostname)"; nvidia-smi -L
"""
PW = 'srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1'
LOOP = """while read -r RUN; do
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    [ -f pw.out ] && grep -q "JOB DONE" pw.out && continue
    {pw} -inp pw.in > pw.out
    echo "$(date) $RUN: $(grep -m1 'GPU acceleration' pw.out) | $(grep -c 'JOB DONE' pw.out) done"
done < "$BASE/runs_{name}.txt"
"""


def job(name, runs, time):
    (OUT / f'runs_{name}.txt').write_text('\n'.join(runs) + '\n')
    (OUT / f'job_{name}_gpu.slurm').write_text(HEAD.format(name=name, ntasks=1, cpt=8, time=time)
                                               + LOOP.format(pw=PW, name=name))
    print(f'{name}: {len(runs)} runs')


cell, labels, frac, seeds, mom = parse(SRC / 'pw.out', SRC / 'pw.in')
tag = f'{COMP}_kpol'
OUT.mkdir(parents=True, exist_ok=True)

# ---- elastic
STRAINS = {'exx': (0, 0), 'eyy': (1, 1), 'ezz': (2, 2), 'exy': (0, 1), 'exz': (0, 2), 'eyz': (1, 2)}
MAGS = {'m10': -0.01, 'm05': -0.005, 'p05': 0.005, 'p10': 0.01}
relax = '  etot_conv_thr = 1.0d-5\n  forc_conv_thr = 1.0d-4\n  nstep = 200\n'
runs = [f'elastic/{COMP}/ref']
d = OUT / runs[0]; d.mkdir(parents=True, exist_ok=True)
(d / 'pw.in').write_text(pw_input('relax', f'{tag}_ref', labels, cell, frac, KMESH, seeds, relax, ions=True))
for sname, (i, j) in STRAINS.items():
    for mtag, dd in MAGS.items():
        eps = np.zeros((3, 3))
        if i == j:
            eps[i, i] = dd
        else:
            eps[i, j] = eps[j, i] = dd / 2
        r = f'elastic/{COMP}/{sname}_{mtag}'
        d = OUT / r; d.mkdir(parents=True, exist_ok=True)
        (d / 'pw.in').write_text(pw_input('relax', f'{tag}_{sname}_{mtag}', labels, cell + cell @ eps, frac, KMESH,
                                          seeds, relax, ions=True))
        runs.append(r)
EL_B = int(os.environ.get('EL_BUNDLES', 4))          # fewer bundles when the 20-job per-user queue limit is tight
for b in range(EL_B):                                # interleaved, so every bundle starts on a different strain
    job(f'kpel_{COMP}_{b}', runs[b::EL_B], '20:00:00' if EL_B < 4 else '14:00:00')

# ---- electronic
d = OUT / 'electronic' / COMP; d.mkdir(parents=True, exist_ok=True)
(d / 'scf.in').write_text(pw_input('scf', tag, labels, cell, frac, KMESH, seeds, stress=False))
(d / 'nscf.in').write_text(pw_input('nscf', tag, labels, cell, frac, (14, 14, 4), seeds, stress=False,
                                    extra_system='  nosym = .true.\n',
                                    occupations="  occupations = 'tetrahedra_opt'"))
for exe, card, field in (('dos', 'DOS', f"  fildos = '{tag}.dos'"), ('projwfc', 'PROJWFC', f"  filpdos = '{tag}'")):
    (d / f'{exe}.in').write_text(f"&{card}\n  prefix = '{tag}'\n  outdir = './tmp'\n{field}\n"
                                 "  emin = -20.0\n  emax = 25.0\n  deltae = 0.01\n/\n")
elec = HEAD.format(name=f'kpelec_{COMP}', ntasks=8, cpt=1, time='04:00:00') + f"""cd "$BASE/electronic/{COMP}"
grep -q "JOB DONE" scf.out 2>/dev/null || {PW} -inp scf.in > scf.out
grep -q "JOB DONE" nscf.out 2>/dev/null || {PW} -inp nscf.in > nscf.out
hpcx_unload 2>/dev/null; unset OPAL_PREFIX PMIX_INSTALL_PREFIX OMPI_MCA_pml OMPI_MCA_btl
module purge; module load qe/7.5-cpu; export OMP_NUM_THREADS=1
ulimit -s unlimited   # projwfc.x segfaulted (forrtl 174) in partialdos with the default stack, job 148701
srun --input=none --mpi=pmix -n 8 --cpus-per-task=1 dos.x -inp dos.in > dos.out
srun --input=none --mpi=pmix -n 8 --cpus-per-task=1 projwfc.x -inp projwfc.in > projwfc.out
echo "$(date) scf $(grep -c 'JOB DONE' scf.out) nscf $(grep -c 'JOB DONE' nscf.out) dos $(grep -c 'JOB DONE' dos.out) projwfc $(grep -c 'JOB DONE' projwfc.out)"
"""
(OUT / f'job_kpelec_{COMP}_gpu.slurm').write_text(elec)
print(f'kpelec_{COMP}: scf + nscf (GPU) + dos + projwfc (CPU module)')

# ---- phonons
symbols = [element(l) for l in labels]
magmoms = [round(float(m), 1) if element(l) == 'Cr' else 0.0 for l, m in zip(labels, mom)]
ucell = PhonopyAtoms(symbols=symbols, cell=cell, scaled_positions=frac, magnetic_moments=magmoms)
ph = Phonopy(ucell, supercell_matrix=np.diag([2, 2, 1]), primitive_matrix='P')
ph.generate_displacements(distance=0.01)
scs = ph.supercells_with_displacements
s2u = ph.supercell.s2u_map    # supercell atom -> supercell index of its representative (same order in displaced cells)
u2u = ph.supercell.u2u_map    # representative supercell index -> unit-cell index
print(f'phonons: {len(scs)} displacements of a {len(scs[0])}-atom supercell; unit-cell moments {sorted(set(magmoms))}')
PH = OUT / 'phonon' / COMP
PH.mkdir(parents=True, exist_ok=True)
ph_runs = []
for i, sc in enumerate(scs, 1):
    lab = [labels[u2u[s2u[k]]] for k in range(len(sc.symbols))]
    assert all(element(a) == b for a, b in zip(lab, sc.symbols))
    name = f'disp-{i:03d}'
    dd = PH / name; dd.mkdir(exist_ok=True)
    (dd / 'pw.in').write_text(pw_input('scf', f'{tag}_{name}', lab, sc.cell, sc.scaled_positions, (4, 4, 2), seeds,
                                       extra_control="  disk_io = 'none'\n", stress=False))
    ph_runs.append(f'phonon/{COMP}/{name}')
ph.save(PH / 'phonopy_disp.yaml', settings={'force_sets': False})
PH_PER = int(os.environ.get('PH_PER', 8))
nb = max(1, int(np.ceil(len(ph_runs) / PH_PER)))
for b in range(nb):
    job(f'kpph_{COMP}_{b}', ph_runs[b::nb], '10:00:00' if PH_PER <= 8 else '16:00:00')
