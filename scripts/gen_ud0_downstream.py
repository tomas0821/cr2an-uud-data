#!/usr/bin/env python3
"""Downstream decks for the Cr2AlN ground state after Gate A (2026-12-01): the compensated K-point state "ud0"
(sqrt3 x sqrt3, 24 atoms; one Cr sublattice non-magnetic, the other two +-1.50 muB).

Source: calculations/08_gs_closure/kpoint/Cr2AlN/ud0_r0 (relaxed; species Cr1 = up, Cr2 = down, Cr4 = zero moment).
Builds calculations/10_ud0/:
  elastic/Cr2AlN/{ref,e??_???}   24 strains (+-0.5, +-1 %) + ref, 'relax' + tstress, k 7x7x2 -- same protocol and
                                 strain convention as 07_checker (gen_checker_downstream.py), so elastic_analysis.py
                                 applies unchanged
  electronic/Cr2AlN/             scf (7x7x2) -> nscf (14x14x4, tetrahedra_opt, nosym: the July/checker Cr2AlN projwfc
                                 crashed on a symmetry matrix) -> dos.x / projwfc.x, window -20..25 eV
  phonon/Cr2AlN/disp-NNN         phonopy 2x2x1 supercell (96 atoms, ~9.8 x 9.8 x 13 A), displacements 0.01 A,
                                 magnetic moments (+1, -1, 0) passed to phonopy so the set respects the magnetic
                                 symmetry; scf + forces, k 4x4x2, disk_io none
GPU job scripts use the validated qe/7.5-gpu recipe (one A100 per job, 1 rank x 8 threads, -nk 1 -nd 1); dos.x and
projwfc.x exist only in qe/7.5-cpu, so the electronic job switches modules for them on the same node.

Run with a python that has phonopy:  ~/.venvs/ia-libro/bin/python scripts/gen_ud0_downstream.py
"""
import re
from pathlib import Path

import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
SRC = CALC / '08_gs_closure' / 'kpoint' / 'Cr2AlN' / 'ud0_r0' / 'pw.out'
OUT = CALC / '10_ud0'
COMP = 'Cr2AlN'
BOHR = 0.529177210903
PSEUDO = {'Cr': ('51.996', 'Cr.pbe-spn-kjpaw_psl.1.0.0.UPF'), 'Al': ('26.982', 'Al.pbe-n-kjpaw_psl.1.0.0.UPF'),
          'N': ('14.007', 'N.pbe-n-kjpaw_psl.1.0.0.UPF')}
MAG = {'Cr1': 0.4, 'Cr2': -0.4, 'Cr4': 0.0}
KMESH = (7, 7, 2)


def parse_final(pw_out):
    text = pw_out.read_text(errors='ignore')
    assert 'JOB DONE' in text
    blk = text.split('Begin final coordinates')[-1].split('End final coordinates')[0]
    m = re.search(r'CELL_PARAMETERS \((angstrom|alat=\s*([\d.]+))\)\n((?:.*\n){3})', blk)
    scale = 1.0 if m.group(1) == 'angstrom' else float(m.group(2)) * BOHR
    cell = np.array([[float(x) for x in l.split()] for l in m.group(3).strip().splitlines()]) * scale
    m = re.search(r'ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)', blk)
    rows = [r.split() for r in m.group(1).strip().splitlines()]
    return cell, [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


def element(lab):
    return 'Cr' if lab.startswith('Cr') else lab


def pw_input(calc, prefix, labels, cell, frac, kmesh, extra_control='', extra_system='',
             occupations="  occupations = 'smearing'\n  smearing = 'marzari-vanderbilt'\n  degauss = 0.015",
             ions=False):
    species = list(dict.fromkeys(labels))
    mag = [f'  starting_magnetization({i}) = {MAG[s]}' for i, s in enumerate(species, 1) if s in MAG]
    spec = '\n'.join(f'  {s}  {PSEUDO[element(s)][0]}  {PSEUDO[element(s)][1]}' for s in species)
    cell_s = '\n'.join('  %.10f %.10f %.10f' % tuple(v) for v in cell)
    pos_s = '\n'.join('  %s  %.10f %.10f %.10f' % (s, *f) for s, f in zip(labels, frac))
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


GPU_HEAD = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks={ntasks}
#SBATCH --cpus-per-task={cpt}
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%j.out
# validated qe/7.5-gpu recipe (mnse2 stage_c g1): 1 A100, 1 rank x 8 OpenMP threads, -nk 1 -nd 1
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


def job(name, runs, ntasks=1, cpt=8):
    (OUT / f'runs_{name}.txt').write_text('\n'.join(runs) + '\n')
    (OUT / f'job_{name}_gpu.slurm').write_text(GPU_HEAD.format(name=name, ntasks=ntasks, cpt=cpt)
                                               + LOOP.format(pw=PW, name=name))
    print(f'{name}: {len(runs)} runs')


cell, labels, frac = parse_final(SRC)
assert len(labels) == 24 and sorted(set(l for l in labels if l.startswith('Cr'))) == ['Cr1', 'Cr2', 'Cr4']

# ---- elastic (identical convention to gen_checker_downstream.py)
STRAINS = {'exx': (0, 0), 'eyy': (1, 1), 'ezz': (2, 2), 'exy': (0, 1), 'exz': (0, 2), 'eyz': (1, 2)}
MAGS = {'m10': -0.01, 'm05': -0.005, 'p05': 0.005, 'p10': 0.01}
relax = '  etot_conv_thr = 1.0d-5\n  forc_conv_thr = 1.0d-4\n  nstep = 200\n'
runs = ['elastic/Cr2AlN/ref']
d = OUT / runs[0]; d.mkdir(parents=True, exist_ok=True)
(d / 'pw.in').write_text(pw_input('relax', 'Cr2AlN_ud0_ref', labels, cell, frac, KMESH, relax, ions=True))
for sname, (i, j) in STRAINS.items():
    for tag, dd in MAGS.items():
        eps = np.zeros((3, 3))
        if i == j:
            eps[i, i] = dd
        else:
            eps[i, j] = eps[j, i] = dd / 2
        ncell = cell + cell @ eps
        r = f'elastic/Cr2AlN/{sname}_{tag}'
        d = OUT / r; d.mkdir(parents=True, exist_ok=True)
        (d / 'pw.in').write_text(pw_input('relax', f'Cr2AlN_ud0_{sname}_{tag}', labels, ncell, frac, KMESH, relax,
                                          ions=True))
        runs.append(r)
job('ud0el_a', runs[0::2]); job('ud0el_b', runs[1::2])

# ---- electronic
d = OUT / 'electronic' / 'Cr2AlN'; d.mkdir(parents=True, exist_ok=True)
(d / 'scf.in').write_text(pw_input('scf', 'Cr2AlN_ud0', labels, cell, frac, KMESH))
(d / 'nscf.in').write_text(pw_input('nscf', 'Cr2AlN_ud0', labels, cell, frac, (14, 14, 4),
                                    extra_system='  nosym = .true.\n',
                                    occupations="  occupations = 'tetrahedra_opt'"))
for exe, card, field in (('dos', 'DOS', "  fildos = 'Cr2AlN_ud0.dos'"), ('projwfc', 'PROJWFC', "  filpdos = 'Cr2AlN_ud0'")):
    (d / f'{exe}.in').write_text(f"&{card}\n  prefix = 'Cr2AlN_ud0'\n  outdir = './tmp'\n{field}\n"
                                 "  emin = -20.0\n  emax = 25.0\n  deltae = 0.01\n/\n")
elec = GPU_HEAD.format(name='ud0elec', ntasks=8, cpt=1).replace('#SBATCH --cpus-per-task=1\n', '#SBATCH --cpus-per-task=1\n') + f"""cd "$BASE/electronic/Cr2AlN"
grep -q "JOB DONE" scf.out 2>/dev/null || {PW} -inp scf.in > scf.out
grep -q "JOB DONE" nscf.out 2>/dev/null || {PW} -inp nscf.in > nscf.out
# dos.x / projwfc.x are only in the CPU build: leave the HPC-X Open MPI environment and switch modules
hpcx_unload 2>/dev/null; unset OPAL_PREFIX PMIX_INSTALL_PREFIX OMPI_MCA_pml OMPI_MCA_btl
module purge; module load qe/7.5-cpu; export OMP_NUM_THREADS=1
ulimit -s unlimited   # projwfc.x segfaulted (forrtl 174) in partialdos with the default stack, job 148701
srun --input=none --mpi=pmix -n 8 --cpus-per-task=1 dos.x -inp dos.in > dos.out
srun --input=none --mpi=pmix -n 8 --cpus-per-task=1 projwfc.x -inp projwfc.in > projwfc.out
echo "$(date) scf $(grep -c 'JOB DONE' scf.out) nscf $(grep -c 'JOB DONE' nscf.out) dos $(grep -c 'JOB DONE' dos.out) projwfc $(grep -c 'JOB DONE' projwfc.out)"
"""
# 4 h limit instead of 1 day: lets Slurm backfill this short chain into an idle GPU that a multi-GPU job is
# reserving (2026-12-01: 148701 waited behind another user's 3-GPU jobs until its limit was lowered)
elec = elec.replace('#SBATCH --time=1-00:00:00', '#SBATCH --time=04:00:00')
(OUT / 'job_ud0elec_gpu.slurm').write_text(elec)
print('ud0elec: scf + nscf (GPU) + dos + projwfc (CPU module)')

# ---- phonons
MOM = {'Cr1': 1.0, 'Cr2': -1.0, 'Cr4': 0.0}
symbols = [element(l) for l in labels]
magmoms = [MOM.get(l, 0.0) for l in labels]
ucell = PhonopyAtoms(symbols=symbols, cell=cell, scaled_positions=frac, magnetic_moments=magmoms)
ph = Phonopy(ucell, supercell_matrix=np.diag([2, 2, 1]), primitive_matrix='P')
print('magnetic space group (phonopy):', ph.symmetry.get_international_table())
ph.generate_displacements(distance=0.01)
scs = ph.supercells_with_displacements
sc_moms = ph.supercell.magnetic_moments
print(f'phonons: {len(scs)} displacements of a {len(scs[0])}-atom supercell')
PH = OUT / 'phonon' / 'Cr2AlN'
PH.mkdir(parents=True, exist_ok=True)
lab_of = {1.0: 'Cr1', -1.0: 'Cr2', 0.0: 'Cr4'}
ph_runs = []
for i, sc in enumerate(scs, 1):
    lab = [lab_of[float(m)] if s == 'Cr' else s for s, m in zip(sc.symbols, sc_moms)]
    name = f'disp-{i:03d}'
    dd = PH / name; dd.mkdir(exist_ok=True)
    txt = pw_input('scf', f'Cr2AlN_ud0_{name}', lab, sc.cell, sc.scaled_positions, (4, 4, 2),
                   extra_control="  disk_io = 'none'\n")
    (dd / 'pw.in').write_text(txt.replace("  tstress = .true.\n", ''))
    ph_runs.append(f'phonon/Cr2AlN/{name}')
ph.save(PH / 'phonopy_disp.yaml', settings={'force_sets': False})
nb = max(1, int(np.ceil(len(ph_runs) / 12)))           # <= ~12 displacements (~3-4 h) per job
for b in range(nb):
    job(f'ud0ph_{b}', ph_runs[b::nb])
