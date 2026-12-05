#!/usr/bin/env python3
"""Polarized-node K-point screen (2026-12-01, evening).

The Cr2AlN ud0 elastic runs showed that ud0 (one Cr sublattice exactly non-magnetic) is not a minimum once the
3-fold symmetry is broken: in the -0.5 % exx cell the "zero" sites took +-1.13 muB (antiparallel across N within
each slab), the other moments split 1.16 / 1.65, M stayed 0, and the energy ended ~12 meV/f.u. below unstrained
ud0. QE could not reach this from the ud0 seed because all Cr4 sites were one species seeded at 0.

Here: unstrained vc-relax in the sqrt3 x sqrt3 cell, starting from the relaxed ud0 geometry of each compound,
with the Cr4 sites split into two species seeded +-0.2:
    pol_anti   Cr4 + for z < 0.5, - for z > 0.5  -> antiparallel across N within each slab (what exx_m05 found)
    pol_para   Cr4 + in slab A (z ~ 0.086, 0.914), - in slab B (z ~ 0.414, 0.586) -> parallel across N
Cr1 / Cr2 keep +-0.4. Settings identical to 08_gs_closure/kpoint (PBE PAW 70/560, MV 0.015, k 7x7x2, cell 'all').
Output: calculations/08_gs_closure/kpoint/<comp>/pol_{anti,para}; GPU jobs (6 h limit, so they can backfill).
"""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
KP = CALC / '08_gs_closure' / 'kpoint'
BOHR = 0.529177210903
PSEUDO = {'Cr': ('51.996', 'Cr.pbe-spn-kjpaw_psl.1.0.0.UPF'), 'Al': ('26.982', 'Al.pbe-n-kjpaw_psl.1.0.0.UPF'),
          'Ga': ('69.723', 'Ga.pbe-dn-kjpaw_psl.1.0.0.UPF'), 'N': ('14.007', 'N.pbe-n-kjpaw_psl.1.0.0.UPF')}
MAG = {'Cr1': 0.4, 'Cr2': -0.4, 'Cr5': 0.2, 'Cr6': -0.2}      # Cr5 / Cr6 = the split former Cr4 sites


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


def vc_relax(prefix, labels, cell, frac):
    species = list(dict.fromkeys(labels))
    el = lambda s: 'Cr' if s.startswith('Cr') else s
    mag = [f'  starting_magnetization({i}) = {MAG[s]}' for i, s in enumerate(species, 1) if s in MAG]
    spec = '\n'.join(f'  {s}  {PSEUDO[el(s)][0]}  {PSEUDO[el(s)][1]}' for s in species)
    cell_s = '\n'.join('  %.10f %.10f %.10f' % tuple(v) for v in cell)
    pos_s = '\n'.join('  %s  %.10f %.10f %.10f' % (s, *f) for s, f in zip(labels, frac))
    return f"""&CONTROL
  calculation = 'vc-relax'
  prefix = '{prefix}'
  pseudo_dir = '/home/tomas.rojas_s/pseudo'
  outdir = './tmp'
  etot_conv_thr = 1.0d-5
  forc_conv_thr = 1.0d-4
  nstep = 200
/
&SYSTEM
  ibrav = 0
  nat = {len(labels)}
  ntyp = {len(species)}
  ecutwfc = 70.0
  ecutrho = 560.0
  occupations = 'smearing'
  smearing = 'marzari-vanderbilt'
  degauss = 0.015
  nspin = 2
{chr(10).join(mag)}
/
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
  7 7 2 0 0 0
"""


GPU_JOB = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%j.out
module purge
module load qe/7.5-gpu
source /opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/hpcx-init-ompi.sh && hpcx_load
export PMIX_INSTALL_PREFIX=$OPAL_PREFIX OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,smcuda
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
BASE="$SLURM_SUBMIT_DIR"
echo "$(date) host $(hostname)"; nvidia-smi -L
while read -r RUN; do
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    [ -f pw.out ] && grep -q "JOB DONE" pw.out && continue
    srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp pw.in > pw.out
    echo "$(date) $RUN: $(grep -m1 'GPU acceleration' pw.out) | $(grep -c 'JOB DONE' pw.out) done"
done < "$BASE/runs_{name}.txt"
"""

for comp in ('Cr2AlN', 'Cr2GaN'):
    cell, labels, frac = parse_final(KP / comp / 'ud0_r0' / 'pw.out')
    z = frac[:, 2] % 1.0
    runs = []
    for variant, rule in (('pol_anti', lambda zz: zz < 0.5),
                          ('pol_para', lambda zz: zz < 0.25 or zz > 0.75)):
        lab = [('Cr5' if rule(zz) else 'Cr6') if l == 'Cr4' else l for l, zz in zip(labels, z)]
        assert lab.count('Cr5') == lab.count('Cr6') == 2, (comp, variant, lab)
        d = KP / comp / variant
        d.mkdir(parents=True, exist_ok=True)
        (d / 'pw.in').write_text(vc_relax(f'{comp}_{variant}', lab, cell, frac))
        runs.append(f'{comp}/{variant}')
    name = f'kpol_{comp}'
    (KP / f'runs_{name}.txt').write_text('\n'.join(runs) + '\n')
    (KP / f'job_{name}_gpu.slurm').write_text(GPU_JOB.format(name=name))
    print(name, runs)
