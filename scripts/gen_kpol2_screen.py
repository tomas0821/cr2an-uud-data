#!/usr/bin/env python3
"""Polarized-node screen, second attempt (2026-12-01 ~18:00).

The first attempt (gen_kpol_screen.py: pol_anti / pol_para, Cr4 seeded +-0.2 on the hexagonal ud0 geometry)
collapsed straight back to ud0 in Cr2AlN (Cr4 moments -> 0.01, same energy). But the Cr2AlN elastic run exx_m05
(-0.5 % exx strain) reached a polarized compensated state ~12 meV/f.u. below unstrained ud0. Seeds here copy that
converged moment pattern site by site (atom order is the same in every sqrt3 deck), at m/7 of the valence (2x the
final moments), so the SCF starts inside its basin:
    atoms 1,4 +1.13   2,3 -1.13   (former zero sites, antiparallel across N)
    9,12 +1.16   10,11 +1.65   17,20 -1.65   18,19 -1.16
Runs (vc-relax, cell 'all', k 7x7x2, otherwise production settings):
    Cr2AlN/polS   start = the exx_m05 strained cell + its relaxed positions   (does the state survive at zero stress?)
    Cr2AlN/polH   start = relaxed hexagonal ud0 geometry                       (is it reachable without strain?)
    Cr2GaN/polS   start = relaxed Cr2GaN ud0 geometry with the same -0.5 % exx strain applied
    Cr2GaN/polH   start = relaxed hexagonal Cr2GaN ud0 geometry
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
# site moments of exx_m05 (muB), 1-based atom index -> species label and seed (m / 7)
PATTERN = {1: 1.13, 4: 1.13, 2: -1.13, 3: -1.13, 9: 1.16, 12: 1.16, 10: 1.65, 11: 1.65,
           17: -1.65, 20: -1.65, 18: -1.16, 19: -1.16}
SPEC = {1.13: 'CrA', -1.13: 'CrB', 1.16: 'CrC', 1.65: 'CrD', -1.65: 'CrE', -1.16: 'CrF'}


def read_cell_in(pw_in):
    m = re.search(r'CELL_PARAMETERS angstrom\n((?:.*\n){3})', Path(pw_in).read_text())
    return np.array([[float(x) for x in l.split()] for l in m.group(1).strip().splitlines()])


def final_block(pw_out):
    text = Path(pw_out).read_text(errors='ignore')
    assert 'JOB DONE' in text
    blk = text.split('Begin final coordinates')[-1].split('End final coordinates')[0]
    cell = None
    m = re.search(r'CELL_PARAMETERS \((angstrom|alat=\s*([\d.]+))\)\n((?:.*\n){3})', blk)
    if m:
        scale = 1.0 if m.group(1) == 'angstrom' else float(m.group(2)) * BOHR
        cell = np.array([[float(x) for x in l.split()] for l in m.group(3).strip().splitlines()]) * scale
    m = re.search(r'ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)', blk)
    rows = [r.split() for r in m.group(1).strip().splitlines()]
    return cell, [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


def relabel(labels):
    out = []
    for i, l in enumerate(labels, 1):
        if l.startswith('Cr'):
            assert i in PATTERN, (i, l)
            out.append(SPEC[PATTERN[i]])
        else:
            out.append(l)
    return out


def vc_relax(prefix, labels, cell, frac):
    species = list(dict.fromkeys(labels))
    el = lambda s: 'Cr' if s.startswith('Cr') else s
    seed = {v: round(k / 7, 3) for k, v in SPEC.items()}
    mag = [f'  starting_magnetization({i}) = {seed[s]}' for i, s in enumerate(species, 1) if s in seed]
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


JOB = (KP / 'job_kpol_Cr2AlN_gpu.slurm').read_text()      # same GPU recipe as the first screen
EXX = np.zeros((3, 3)); EXX[0, 0] = -0.005

runs = {'Cr2AlN': [], 'Cr2GaN': []}
# Cr2AlN polS: strained cell from the exx_m05 input, relaxed positions from its output
src = CALC / '10_ud0' / 'elastic' / 'Cr2AlN' / 'exx_m05'
_, lab, frac = final_block(src / 'pw.out')
starts = {('Cr2AlN', 'polS'): (read_cell_in(src / 'pw.in'), lab, frac)}
for comp in ('Cr2AlN', 'Cr2GaN'):
    cell, lab, frac = final_block(KP / comp / 'ud0_r0' / 'pw.out')
    starts[(comp, 'polH')] = (cell, lab, frac)
    if comp == 'Cr2GaN':
        starts[(comp, 'polS')] = (cell + cell @ EXX, lab, frac)
for (comp, name), (cell, lab, frac) in sorted(starts.items()):
    d = KP / comp / name
    d.mkdir(parents=True, exist_ok=True)
    (d / 'pw.in').write_text(vc_relax(f'{comp}_{name}', relabel(lab), cell, frac))
    runs[comp].append(f'{comp}/{name}')
for comp, lst in runs.items():
    lst.sort(key=lambda r: 0 if r.endswith('polS') else 1)            # strained start first
    jname = f'kpol2_{comp}'
    (KP / f'runs_{jname}.txt').write_text('\n'.join(lst) + '\n')
    (KP / f'job_{jname}_gpu.slurm').write_text(
        JOB.replace('kpol_Cr2AlN', jname).replace('#SBATCH --time=06:00:00', '#SBATCH --time=03:00:00'))
    print(jname, lst)
