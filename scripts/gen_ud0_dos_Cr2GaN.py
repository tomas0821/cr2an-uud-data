#!/usr/bin/env python3
"""DOS of the Cr2GaN compensated K-point state "ud0" (degenerate with in-AFM1 within ~0-3 meV/f.u., Gate A,
2026-12-01), for comparison with the in-AFM1 DOS (07_checker/electronic/Cr2GaN).

Same chain and settings as the Cr2AlN ud0 DOS (gen_ud0_downstream.py): scf 7x7x2 -> nscf 14x14x4 tetrahedra_opt,
nosym -> dos.x / projwfc.x (-20..25 eV) through the qe/7.5-cpu module on the GPU node.
Source: calculations/08_gs_closure/kpoint/Cr2GaN/ud0_r0 (relaxed). Output: calculations/10_ud0/electronic/Cr2GaN.
"""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
SRC = CALC / '08_gs_closure' / 'kpoint' / 'Cr2GaN' / 'ud0_r0' / 'pw.out'
OUT = CALC / '10_ud0'
BOHR = 0.529177210903
PSEUDO = {'Cr': ('51.996', 'Cr.pbe-spn-kjpaw_psl.1.0.0.UPF'), 'Ga': ('69.723', 'Ga.pbe-dn-kjpaw_psl.1.0.0.UPF'),
          'N': ('14.007', 'N.pbe-n-kjpaw_psl.1.0.0.UPF')}
MAG = {'Cr1': 0.4, 'Cr2': -0.4, 'Cr4': 0.0}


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


def pw_input(calc, labels, cell, frac, kmesh, extra_system='',
             occupations="  occupations = 'smearing'\n  smearing = 'marzari-vanderbilt'\n  degauss = 0.015"):
    species = list(dict.fromkeys(labels))
    el = lambda s: 'Cr' if s.startswith('Cr') else s
    mag = [f'  starting_magnetization({i}) = {MAG[s]}' for i, s in enumerate(species, 1) if s in MAG]
    spec = '\n'.join(f'  {s}  {PSEUDO[el(s)][0]}  {PSEUDO[el(s)][1]}' for s in species)
    cell_s = '\n'.join('  %.10f %.10f %.10f' % tuple(v) for v in cell)
    pos_s = '\n'.join('  %s  %.10f %.10f %.10f' % (s, *f) for s, f in zip(labels, frac))
    return f"""&CONTROL
  calculation = '{calc}'
  prefix = 'Cr2GaN_ud0'
  pseudo_dir = '/home/tomas.rojas_s/pseudo'
  outdir = './tmp'
/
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
ATOMIC_SPECIES
{spec}
CELL_PARAMETERS angstrom
{cell_s}
ATOMIC_POSITIONS crystal
{pos_s}
K_POINTS automatic
  {kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0
"""


cell, labels, frac = parse_final(SRC)
assert len(labels) == 24 and sorted(set(l for l in labels if l.startswith('Cr'))) == ['Cr1', 'Cr2', 'Cr4']
d = OUT / 'electronic' / 'Cr2GaN'
d.mkdir(parents=True, exist_ok=True)
(d / 'scf.in').write_text(pw_input('scf', labels, cell, frac, (7, 7, 2)))
(d / 'nscf.in').write_text(pw_input('nscf', labels, cell, frac, (14, 14, 4), extra_system='  nosym = .true.\n',
                                    occupations="  occupations = 'tetrahedra_opt'"))
for exe, card, field in (('dos', 'DOS', "  fildos = 'Cr2GaN_ud0.dos'"), ('projwfc', 'PROJWFC', "  filpdos = 'Cr2GaN_ud0'")):
    (d / f'{exe}.in').write_text(f"&{card}\n  prefix = 'Cr2GaN_ud0'\n  outdir = './tmp'\n{field}\n"
                                 "  emin = -20.0\n  emax = 25.0\n  deltae = 0.01\n/\n")
# job script: the Cr2AlN ud0 electronic job with the compound swapped
job = (OUT / 'job_ud0elec_gpu.slurm').read_text()
job = job.replace('--job-name=ud0elec', '--job-name=ud0elec_Ga').replace('electronic/Cr2AlN', 'electronic/Cr2GaN')
assert 'electronic/Cr2GaN' in job
(OUT / 'job_ud0elec_Ga_gpu.slurm').write_text(job)
print('wrote', d, 'and job_ud0elec_Ga_gpu.slurm')
