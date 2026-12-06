#!/usr/bin/env python3
"""Reserve runs of 2026-12-05 (calculations/12_reserve, job IDs in submitted_2026-12-05.txt): numbers for the paper.

  1. k-test of the Cr2AlN uud - ud0 margin at sigma = 0.005 Ry: 14x14x3 (09_gate_checks) vs 18x18x4 (12_reserve/dense_k).
  2. U_eff = 1.5 eV: uud relaxed from kfaf; uud - in-AFM1 from fixed-geometry single points on dense matched meshes
     (14x14x3 / 12x12x3, sigma = 0.015 Ry), compared with the same quantity at U = 0 (09_gate_checks *_s15).
     in-AFM1 geometry: the August U = 1.5 vc-relax (06_referee/verify/*/checker_u15).
  3. Cr2GaN hexagonal start (08_gs_closure/kpoint/Cr2GaN/polH, stopped after 7 BFGS steps) vs ud0_r0 and polS.

Writes calculations/12_reserve/reserve_results.csv and prints a summary.
"""
import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / 'calculations'
RY = 13605.693122994               # meV
BOHR = 0.529177210903


def parse(path):
    t = Path(path).read_text(errors='ignore')
    nat = int(re.search(r'number of atoms/cell\s*=\s*(\d+)', t).group(1))
    es = re.findall(r'^!\s+total energy\s+=\s+([-\d.]+) Ry', t, re.M)
    blocks = re.findall(r'Magnetic moment per site.*?\n((?:\s+atom\s+\d+.*\n)+)', t)
    mom = np.array([float(re.search(r'magn=\s*([-\d.]+)', l).group(1)) for l in blocks[-1].strip().splitlines()])
    vols = re.findall(r'(?:new )?unit-cell volume\s*=\s*([\d.]+) \(?a\.u\.\)?\^3', t)
    return dict(nat=nat, nfu=nat / 4, e=float(es[-1]), e_fu=float(es[-1]) / (nat / 4), mom=mom,
                vol_fu=float(vols[-1]) * BOHR ** 3 / (nat / 4), done='JOB DONE' in t, text=t)


def cr_moments(p):
    m = np.abs(p['mom'][np.abs(p['mom']) > 0.3])
    return m.max(), m.min()


def final_cell(path):
    """a_eq (hexagonal-equivalent, from the in-plane area) and c of the last final-coordinates block."""
    t = Path(path).read_text(errors='ignore')
    i = t.rfind('Begin final coordinates')
    blk = t[i:t.rfind('End final coordinates')]
    m_alat = re.search(r'CELL_PARAMETERS \(alat=\s*([\d.]+)\)', blk)
    scale = float(m_alat.group(1)) * BOHR if m_alat else 1.0          # else "(angstrom)"
    rows = re.search(r'CELL_PARAMETERS.*?\n(.*?)\n\s*\n', blk, re.S).group(1).strip().splitlines()
    cell = np.array([[float(x) for x in r.split()] for r in rows]) * scale
    area = np.linalg.norm(np.cross(cell[0], cell[1]))
    m = round(area / (np.sqrt(3) / 2 * 2.85 ** 2))            # in-plane multiplicity (3 for sqrt3, 4 for 2x2)
    return np.sqrt(2 * area / (np.sqrt(3) * m)), np.linalg.norm(cell[2]), m


rows = []
print('1. k-test, Cr2AlN uud - ud0, sigma = 0.005 Ry')
for mesh, d in (('14x14x3', C / '09_gate_checks/Cr2AlN'), ('18x18x4', C / '12_reserve/dense_k/Cr2AlN')):
    sfx = '' if mesh == '14x14x3' else '_k18'
    u, z = parse(d / f'kpolS_s05{sfx}/pw.out'), parse(d / f'kud0_s05{sfx}/pw.out')
    dd = (u['e_fu'] - z['e_fu']) * RY
    print(f'   {mesh}: {dd:+.2f} meV/f.u.')
    rows.append(('ktest', 'Cr2AlN', mesh, 'uud-ud0_s005_meV_fu', round(dd, 2)))

print('2. U_eff = 1.5 eV, uud - in-AFM1 (dense matched meshes, sigma = 0.015 Ry, fixed geometry)')
for comp in ('Cr2AlN', 'Cr2GaN'):
    g = C / '09_gate_checks' / comp
    d0 = (parse(g / 'kpolS_s15/pw.out')['e_fu'] - parse(g / 'checker_s15/pw.out')['e_fu']) * RY
    us, ia = parse(C / f'12_reserve/u15/{comp}/uud_sp/pw.out'), parse(C / f'12_reserve/u15/{comp}/inafm1_sp/pw.out')
    d15 = (us['e_fu'] - ia['e_fu']) * RY
    big15, small15 = cr_moments(us)
    big0, small0 = cr_moments(parse(C / f'08_gs_closure/kpoint/{comp}/kfaf/pw.out'))
    ia_m = np.abs(ia['mom'][np.abs(ia['mom']) > 0.3]).mean()
    a15, c15, m = final_cell(C / f'12_reserve/u15/{comp}/uud_relax/pw.out')
    a0, c0, _ = final_cell(C / f'08_gs_closure/kpoint/{comp}/kfaf/pw.out')
    v15, v0 = a15 ** 2 * np.sqrt(3) / 2 * c15 / 2, a0 ** 2 * np.sqrt(3) / 2 * c0 / 2
    print(f'   {comp}: U=0 {d0:+.1f} | U=1.5 {d15:+.1f} meV/f.u. ; uud moments U=0 {big0:.2f}/{small0:.2f}, '
          f'U=1.5 {big15:.2f}/{small15:.2f} muB (ratio {big15 / small15:.2f}); in-AFM1 |m| U=1.5 {ia_m:.2f}; '
          f'uud a_eq/c U=0 {a0:.3f}/{c0:.3f}, U=1.5 {a15:.3f}/{c15:.3f} A, V/f.u. {v0:.2f} -> {v15:.2f} '
          f'({100 * (v15 / v0 - 1):+.1f}%); net moment U=1.5 {us["mom"].sum():+.3f}')
    rows += [('U', comp, 'U0', 'uud-inAFM1_s015_meV_fu', round(d0, 1)),
             ('U', comp, 'U1.5', 'uud-inAFM1_s015_meV_fu', round(d15, 1)),
             ('U', comp, 'U0', 'uud_m_large_small_muB', f'{big0:.2f}/{small0:.2f}'),
             ('U', comp, 'U1.5', 'uud_m_large_small_muB', f'{big15:.2f}/{small15:.2f}'),
             ('U', comp, 'U1.5', 'inAFM1_m_muB', round(ia_m, 2)),
             ('U', comp, 'U0', 'uud_aeq_c_A', f'{a0:.3f}/{c0:.3f}'),
             ('U', comp, 'U1.5', 'uud_aeq_c_A', f'{a15:.3f}/{c15:.3f}'),
             ('U', comp, 'U1.5', 'uud_vol_change_pct', round(100 * (v15 / v0 - 1), 1))]

print('3. Cr2GaN hexagonal start (polH), production mesh, sigma = 0.015 Ry')
k = C / '08_gs_closure/kpoint/Cr2GaN'
ph, ud0, pols = parse(k / 'polH/pw.out'), parse(k / 'ud0_r0/pw.out'), parse(k / 'polS/pw.out')
nsteps = len(re.findall(r'^!', ph['text'], re.M))
print(f'   {nsteps} SCF steps; E - E(ud0) = {(ph["e_fu"] - ud0["e_fu"]) * RY:+.3f} meV/f.u.; '
      f'E - E(uud, polS) = {(ph["e_fu"] - pols["e_fu"]) * RY:+.1f} meV/f.u.; '
      f'|m| sum {np.abs(ph["mom"]).sum():.2f} vs ud0 {np.abs(ud0["mom"]).sum():.2f}; '
      f'Cr moments {np.round(np.sort(np.abs(ph["mom"][[i for i in range(ph["nat"]) if abs(ph["mom"][i]) > 0.01 or True]]))[-12:], 2)}')
rows += [('polH', 'Cr2GaN', 'U0', 'E-E(ud0)_meV_fu', round((ph['e_fu'] - ud0['e_fu']) * RY, 3)),
         ('polH', 'Cr2GaN', 'U0', 'E-E(uud polS)_meV_fu', round((ph['e_fu'] - pols['e_fu']) * RY, 1))]

print('4. Cr2GaN hexagonal start restarted from its last geometry and run to convergence (12_reserve/polH_restart)')
pr = parse(C / '12_reserve/polH_restart/Cr2GaN/pw.out')
assert pr['done'] and 'bfgs converged' in pr['text'], 'polH restart not converged'
big_r, small_r = cr_moments(pr)
print(f'   E - E(uud, polS) = {(pr["e_fu"] - pols["e_fu"]) * RY:+.3f} meV/f.u.; E - E(ud0) = {(pr["e_fu"] - ud0["e_fu"]) * RY:+.1f} meV/f.u.; '
      f'Cr |m| {small_r:.2f}..{big_r:.2f} muB; net {pr["mom"].sum():+.3f}')
rows += [('polH_restart', 'Cr2GaN', 'U0', 'E-E(uud polS)_meV_fu', round((pr['e_fu'] - pols['e_fu']) * RY, 3)),
         ('polH_restart', 'Cr2GaN', 'U0', 'E-E(ud0)_meV_fu', round((pr['e_fu'] - ud0['e_fu']) * RY, 1))]

with open(C / '12_reserve' / 'reserve_results.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['test', 'compound', 'setting', 'quantity', 'value'])
    w.writerows(rows)
print('wrote calculations/12_reserve/reserve_results.csv')
