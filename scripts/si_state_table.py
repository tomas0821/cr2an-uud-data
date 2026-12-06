#!/usr/bin/env python3
"""SI table "properties vs magnetic state" (plan §7 decision 2026-12-02: superseded states kept as one SI table).

Usage: ~/.venvs/ia-libro/bin/python scripts/si_state_table.py
  -> calculations/11_kpol/si_state_table.csv and .md (both compounds, U = 0)

Sources (all already harvested; nothing is recomputed except the NM Debye temperature):
  dE      meV/f.u. vs uud. in-AFM1 and ud0: dense matched meshes, 09_gate_checks, sigma = 0.005 Ry (the sigma -> 0
          ranges quoted in CLAUDE.md differ by <= 4 meV). AFM-ip: production-mesh AFM-ip - in-AFM1 (hull_kaf.csv,
          Tier-1) chained to the dense in-AFM1 - uud margin. NM (Cr2GaN): screening NM - AFM-ip (primitive / 2x1x1,
          01_magnetic_screening) chained once more -> marked approximate.
  E_hull  meV/atom, corrected reference set: uud from hull_kaf.csv, every other state = uud + dE/4 (same composition,
          same references, so this is exact given dE).
  B, G, B/G, Theta_D   debye_elastic.csv (VRH of the full tensor); Cr2GaN NM from 06_referee/ANALYSIS_2026-08-01.md
          (B 182.7, G 70.7) with the density of the NM screening cell.
  N(E_F)  nef_table.csv, states/eV per spin per f.u.
  |m_Cr|  structures/relaxed_U0/structure_table.csv
  phonons notebook (12x12x6 mesh minima unless stated): AFM-ip 2026-07-06/07, in-AFM1 2026-12-01 Gate B,
          uud 2026-12-02 Gate B; ud0 phonons were stopped at 12/21 displacements when ud0 was superseded.
"""
import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
RY = 13.605693123
H, KB, AMU = 6.62607015e-34, 1.380649e-23, 1.66053906660e-27
MASS = {'Cr2AlN': 2 * 51.9961 + 26.9815 + 14.0067, 'Cr2GaN': 2 * 51.9961 + 69.723 + 14.0067}
PHON = {
    ('Cr2AlN', 'AFM-ip'): 'stable (min +0.77 THz)',
    ('Cr2GaN', 'AFM-ip'): 'UNSTABLE: Γ soft mode −6.65 THz (N off-centering)',
    ('Cr2AlN', 'in-AFM1'): 'stable (min +0.43 THz)',
    ('Cr2GaN', 'in-AFM1'): 'stable (min +0.34 THz)',
    ('Cr2AlN', 'ud0'): 'not computed',
    ('Cr2GaN', 'ud0'): 'not computed',
    ('Cr2AlN', 'uud'): 'stable (min +0.57 THz; random-q +0.37)',
    ('Cr2GaN', 'uud'): 'stable (min +0.42 THz; random-q +0.27)',
    ('Cr2GaN', 'NM'): 'stable at Γ, M, A (DFPT)',  # 06_referee/nm_phonon
}


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def e_fu(run):
    t = (run / 'pw.out').read_text(errors='ignore')
    es = re.findall(r'^!\s+total energy\s+=\s+([-\d.]+) Ry', t, re.M)
    nat = int(re.search(r'number of atoms/cell\s*=\s*(\d+)', t).group(1))
    assert es and 'JOB DONE' in t, run
    return float(es[-1]) * RY * 1000 / (nat / 4)


def debye(B, G, vfu, comp):
    rho = MASS[comp] * AMU / (vfu * 1e-30)
    vt, vl = np.sqrt(G * 1e9 / rho), np.sqrt((B + 4 * G / 3) * 1e9 / rho)
    vm = ((2 / vt ** 3 + 1 / vl ** 3) / 3) ** (-1 / 3)
    return H / KB * (3 / (4 * np.pi * vfu * 1e-30 / 4)) ** (1 / 3) * vm


hull = {(r['compound'], r['state']): r for r in read_csv(CALC / '11_kpol' / 'hull_kaf.csv')}
deb = {(r['compound'], r['state']): r for r in read_csv(CALC / '11_kpol' / 'debye_elastic.csv')}
nef = {(r['compound'], r['state']): r for r in read_csv(CALC / '11_kpol' / 'nef_table.csv')}
st = {(r['compound'], r['state']): r for r in read_csv(ROOT / 'structures' / 'relaxed_U0' / 'structure_table.csv')}
scr = {(r['group'], r['config']): r for r in read_csv(CALC / '01_magnetic_screening' / 'screening_results.csv')}

rows = []
for comp in ('Cr2AlN', 'Cr2GaN'):
    g = CALC / '09_gate_checks' / comp
    u = e_fu(g / 'kpolS_s05')
    d_inafm1 = e_fu(g / 'checker_s05') - u
    d_ud0 = e_fu(g / 'kud0_s05') - u
    d_afmip = float(hull[(comp, 'AFM-ip')]['dE_vs_inAFM1_meV_fu']) + d_inafm1
    h_uud = float(hull[(comp, 'K-AF')]['Ehull_corrected_meV_atom'])
    states = [('AFM-ip', 'in-AFM2', d_afmip, 'AFM-ip (July)', 'AFM-ip (July)', 'in-AFM2', 'chained'),
              ('in-AFM1', 'in-AFM1', d_inafm1, 'in-AFM1', 'in-AFM1', 'in-AFM1', 'dense'),
              ('ud0', 'ud0', d_ud0, None, 'ud0', 'ud0', 'dense'),
              ('uud', 'uud', 0.0, 'K-AF', 'K-AF', 'uud', 'ref')]
    if comp == 'Cr2GaN':
        nm_vs_afmip = (float(scr[('Cr2GaN_u0', 'nm')]['E_Ry_per_fu']) - float(scr[('Cr2GaN_u0', 'afmip')]['E_Ry_per_fu'])) * RY * 1000
        states.insert(0, ('NM', 'NM', d_afmip + nm_vs_afmip, None, None, 'NM', 'chained twice'))
    for key, label, dE, dkey, nkey, skey, how in states:
        # hull: production-mesh value (same as main Table 3) where the state has one, else uud + dE/4 (chained)
        hk = {'AFM-ip': 'AFM-ip', 'in-AFM1': 'in-AFM1', 'uud': 'K-AF'}.get(key)
        eh = float(hull[(comp, hk)]['Ehull_corrected_meV_atom']) if hk else h_uud + dE / 4
        r = {'compound': comp, 'state': label, 'dE_meV_fu': round(dE, 1), 'dE_source': how,
             'Ehull_meV_atom': round(eh, 1)}
        if dkey and (comp, dkey) in deb:
            b = deb[(comp, dkey)]
            B, G = float(b['B_GPa']), float(b['G_GPa'])
            r.update(B_GPa=round(B), G_GPa=round(G), BG=f"{float(b['BG']):.3f}", Theta_D_K=int(float(b['Theta_D_K']) + 0.5))  # half-up: 536.5 (536.52) -> 537
        elif key == 'NM':
            B, G = 182.7, 70.7
            vfu = float(st[(comp, 'NM')]['V_fu_A3'])
            r.update(B_GPa=round(B), G_GPa=round(G), BG=f'{B / G:.3f}', Theta_D_K=round(debye(B, G, vfu, comp)))
        else:
            r.update(B_GPa='—', G_GPa='—', BG='—', Theta_D_K='—')
        r['NEF_per_spin_fu'] = nef[(comp, nkey)]['N_per_spin_fu'] if nkey and (comp, nkey) in nef else '—'
        r['abs_m_Cr_uB'] = st[(comp, skey)]['abs_m_Cr_uB'] if (comp, skey) in st else '—'
        r['phonons'] = PHON.get((comp, key), '—')
        rows.append(r)

dest = CALC / '11_kpol' / 'si_state_table.csv'
with open(dest, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
hdr = ['compound', 'state', 'dE_meV_fu', 'Ehull_meV_atom', 'abs_m_Cr_uB', 'B_GPa', 'G_GPa', 'BG', 'Theta_D_K',
       'NEF_per_spin_fu', 'phonons']
names = ['Compound', 'State', 'ΔE (meV/f.u.)', 'E_hull (meV/atom)', '|m_Cr| (μB)', 'B (GPa)', 'G (GPa)', 'B/G',
         'Θ_D (K)', 'N(E_F)', 'Phonons']
md = ['| ' + ' | '.join(names) + ' |', '|' + '---|' * len(names)]
for r in rows:
    cells = [str(r[h]) for h in hdr]
    if r['dE_source'].startswith('chained'):
        cells[2] = f"≈ {cells[2]}" if 'twice' in r['dE_source'] else f"{cells[2]}*"
    md.append('| ' + ' | '.join(cells) + ' |')
md += ['', 'ΔE vs uud: dense matched meshes at σ = 0.005 Ry (09_gate_checks); * = production-mesh AFM-ip − in-AFM1 '
       'chained to the dense in-AFM1 − uud margin; ≈ = additionally chained through the primitive-cell screening. '
       'E_hull: production-mesh energies (as main Table 3) for in-AFM2, in-AFM1 and uud; uud value + ΔE/4 for ud0 and NM. B/G to three decimals because 1.565 and 1.915 sit on a rounding boundary at the 0.01 GPa precision of the saved tensors. N(E_F) in states/eV per spin per f.u. All U = 0.']
(CALC / '11_kpol' / 'si_state_table.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md))
print(f'\nwritten {dest.relative_to(ROOT)} and .md')
