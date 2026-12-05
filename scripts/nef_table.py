#!/usr/bin/env python3
"""N(E_F) per spin per f.u. for every magnetic state with a DOS run (plan v3 §4.4 table), 2026-12-02.

Usage: ~/.venvs/ia-libro/bin/python scripts/nef_table.py   -> table; writes calculations/11_kpol/nef_table.csv

All DOS are dos.x on tetrahedron nscf runs (U = 0, 70/560 Ry). E_F is the one in the .dos header (dos.x, 3 decimals);
nscf.out's 4-decimal value is used when present. Because the DOS is steep near E_F in some states (Cr2AlN K-AF has
a dip ~0.1 eV below E_F), the table also gives the mean over E_F +- 25 meV and +- 50 meV as a sensitivity check.
A DOS whose nscf.out lacks JOB DONE, or whose dos.x log reports Gaussian broadening instead of the tetrahedron
method, is excluded: in both cases dos.x ran on smeared data (SCF mesh, or a later 'bands' run's XML).
States: AFM-ip (July, 05_electronic, *_wide.dos after the BL-1 window fix), in-AFM1 (07_checker), ud0 (10_ud0;
Cr2AlN only, the Cr2GaN ud0 DOS was cancelled), K-AF (11_kpol).
"""
import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
STATES = [('AFM-ip (July)', '05_electronic', '_wide'), ('in-AFM1', '07_checker/electronic', '_ck'),
          ('ud0', '10_ud0/electronic', '_ud0'), ('K-AF', '11_kpol/electronic', '_kpol')]


def nat(d):
    return int(re.search(r'nat\s*=\s*(\d+)', (d / 'nscf.in').read_text()).group(1))


rows = []
print(f'{"compound":8s} {"state":14s} {"f.u.":>4s} {"E_F eV":>8s} {"N up":>6s} {"N dn":>6s} {"N/spin":>7s} '
      f'{"+-25meV":>8s} {"+-50meV":>8s}')
for comp in ('Cr2AlN', 'Cr2GaN'):
    for label, sub, suf in STATES:
        d = CALC / sub / comp
        f = d / f'{comp}{suf}.dos'
        if not f.is_file():
            continue
        nfu = nat(d) / 4
        nout = d / 'nscf.out'
        dos_logs = ' '.join(x.read_text(errors='ignore') for x in d.glob('dos*.out'))
        smeared = 'Gaussian broadening' in dos_logs and 'tetrahedron' not in dos_logs.lower()
        if smeared:
            # dos.x took a smeared XML (here: a later 'bands' run overwrote the tetrahedron nscf data, 05_electronic)
            print(f'{comp:8s} {label:14s} EXCLUDED: dos.x used Gaussian broadening, not the tetrahedron nscf')
            rows.append({'compound': comp, 'state': label, 'nfu': nfu, 'E_F_eV': '', 'N_up': '', 'N_dn': '',
                         'N_per_spin_fu': 'invalid (smeared DOS)', 'N_avg_25meV': '', 'N_avg_50meV': ''})
            continue
        if not (nout.is_file() and 'JOB DONE' in nout.read_text(errors='ignore')):
            # a failed nscf leaves the SCF-mesh, smeared XML behind and dos.x still runs on it (Cr2GaN in-AFM1,
            # 07_checker, Aug 2026: 'too many bands are not converged'); such a DOS is not comparable -> excluded
            print(f'{comp:8s} {label:14s} EXCLUDED: nscf.out has no JOB DONE (dos.x ran on the SCF data)')
            rows.append({'compound': comp, 'state': label, 'nfu': nfu, 'E_F_eV': '', 'N_up': '', 'N_dn': '',
                         'N_per_spin_fu': 'invalid (nscf failed)', 'N_avg_25meV': '', 'N_avg_50meV': ''})
            continue
        ef = float(re.search(r'EFermi\s*=\s*([-\d.]+)', f.open().readline()).group(1))
        out = d / 'nscf.out'
        if out.is_file():
            m = re.findall(r'the Fermi energy is\s+([-\d.]+) ev', out.read_text(errors='ignore'))
            ef = float(m[-1]) if m else ef
        a = np.loadtxt(f, comments='#')
        E, up, dn = a[:, 0] - ef, a[:, 1] / nfu, a[:, 2] / nfu
        assert E[0] < -1 and E[-1] > 1, f
        n_up, n_dn = np.interp(0, E, up), np.interp(0, E, dn)
        avg = {w: ((up + dn) / 2)[np.abs(E) <= w].mean() for w in (0.025, 0.05)}
        print(f'{comp:8s} {label:14s} {nfu:4.0f} {ef:8.4f} {n_up:6.3f} {n_dn:6.3f} {(n_up + n_dn) / 2:7.3f} '
              f'{avg[0.025]:8.3f} {avg[0.05]:8.3f}')
        rows.append({'compound': comp, 'state': label, 'nfu': nfu, 'E_F_eV': ef, 'N_up': round(n_up, 3),
                     'N_dn': round(n_dn, 3), 'N_per_spin_fu': round((n_up + n_dn) / 2, 3),
                     'N_avg_25meV': round(avg[0.025], 3), 'N_avg_50meV': round(avg[0.05], 3)})
dest = CALC / '11_kpol' / 'nef_table.csv'
with open(dest, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f'\nwritten {dest.relative_to(ROOT)}')
