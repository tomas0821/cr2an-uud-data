#!/usr/bin/env python3
"""Elastic (Anderson) Debye temperatures from the saved effective elastic tensors (plan v3 §4.3), 2026-12-02.

Usage: ~/.venvs/ia-libro/bin/python scripts/debye_elastic.py   -> table; writes calculations/11_kpol/debye_elastic.csv

For each magnetic state, VRH B and G come from the full 6x6 tensor (same formulas as elastic_analysis.py) and the
density from the reference cell of that elastic set (<set>/<comp>/ref/pw.in, the relaxed equilibrium the strains
were applied to). Then
    v_t = sqrt(G/rho), v_l = sqrt((B + 4G/3)/rho), v_m = [(2/v_t^3 + 1/v_l^3)/3]^(-1/3)
    Theta_D = (h/k_B) * (3 / (4 pi Omega_at))^(1/3) * v_m,   Omega_at = V_cell / N_atoms
The July AFM-ip row must reproduce the published 662 K / 547 K (notebook, Step 5, 2026-07-07).
"""
import csv
from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
H, KB, AMU = 6.62607015e-34, 1.380649e-23, 1.66053906660e-27
SETS = [('AFM-ip (July)', '03_elastic'), ('in-AFM1', '07_checker/elastic'), ('K-AF', '11_kpol/elastic')]


def vrh(C):
    S = np.linalg.inv(C)
    bv = (C[0, 0] + C[1, 1] + C[2, 2] + 2 * (C[0, 1] + C[0, 2] + C[1, 2])) / 9
    gv = (C[0, 0] + C[1, 1] + C[2, 2] - (C[0, 1] + C[0, 2] + C[1, 2]) + 3 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15
    br = 1 / (S[0, 0] + S[1, 1] + S[2, 2] + 2 * (S[0, 1] + S[0, 2] + S[1, 2]))
    gr = 15 / (4 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4 * (S[0, 1] + S[0, 2] + S[1, 2]) + 3 * (S[3, 3] + S[4, 4] + S[5, 5]))
    return (bv + br) / 2, (gv + gr) / 2


rows = []
print(f'{"compound":8s} {"state":14s} {"rho g/cm3":>9s} {"B":>5s} {"G":>5s} {"v_l":>6s} {"v_t":>6s} {"v_m":>6s} {"Theta_D K":>9s}')
for comp in ('Cr2AlN', 'Cr2GaN'):
    for label, sub in SETS:
        C = np.loadtxt(CALC / sub / f'C_{comp}.txt')
        B, G = vrh(C)
        at = read(CALC / sub / comp / 'ref' / 'pw.in', format='espresso-in')
        vol = at.get_volume() * 1e-30                         # m^3
        rho = at.get_masses().sum() * AMU / vol               # kg/m^3
        vt, vl = np.sqrt(G * 1e9 / rho), np.sqrt((B + 4 * G / 3) * 1e9 / rho)
        vm = ((2 / vt ** 3 + 1 / vl ** 3) / 3) ** (-1 / 3)
        theta = H / KB * (3 / (4 * np.pi * vol / len(at))) ** (1 / 3) * vm
        print(f'{comp:8s} {label:14s} {rho / 1000:9.3f} {B:5.0f} {G:5.0f} {vl:6.0f} {vt:6.0f} {vm:6.0f} {theta:9.0f}')
        rows.append({'compound': comp, 'state': label, 'rho_g_cm3': round(rho / 1000, 4), 'B_GPa': round(B, 1),
                     'G_GPa': round(G, 1), 'BG': round(B / G, 3), 'v_l_m_s': round(vl), 'v_t_m_s': round(vt), 'v_m_m_s': round(vm),
                     'Theta_D_K': round(theta, 1), 'natoms': len(at)})
dest = CALC / '11_kpol' / 'debye_elastic.csv'
with open(dest, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f'\nwritten {dest.relative_to(ROOT)}')
