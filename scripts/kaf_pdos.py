#!/usr/bin/env python3
"""uud (K-AF) PDOS breakdown + DOS comparison with the superseded states (plan v3 C8), 2026-12-02.

Usage: ~/.venvs/ia-libro/bin/python scripts/kaf_pdos.py <Cr2AlN|Cr2GaN>
  -> prints the orbital/sublattice decomposition of N(E_F); writes calculations/11_kpol/electronic/<comp>/pdos_EF.csv
  -> figures/dos_compare_<comp>.png (working style): left, uud total DOS with PDOS; right, total DOS of uud vs the
     superseded states near E_F (in-AFM1, and ud0 for Cr2AlN; the Cr2GaN ud0 DOS was cancelled)

Inputs: projwfc.x files <prefix>.pdos_atm#N(label)_wfc#k(l) (LSDA: columns E, ldos_up, ldos_dw, ...); atom N follows
the input order, so site moments come from the last "Magnetic moment per site" block of scf.out. Cr atoms are split
into the large- and small-|m| sublattices of the uud pattern (threshold: midpoint of the two moment classes).
All DOS are per f.u. and per spin, i.e. (up + down) / 2 / n_fu; the uud bands are spin-degenerate, so this is exact for
the totals and a sublattice sum over both spin orientations for the projections.
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
SURFACE, INK, MUTED = '#fcfcfb', '#3a3a38', '#8a8781'
COL = {'Cr-d (large |m|)': '#2a78d6', 'Cr-d (small |m|)': '#7fb0ea', 'N-p': '#e34948', 'A-p': '#3aa66b',
       'A-d': '#9a6fd1', 'other': '#bdbab4'}
OTHER_STATES = {'Cr2AlN': [('in-AFM1', '07_checker/electronic/Cr2AlN', 'Cr2AlN_ck.dos', '#e39b2f'),
                           ('ud0', '10_ud0/electronic/Cr2AlN', 'Cr2AlN_ud0.dos', '#9a6fd1')],
                'Cr2GaN': [('in-AFM1', '07_checker/electronic/Cr2GaN', 'Cr2GaN_ck.dos', '#e39b2f')]}


def ef_of(d, dosfile):
    out = d / 'nscf.out'
    if out.is_file():
        m = re.findall(r'the Fermi energy is\s+([-\d.]+) ev', out.read_text(errors='ignore'))
        if m:
            return float(m[-1])
    return float(re.search(r'EFermi\s*=\s*([-\d.]+)', (d / dosfile).open().readline()).group(1))


def nat(d):
    return int(re.search(r'nat\s*=\s*(\d+)', (d / 'nscf.in').read_text()).group(1))


def site_moments(scfout):
    blocks = re.findall(r'Magnetic moment per site.*?\n((?:\s+atom\s+\d+.*\n)+)', scfout.read_text(errors='ignore'))
    return np.array([float(re.search(r'magn=\s*([-\d.]+)', l).group(1)) for l in blocks[-1].strip().splitlines()])


def main():
    comp = sys.argv[1]
    A = 'Al' if 'Al' in comp else 'Ga'
    d = CALC / '11_kpol' / 'electronic' / comp
    prefix = re.search(r"prefix = '([^']+)'", (d / 'nscf.in').read_text()).group(1)
    ef = ef_of(d, f'{prefix}.dos')
    nfu = nat(d) / 4
    mom = site_moments(d / 'scf.out')
    tot = np.loadtxt(d / f'{prefix}.dos', comments='#')
    E = tot[:, 0] - ef
    T = (tot[:, 1] + tot[:, 2]) / 2 / nfu

    cr_idx = [i for i in range(len(mom)) if abs(mom[i]) > 0.3]
    mags = np.abs(mom[cr_idx])
    cut = (mags.min() + mags.max()) / 2
    groups, egrid = {}, None
    for f in sorted(d.glob(f'{prefix}.pdos_atm#*')):
        m = re.search(r'atm#(\d+)\((\w+)\)_wfc#\d+\((\w)\)', f.name)
        iat, lab, l = int(m.group(1)) - 1, m.group(2), m.group(3)
        a = np.loadtxt(f, comments='#')
        egrid = a[:, 0] - ef
        p = (a[:, 1] + a[:, 2]) / 2 / nfu
        if lab.startswith('Cr') and l == 'd':
            g = 'Cr-d (large |m|)' if abs(mom[iat]) > cut else 'Cr-d (small |m|)'
        elif lab == 'N' and l == 'p':
            g = 'N-p'
        elif lab == A and l == 'p':
            g = 'A-p'
        elif lab == A and l == 'd':
            g = 'A-d'
        else:
            g = 'other'
        groups[g] = groups.get(g, 0) + p
    psum = sum(groups.values())
    at0 = lambda y, x=None: float(np.interp(0.0, egrid if x is None else x, y))
    n_tot = at0(T, E)
    print(f'{comp} uud: E_F {ef:.4f} eV; |m_Cr| classes {sorted(set(np.round(mags, 2)))}, split at {cut:.2f} uB; '
          f'N(E_F) total {n_tot:.3f} per spin per f.u.; projected sum {at0(psum):.3f} '
          f'(spilling {100 * (1 - at0(psum) / n_tot):.0f} %)')
    rows = []
    for g in ['Cr-d (large |m|)', 'Cr-d (small |m|)', 'N-p', 'A-p', 'A-d', 'other']:
        if g not in groups:
            continue
        v = at0(groups[g])
        ncr = sum(1 for i in cr_idx if (abs(mom[i]) > cut) == (g == 'Cr-d (large |m|)')) if g.startswith('Cr') else None
        per = f', {v / (ncr / nfu):.3f} per Cr atom ({ncr} atoms/cell)' if ncr else ''
        print(f'  {g:17s} {v:6.3f}  ({100 * v / at0(psum):4.1f} % of projected){per}')
        rows.append({'group': g.replace('A-', f'{A}-'), 'N_EF_per_spin_fu': round(v, 4),
                     'frac_of_projected': round(v / at0(psum), 4), 'n_atoms_cell': ncr or ''})
    with open(d / 'pdos_EF.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), facecolor=SURFACE, gridspec_kw={'width_ratios': [1.6, 1]})
    w = (egrid > -8) & (egrid < 3)
    ax1.plot(egrid[w], np.interp(egrid[w], E, T), color=INK, lw=1.1, label='total')
    base = np.zeros(w.sum())
    for g in ['Cr-d (large |m|)', 'Cr-d (small |m|)', 'N-p', 'A-p']:
        if g in groups:
            ax1.fill_between(egrid[w], base, base + groups[g][w], color=COL[g], alpha=0.75, lw=0,
                             label=g.replace('A-', f'{A}-'))
            base = base + groups[g][w]
    ax1.axvline(0, color='#b8b5b0', lw=0.9)
    ax1.set_xlim(-8, 3)
    ax1.set_ylim(0, None)
    ax1.set_xlabel('E − E$_F$ (eV)', fontsize=9, color=MUTED)
    ax1.set_ylabel('DOS per spin (states/eV/f.u.)', fontsize=9, color=MUTED)
    ax1.legend(frameon=False, fontsize=7.5, loc='upper left')
    ax1.set_title('uud: total and projected (stacked)', fontsize=9, color=INK, loc='left')
    w2 = (E > -2) & (E < 2)
    ax2.plot(E[w2], T[w2], color='#2a78d6', lw=1.4, label=f'uud  N(E$_F$) {n_tot:.2f}')
    for lab, sub, fn, c in OTHER_STATES[comp]:
        od = CALC / sub
        if 'JOB DONE' not in (od / 'nscf.out').read_text(errors='ignore'):
            print(f'  {lab}: skipped in the comparison (nscf failed; its .dos is the smeared SCF-mesh DOS)')
            continue
        o = np.loadtxt(od / fn, comments='#')
        oE = o[:, 0] - ef_of(od, fn)
        oT = (o[:, 1] + o[:, 2]) / 2 / (nat(od) / 4)
        m = (oE > -2) & (oE < 2)
        ax2.plot(oE[m], oT[m], color=c, lw=1.0, alpha=0.9, label=f'{lab}  N(E$_F$) {np.interp(0, oE, oT):.2f}')
    ax2.axvline(0, color='#b8b5b0', lw=0.9)
    ax2.set_xlim(-2, 2)
    ax2.set_ylim(0, None)
    ax2.set_xlabel('E − E$_F$ (eV)', fontsize=9, color=MUTED)
    ax2.legend(frameon=False, fontsize=7.5, loc='upper left')
    ax2.set_title('total DOS vs superseded states', fontsize=9, color=INK, loc='left')
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.yaxis.grid(True, color='#eeece8', lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f'{comp} — electronic DOS, U = 0 (per spin, per f.u.)', fontsize=10.5, color=INK, x=0.02, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ROOT / 'figures' / f'dos_compare_{comp}.png'
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f'  figure: {out}')


if __name__ == '__main__':
    main()
