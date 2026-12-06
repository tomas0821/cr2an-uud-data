#!/usr/bin/env python3
"""LaTeX tables for the CCM manuscript, generated from the harvested data (2026-12-02). No number is typed by hand
except the Cr2GaN NM elastic constants (06_referee/ANALYSIS_2026-08-01.md; that tensor was never saved as a file)
and the experimental lattice parameters (cited in the captions).

Usage: ~/.venvs/ia-libro/bin/python scripts/paper_tables.py  -> manuscript/tables/tab{1..4}_*.tex
"""
import csv
import re
from pathlib import Path

import numpy as np
from ase.io import read
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
OUT = ROOT / 'manuscript' / 'tables'
OUT.mkdir(exist_ok=True)
RY = 13.605693123
TEX = {'Cr2AlN': 'Cr$_2$AlN', 'Cr2GaN': 'Cr$_2$GaN'}


def sg_tex(s):
    m = re.match(r'(\S+) \((\d+)\)', s)
    return f'${m.group(1)}$ ({m.group(2)})'


def sgn(x, fmt='{:+.0f}'):
    s = fmt.format(x)
    if s in ('-0', '+0', '-0.0', '+0.0'):
        s = s[1:]
    return s.replace('-', '$-$', 1) if s.startswith('-') else s.replace('+', '$+$', 1) if s.startswith('+') else s


def rcsv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def moments(run):
    at = read(run / 'pw.out', index=-1)
    try:
        m = at.get_magnetic_moments()
    except Exception:                      # non-spin-polarized run (NM): no moment block
        return '0'
    s = np.array(at.get_chemical_symbols())
    mc = np.abs(m[s == 'Cr'])
    vals = sorted({round(float(x), 2) for x in mc if x > 0.05})
    zero = any(x < 0.05 for x in mc)
    txt = '/'.join(f'{v:.2f}' for v in vals)
    return ('0/' + txt if zero and vals else txt) if vals else '0'


# ------------------------------------------------------------------------------------------- Table 1: energy landscape
land = {(r['compound'], r['state']): r for r in rcsv(CALC / '11_kpol' / 'energy_landscape.csv')}
RUNS = {'uud': '08_gs_closure/kpoint/{c}/kfaf', 'ud0': '08_gs_closure/kpoint/{c}/ud0_r0',
        'K ferrimagnet': '08_gs_closure/kpoint/{c}/sdw_r0', 'in-AFM1': '06_referee/inplane/{c}/checker',
        'in-AFM2': '01_magnetic_screening/{c}_u0/afmip', '4×1 double stripe': '06_referee/inplane/{c}/dstripe',
        'AFM-c': '01_magnetic_screening/{c}_u0/afm2', 'FM': '01_magnetic_screening/{c}_u0/fm',
        'NM': '01_magnetic_screening/{c}_u0/nm'}
ROWS = [('uud', '$\\sqrt3\\times\\sqrt3$', 'up-up-down per plane, planes antiparallel across N; $M=0$'),
        ('ud0', '$\\sqrt3\\times\\sqrt3$', '$(+,-,0)$ per plane, one non-magnetic sublattice; $M=0$'),
        ('K ferrimagnet', '$\\sqrt3\\times\\sqrt3$', 'same plane pattern as uud, same sign in both planes; $M\\neq0$'),
        ('in-AFM1', '$2\\times2\\times1$', 'row-wise stripe, 2 of 3 cross-N pairs antiparallel'),
        ('in-AFM2', '$2\\times1\\times1$', 'row-wise stripe, 1 of 3 cross-N pairs antiparallel'),
        ('4×1 double stripe', '$4\\times1\\times1$', '$(++--)$ stripes'),
        ('AFM-c', '$1\\times1\\times1$', 'FM planes, antiparallel across N'),
        ('FM', '$1\\times1\\times1$', 'ferromagnetic'),
        ('NM', '$1\\times1\\times1$', 'non-magnetic')]
lines = []
for st, cell, desc in ROWS:
    cells = []
    for c in ('Cr2AlN', 'Cr2GaN'):
        r = land.get((c, st))
        if r is None:
            cells += ['---', '---']
            continue
        dE = float(r['dE_vs_uud_meV_fu'])
        mark = '' if r['source'] == 'dense' else '$^{a}$'
        if st == 'K ferrimagnet':
            mark = '$^{b}$'
        cells += [f'{dE:.0f}{mark}' if st != 'uud' else '0', moments(CALC / RUNS[st].format(c=c))]
    name = '4$\\times$1 double stripe' if st.startswith('4') else st
    lines.append(f'{name} & {cell} & ' + ' & '.join(cells) + ' \\\\')
(OUT / 'tab1_energies.tex').write_text(r'''\begin{table*}[t]
\caption{Magnetic configurations screened at $U=0$. $\Delta E$ is the total energy per formula unit relative to uud
(meV/f.u.); $|m_\mathrm{Cr}|$ lists the distinct Cr sphere moments of the relaxed state ($\mu_\mathrm{B}$).
The spin patterns are described in Sec.~\ref{sec:configs}, and four of them are shown in Fig.~\ref{fig:states}. Unmarked $\Delta E$ values
are single-point energies on dense, matched $k$-meshes at $\sigma=0.005$~Ry.}
\label{tab:energies}
\centering\small
\begin{tabular}{llrlrl}
\hline
 & & \multicolumn{2}{c}{Cr$_2$AlN} & \multicolumn{2}{c}{Cr$_2$GaN} \\
State & Cell & $\Delta E$ & $|m_\mathrm{Cr}|$ & $\Delta E$ & $|m_\mathrm{Cr}|$ \\
\hline
''' + '\n'.join(lines) + r'''
\hline
\end{tabular}
\par\smallskip\footnotesize
$^{a}$Production-mesh ($\sigma=0.015$~Ry) difference to in-AFM1 (via in-AFM2 for the lower rows), added to the dense in-AFM1
value; uncertainty about 5~meV/f.u.\ (Table~S5). $^{b}$Dense mesh at $\sigma=0.010$~Ry. The unconstrained FM relaxation of
Cr$_2$GaN did not converge (Sec.~S1).
\end{table*}
''')

# ------------------------------------------------------------------------------------------- Table 2: structures
st = {(r['compound'], r['state']): r for r in rcsv(ROOT / 'structures' / 'relaxed_U0' / 'structure_table.csv')}
EXP = [('Expt.\\ 6~K~\\cite{mao2022}', 2.850, 12.713), ('Expt.\\ 300~K~\\cite{tong2019}', 2.874, 12.756)]
lines = []
for c in ('Cr2AlN', 'Cr2GaN'):
    for key, lab in (('NM', 'NM'), ('in-AFM1', 'in-AFM1'), ('uud', 'uud')):
        r = st[(c, key)]
        lines.append(f"{TEX[c]} & {lab} & {float(r['a_eq_A']):.3f} & {float(r['c_A']):.3f} & {float(r['V_fu_A3']):.2f} & "
                     f"{float(r['gamma_deg']):.2f} & {r['CrCr_inplane_A'].replace('-', '--')} & "
                     f"{sg_tex(r['nuclear_SG'])} \\\\")
    if c == 'Cr2GaN':
        for lab, a, cc in EXP:
            v = np.sqrt(3) / 2 * a * a * cc / 2
            lines.append(f' & {lab} & {a:.3f} & {cc:.3f} & {v:.2f} & 120 & {a:.3f} & $P6_3/mmc$ \\\\')
    lines.append('\\hline')
(OUT / 'tab2_structure.tex').write_text(r'''\begin{table*}[t]
\caption{Relaxed structures at $U=0$. $a_\mathrm{eq}$ is the equivalent hexagonal lattice parameter of the magnetic
supercell ($a_\mathrm{eq}^2=2A/(\sqrt3\,m)$, with $A$ the in-plane cell area and $m$ the in-plane multiplicity); $\gamma$ is
the in-plane angle of the magnetic cell; the Cr--Cr range is that of in-plane nearest neighbours within one Cr plane and
measures the in-plane distortion. The space group is that of the nuclear structure (spglib, tolerance
$2\times10^{-3}$~\AA). Full structures (magnetic CIF) are given in the Supplementary Material.}
\label{tab:structure}
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llrrrrll}
\hline
 & State & $a_\mathrm{eq}$ (\AA) & $c$ (\AA) & $V$ (\AA$^3$/f.u.) & $\gamma$ ($^\circ$) & Cr--Cr (\AA) & Space group \\
\hline
''' + '\n'.join(lines) + r'''
\end{tabular}
\end{adjustbox}
\end{table*}
''')

# ------------------------------------------------------------------------------------------- Table 3: hull + formation
def last_e(run):
    t = (run / 'pw.out').read_text(errors='ignore')
    return float(re.findall(r'^!\s+total energy\s+=\s+([-\d.]+) Ry', t, re.M)[-1]) * RY


def comp_of(run):
    t = (run / 'pw.in').read_text()
    spec = re.search(r'ATOMIC_SPECIES\n((?:\s*\S+\s+[\d.]+\s+\S+\n)+)', t).group(1)
    el = {l.split()[0]: l.split()[2].split('.')[0].split('_')[0] for l in spec.strip().splitlines()}
    pos = re.search(r'ATOMIC_POSITIONS.*\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n?)+)', t).group(1)
    cnt = {}
    for l in pos.strip().splitlines():
        cnt[el[l.split()[0]]] = cnt.get(el[l.split()[0]], 0) + 1
    return Composition(cnt)


refs = [PDEntry(comp_of(d), last_e(d), name=d.name) for base in ('02_relax_formation', '06_referee/hull')
        for d in sorted((CALC / base).iterdir()) if (d / 'pw.out').is_file()]
hull = {(r['compound'], r['state']): r for r in rcsv(CALC / '11_kpol' / 'hull_kaf.csv')}
FACET = {'cr2n_afmm': 'Cr$_2$N', 'crga4': 'CrGa$_4$', 'crn_uudd': 'CrN', 'aln_wz': 'AlN', 'cr_bcc_afm': 'Cr',
         'cr2n_eps': 'Cr$_2$N', 'gan_wz': 'GaN'}
lines = []
for c in ('Cr2AlN', 'Cr2GaN'):
    els = {str(e) for e in Composition(c).elements}
    pd_ = PhaseDiagram([r for r in refs if {str(e) for e in r.composition.elements} <= els])
    run = CALC / '08_gs_closure' / 'kpoint' / c / 'polS'
    e = PDEntry(comp_of(run), last_e(run), name='uud')
    dhf = pd_.get_form_energy_per_atom(e) * 1000
    for key, lab in (('K-AF', 'uud'), ('in-AFM1', 'in-AFM1'), ('AFM-ip', 'in-AFM2')):
        r = hull[(c, key)]
        facet = ' + '.join(FACET.get(x.strip(), x.strip()) for x in r['facet_corrected'].split('+'))
        dh = sgn(dhf, '{:.0f}') if key == 'K-AF' else ''
        lines.append(f"{TEX[c] if key == 'K-AF' else ''} & {lab} & {dh} & {sgn(float(r['Ehull_corrected_meV_atom']), '{:+.1f}')} & "
                     f"{facet if key == 'K-AF' else ''} \\\\")
    lines.append('\\hline')
(OUT / 'tab3_hull.tex').write_text(r'''\begin{table}[t]
\caption{Formation enthalpy $\Delta H_f$ (meV/atom, relative to bcc Cr, fcc Al, $\alpha$-Ga and N$_2$) and distance to the
convex hull $E_\mathrm{hull}$ (meV/atom; negative: below the hull) at $U=0$, with reference set I (Sec.~\ref{sec:methods}),
and the phases spanning the hull facet at each composition.}
\label{tab:hull}
\centering\small
\begin{tabular}{llrrl}
\hline
 & State & $\Delta H_f$ & $E_\mathrm{hull}$ & Facet \\
\hline
''' + '\n'.join(lines) + r'''
\end{tabular}
\end{table}
''')

# ------------------------------------------------------------------------------------------- Table 4: elastic
def proj(C):
    c11 = 3 / 8 * (C[0, 0] + C[1, 1]) + C[0, 1] / 4 + C[5, 5] / 2
    c12 = 1 / 8 * (C[0, 0] + C[1, 1]) + 3 / 4 * C[0, 1] - C[5, 5] / 2
    return dict(C11=c11, C12=c12, C13=(C[0, 2] + C[1, 2]) / 2, C33=C[2, 2], C44=(C[3, 3] + C[4, 4]) / 2, C66=(c11 - c12) / 2)


def vrh(C):
    S = np.linalg.inv(C)
    bv = (C[0, 0] + C[1, 1] + C[2, 2] + 2 * (C[0, 1] + C[0, 2] + C[1, 2])) / 9
    gv = (C[0, 0] + C[1, 1] + C[2, 2] - (C[0, 1] + C[0, 2] + C[1, 2]) + 3 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15
    br = 1 / (S[0, 0] + S[1, 1] + S[2, 2] + 2 * (S[0, 1] + S[0, 2] + S[1, 2]))
    gr = 15 / (4 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4 * (S[0, 1] + S[0, 2] + S[1, 2]) + 3 * (S[3, 3] + S[4, 4] + S[5, 5]))
    return (bv + br) / 2, (gv + gr) / 2


deb = {(r['compound'], r['state']): r for r in rcsv(CALC / '11_kpol' / 'debye_elastic.csv')}
sst = {(r['compound'], r['state']): r for r in rcsv(CALC / '11_kpol' / 'si_state_table.csv')}
lines = []
for c in ('Cr2AlN', 'Cr2GaN'):
    sets = [('uud', CALC / '11_kpol/elastic' / f'C_{c}.txt', 'K-AF'), ('in-AFM1', CALC / '07_checker/elastic' / f'C_{c}.txt', 'in-AFM1')]
    for lab, f, dkey in sets:
        C = np.loadtxt(f)
        p, (B, G) = proj(C), vrh(C)
        E = 9 * B * G / (3 * B + G)
        nu = (3 * B - 2 * G) / (2 * (3 * B + G))
        th = float(deb[(c, dkey)]['Theta_D_K'])
        lines.append(f"{TEX[c] if lab == 'uud' else ''} & {lab} & " + ' & '.join(f'{p[k]:.0f}' for k in ('C11', 'C12', 'C13', 'C33', 'C44', 'C66'))
                     + f' & {B:.0f} & {G:.0f} & {B / G:.2f} & {sgn(p["C12"] - p["C66"])} & {sgn(p["C13"] - p["C44"])} & {int(th + 0.5)} \\\\')
    if c == 'Cr2GaN':                        # NM tensor (hexagonal projection) from 06_referee/ANALYSIS_2026-08-01.md
        p = dict(C11=243, C12=139, C13=144, C33=324, C44=93, C66=52)
        B, G = 182.7, 70.7
        E = 9 * B * G / (3 * B + G)
        nu = (3 * B - 2 * G) / (2 * (3 * B + G))
        th = float(sst[(c, 'NM')]['Theta_D_K'])
        lines.append(' & NM & ' + ' & '.join(f'{p[k]:.0f}' for k in ('C11', 'C12', 'C13', 'C33', 'C44', 'C66'))
                     + f' & {B:.0f} & {G:.0f} & {B / G:.2f} & {sgn(86.7)} & {sgn(50.4)} & {int(th + 0.5)} \\\\')
    lines.append('\\hline')
(OUT / 'tab4_elastic.tex').write_text(r'''\begin{table*}[t]
\caption{Elastic constants (GPa; transversely isotropic projection of the full tensor~\cite{browaeys2004}),
Voigt--Reuss--Hill bulk and shear moduli $B$, $G$ (GPa; from the full tensor), Pugh ratio $B/G$, Cauchy pressures (GPa) and
elastic Debye temperature $\Theta_D$ (K) at $U=0$. The fit uncertainty is about $\pm3$~GPa on the individual constants (up to about 8~GPa for in-AFM1). Cauchy pressures are computed from the unrounded constants; the full tensors are in the data deposit.
All tensors are Born-stable.}
\label{tab:elastic}
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llrrrrrrrrrrrr}
\hline
 & State & $C_{11}$ & $C_{12}$ & $C_{13}$ & $C_{33}$ & $C_{44}$ & $C_{66}$ & $B$ & $G$ & $B/G$ & $C_{12}{-}C_{66}$ & $C_{13}{-}C_{44}$ & $\Theta_D$ \\
\hline
''' + '\n'.join(lines) + r'''
\end{tabular}
\end{adjustbox}
\end{table*}
''')
for f in sorted(OUT.glob('*.tex')):
    print('wrote', f.relative_to(ROOT))
