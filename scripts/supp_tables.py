#!/usr/bin/env python3
"""Supplementary-material tables for the CCM manuscript (2026-12-02), generated from the harvested data.
Hand-entered values (with their source): U sensitivity (notebook, Execution 2026-12-01: in-AFM1 vs AFM-ip at U = 0 / 1.5 /
3 eV) and the convergence tests (calculations/06_referee/ANALYSIS_2026-08-01.md section 4).

Usage: ~/.venvs/ia-libro/bin/python scripts/supp_tables.py -> manuscript/tables/supp_*.tex
"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
OUT = ROOT / 'manuscript' / 'tables'
RY = 13.605693123
TEX = {'Cr2AlN': 'Cr$_2$AlN', 'Cr2GaN': 'Cr$_2$GaN'}


def rcsv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def m(s):
    return s.replace('-', '$-$', 1) if re.match(r'-\d', str(s)) else str(s)


def sg(s):
    g = re.match(r'(\S+) \((\d+)\)', s)
    return f'${g.group(1)}$ ({g.group(2)})'


# S1 structures
rows = []
for r in rcsv(ROOT / 'structures' / 'relaxed_U0' / 'structure_table.csv'):
    rows.append(f"{TEX[r['compound']]} & {r['state'].replace('4x1', '4$\\times$1')} & {int(float(r['nfu']))} & {float(r['a_eq_A']):.3f} & {float(r['c_A']):.3f} & "
                f"{float(r['V_fu_A3']):.2f} & {float(r['gamma_deg']):.2f} & {r['CrCr_inplane_A'].replace('-', '--')} & "
                f"{r['CrN_A'].replace('-', '--')} & {r['CrA_A'].replace('-', '--')} & {r['abs_m_Cr_uB'].replace(' / ', '/')} & {sg(r['nuclear_SG'])} \\\\")
(OUT / 'supp_s1_structures.tex').write_text(r'''\begin{table}[h]
\caption{Relaxed structures of the magnetic states ($U=0$). $n_\mathrm{fu}$: formula units per magnetic cell;
$a_\mathrm{eq}$ as in Table 2 of the main text; Cr--A: Cr--Al or Cr--Ga; $|m_\mathrm{Cr}|$: distinct Cr sphere moments
($\mu_\mathrm{B}$). The corresponding magnetic CIF files are listed in Sec.~S6.}
\centering\scriptsize
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrlllll}
\hline
 & State & $n_\mathrm{fu}$ & $a_\mathrm{eq}$ & $c$ & $V$/f.u. & $\gamma$ & Cr--Cr & Cr--N & Cr--A & $|m_\mathrm{Cr}|$ & Space group \\
\hline
''' + '\n'.join(rows) + '\n\\hline\n\\end{tabular}}\n\\end{table}\n')

# S2 properties vs state
rows = []
for r in rcsv(CALC / '11_kpol' / 'si_state_table.csv'):
    dE = r['dE_meV_fu'] + ('$^{a}$' if r['dE_source'].startswith('chained') else '')
    nef = r['NEF_per_spin_fu']
    nef = nef if not nef.startswith('invalid') else 'n/a$^{b}$'
    rows.append(f"{TEX[r['compound']]} & {r['state']} & {dE} & {m(r['Ehull_meV_atom'])} & {r['abs_m_Cr_uB'].replace(' / ', '/')} & "
                f"{r['B_GPa']} & {r['G_GPa']} & {r['BG']} & {r['Theta_D_K']} & {nef} & {r['phonons'].replace('−', '$-$').replace('Γ', '$\\Gamma$')} \\\\")
(OUT / 'supp_s2_states.tex').write_text(r'''\begin{table}[h]
\caption{Properties computed on each magnetic state ($U=0$). $\Delta E$ (meV/f.u.) relative to uud; $E_\mathrm{hull}$
(meV/atom, reference set I); $B$, $G$ (GPa) and $B/G$ from the full tensor; $\Theta_D$ (K); $N(E_F)$ in states eV$^{-1}$
per spin and formula unit. $^{a}$Chained through production-mesh differences. $^{b}$See Sec.~S4.}
\centering\scriptsize
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrlrrrrrl}
\hline
 & State & $\Delta E$ & $E_\mathrm{hull}$ & $|m_\mathrm{Cr}|$ & $B$ & $G$ & $B/G$ & $\Theta_D$ & $N(E_F)$ & Phonons \\
\hline
''' + '\n'.join(rows) + '\n\\hline\n\\end{tabular}}\n\\end{table}\n')


# S3 smearing series on dense matched meshes
def e_fu(run):
    t = (run / 'pw.out').read_text(errors='ignore')
    es = re.findall(r'^!\s+total energy\s+=\s+([-\d.]+) Ry', t, re.M)
    nat = int(re.search(r'number of atoms/cell\s*=\s*(\d+)', t).group(1))
    return float(es[-1]) * RY * 1000 / (nat / 4)


rows = []
for c in ('Cr2AlN', 'Cr2GaN'):
    g = CALC / '09_gate_checks' / c
    for st, lab in (('checker', 'in-AFM1'), ('kud0', 'ud0'), ('kferri', 'K ferrimagnet')):
        vals = []
        for s in ('s15', 's10', 's05'):
            p = g / f'{st}_{s}'
            vals.append(f'{e_fu(p) - e_fu(g / f"kpolS_{s}"):+.1f}' if (p / 'pw.out').is_file() else '---')
        rows.append(f"{TEX[c]} & {lab} & " + ' & '.join(m(v.replace('+', '$+$')) for v in vals) + ' \\\\')
(OUT / 'supp_s3_smearing.tex').write_text(r'''\begin{table}[h]
\caption{Energy (meV/f.u.) of the competing states relative to uud on dense matched $k$-meshes ($14\times14\times3$ for
the $\sqrt3\times\sqrt3$ cell, $12\times12\times3$ for the $2\times2\times1$ cell) as a function of the
Marzari--Vanderbilt smearing $\sigma$ (Ry). Single points on the production-relaxed geometries.}
\centering\small
\begin{tabular}{llrrr}
\hline
 & State & $\sigma=0.015$ & $\sigma=0.010$ & $\sigma=0.005$ \\
\hline
''' + '\n'.join(rows) + '\n\\hline\n\\end{tabular}\n\\end{table}\n')

# S4 U sensitivity and S5 convergence (hand-entered, sources in the docstring)
# S4: stripe rows hand-entered (06_referee/u15, verify; relaxation energies), uud rows from 12_reserve/reserve_results.csv
RES = {}
with open(ROOT / 'calculations' / '12_reserve' / 'reserve_results.csv') as fh:
    for r in csv.DictReader(fh):
        RES[(r['compound'], r['setting'], r['quantity'])] = r['value']
def _uud(c, s):
    return f"${float(RES[(c, s, 'uud-inAFM1_s015_meV_fu')]):+.1f}$".replace('+', '+')
def _mom(c, s):
    return RES[(c, s, 'uud_m_large_small_muB')]
(OUT / 'supp_s4_U.tex').write_text(r'''\begin{table}[h]
\caption{$U$ dependence (Dudarev $U_\mathrm{eff}$ on Cr-$3d$, ortho-atomic projectors). Top: $E(\text{in-AFM1})-E(\text{in-AFM2})$ (meV/f.u.)
from the final SCF steps of variable-cell relaxations on production meshes. In every variable-cell relaxation the final SCF
step, which rebuilds the plane-wave basis on the relaxed cell, differs from the last relaxation step by about
3~meV/f.u.\ per percent of volume change; it lies lower when the cell expands, as in all $U>0$ relaxations here
(18--44~meV/f.u., moments unchanged), so these values only show that $U$ reorders the
stripes non-monotonically. Bottom: $E(\text{uud})-
E(\text{in-AFM1})$ (meV/f.u.) from fixed-geometry single points on the dense matched meshes ($\sigma=0.015$~Ry) at the
geometries relaxed at each $U$ (residual pressure about 2~kbar), and the large/small uud sphere moments ($\mu_\mathrm{B}$). At $U_\mathrm{eff}=1.5$~eV the
uud volume is ''' + RES[('Cr2AlN', 'U1.5', 'uud_vol_change_pct')] + r'''\% (Cr$_2$AlN) and ''' + RES[('Cr2GaN', 'U1.5', 'uud_vol_change_pct')] + r'''\% (Cr$_2$GaN) larger than at
$U=0$, and the in-AFM1 volume of Cr$_2$GaN 8\% larger (49.1~\AA$^3$/f.u.). ud0 and the K ferrimagnet were computed at
$U=0$ only.}
\centering\small
\begin{tabular}{llrrr}
\hline
 & & $U=0$ & $U=1.5$~eV & $U=3$~eV \\
\hline
in-AFM1 $-$ in-AFM2 & Cr$_2$AlN & $-28$ & $+48$ & $-53$ \\
 & Cr$_2$GaN & $-44$ & $+28$ & $-78$ \\
\hline
uud $-$ in-AFM1 & Cr$_2$AlN & ''' + _uud('Cr2AlN', 'U0') + ' & ' + _uud('Cr2AlN', 'U1.5') + r''' & -- \\
 & Cr$_2$GaN & ''' + _uud('Cr2GaN', 'U0') + ' & ' + _uud('Cr2GaN', 'U1.5') + r''' & -- \\
uud moments & Cr$_2$AlN & ''' + _mom('Cr2AlN', 'U0') + ' & ' + _mom('Cr2AlN', 'U1.5') + r''' & -- \\
 & Cr$_2$GaN & ''' + _mom('Cr2GaN', 'U0') + ' & ' + _mom('Cr2GaN', 'U1.5') + r''' & -- \\
\hline
\end{tabular}
\end{table}
''')
(OUT / 'supp_s5_convergence.tex').write_text(r'''\begin{table}[h]
\caption{Convergence of the energy difference $E(\text{in-AFM2})-E(\text{AFM-c})$ of Cr$_2$GaN (meV/f.u.) with
wavefunction cutoff (charge-density cutoff $8\times$), $k$-point density and smearing. The $k$-meshes for the
$2\times1\times1$ / $1\times1\times1$ cells are $4\times8\times2$ / $8\times8\times2$ (coarse), $6\times12\times2$ /
$12\times12\times2$ (production) and $8\times16\times3$ / $16\times16\times3$ (dense). Production settings: 70~Ry,
$\sigma=0.015$~Ry. Production and dense meshes agree within 0.4~meV/f.u.\ for the $\sqrt3\times\sqrt3$ margins ($7\times7\times2$ against
$14\times14\times3$) and within 1.4~meV/f.u.\ for uud--in-AFM1 at $\sigma=0.015$~Ry; at $\sigma=0.005$~Ry the Cr$_2$AlN uud--ud0 margin is ''' + f"${float(RES[('Cr2AlN', '14x14x3', 'uud-ud0_s005_meV_fu')]):.2f}$" + r''' on
$14\times14\times3$ and ''' + f"${float(RES[('Cr2AlN', '18x18x4', 'uud-ud0_s005_meV_fu')]):.2f}$" + r'''~meV/f.u.\ on $18\times18\times4$.}
\centering\small
\begin{tabular}{lrrrr}
\hline
Cutoff (Ry) & 60 & 70 & 80 & 90 \\
 & $-6.16$ & $-7.26$ & $-7.99$ & $-8.06$ \\
\hline
$k$ density & coarse & production & dense & \\
 & $-3.03$ & $-7.26$ & $-7.84$ & \\
\hline
$\sigma$ (Ry) & 0.010 & 0.015 & 0.020 & \\
 & $-9.51$ & $-7.26$ & $-4.42$ & \\
\hline
\end{tabular}
\end{table}
''')
for f in sorted(OUT.glob('supp_*.tex')):
    print('wrote', f.relative_to(ROOT))
