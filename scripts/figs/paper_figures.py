#!/usr/bin/env python3
"""Manuscript data figures (CCM), redesigned 2026-12-05. Fig. 1 is the OVITO render (render_magnetic_states_ovito.py).

Usage: ~/.venvs/ia-libro/bin/python scripts/figs/paper_figures.py [phonons|electronic|landscape_fig|dos_states|graphical_abstract ...]
  (default: all)
  -> figures/fig3_phonons, fig4_electronic (main text; Fig. 2 is scripts/figs/fig2_distortion.py); figS1_energy_landscape, figS2_dos_states (SM);
     graphical_abstract; each as .pdf and .png

Style: Elsevier double-column width 7.0 in, Arial 6.5-8.5 pt, bold panel letters, one y-scale per axis, thin marks,
ink text. Categorical colours (dataviz reference palette, validated on white 2026-12-02), fixed meaning everywhere:
  element / orbital projections   Cr(-d) #257de0, A = Al, Ga (-p) #f2a600, N(-p) #00b894; the two Cr-d site classes of
                                  Fig. 3 split Cr into #257de0 (larger |m|) and #f47230 (smaller |m|)
  magnetic states (Figs. S1, S2)  uud #257de0, in-AFM1 #f47230, ud0 #00b894, all other states grey
Band lines are dark grey so that colour always means a projection or a state.

Fig. 3  Phonon dispersions + element-projected phonon DOS of uud (11_kpol/phonon phonopy_params.yaml).
Fig. 4  Band structures + stacked PDOS of uud (11_kpol/electronic); DOS curves Gaussian-smoothed (0.025 eV) for display,
        N(E_F) read from the unsmoothed tetrahedron DOS.
Fig. S1 Energy landscape of the U = 0 search as a dot plot, Delta E vs uud (meV/f.u.):
        filled = dense matched meshes (09_gate_checks), sigma = 0.005 Ry (K ferrimagnet: 0.010, no s05 run);
        open = production-mesh differences chained to the dense in-AFM1 level (AFM-ip - in-AFM1 from hull_kaf.csv;
        4x1 double stripe and the primitive-cell states vs AFM-ip from 06_referee/inplane and the July screening).
        Also writes calculations/11_kpol/energy_landscape.csv.
Fig. S2 Total DOS of every state with a completed tetrahedron nscf (same smoothing as Fig. 3).
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import xml.etree.ElementTree as ET
import matplotlib.ticker
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[2]
CALC = ROOT / 'calculations'
FIG = ROOT / 'figures'
RY = 13.605693123
HA_EV = 27.211386245988
C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, MUTED, GRID, BAND, OTHER = '#1f2328', '#59636e', '#e6e6e6', '#3d4650', '#8c959f'
STATE_COL = {'uud': C1, 'in-AFM1': C2, 'ud0': C3}
COMPS = ('Cr2AlN', 'Cr2GaN')
TEX = {'Cr2AlN': 'Cr$_2$AlN', 'Cr2GaN': 'Cr$_2$GaN'}
SMOOTH_EV = 0.025
from matplotlib import font_manager                                     # user-installed Arial (not in mpl's cache)
for _f in (Path.home() / '.local/share/fonts/arial').glob('arial*.ttf'):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({'font.size': 7.5, 'font.family': 'Arial', 'text.color': INK, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'pdf.fonttype': 42, 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
                     'mathtext.default': 'regular', 'legend.handletextpad': 0.5})


def style(ax, grid_y=True, grid_x=False):
    ax.spines[['top', 'right']].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, color=GRID, lw=0.5)
    if grid_x:
        ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel(ax, letter, text):
    ax.set_title(rf'$\mathbf{{({letter})}}$  {text}', fontsize=8.5, loc='left', color=INK, pad=5)


def smooth(y, step, sigma=SMOOTH_EV):
    n = max(1, int(round(4 * sigma / step)))
    x = np.arange(-n, n + 1) * step
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return np.convolve(y, k / k.sum(), mode='same')


def spread(ys, gap, iters=200):
    """Label positions near ys (sorted) with at least `gap` between neighbours, pushed apart symmetrically."""
    p = list(ys)
    for _ in range(iters):
        moved = False
        for i in range(len(p) - 1):
            d = p[i + 1] - p[i]
            if d < gap - 1e-9:
                s = (gap - d) / 2
                p[i] -= s; p[i + 1] += s
                moved = True
        if not moved:
            break
    return p


def save(fig, name, dpi=400):
    fig.savefig(FIG / f'{name}.pdf', facecolor='white')
    fig.savefig(FIG / f'{name}.png', dpi=dpi, facecolor='white')
    print('wrote', FIG / f'{name}.pdf')


# --------------------------------------------------------------------------------------- Fig. S1: energy landscape
def e_fu(run):
    t = (run / 'pw.out').read_text(errors='ignore')
    es = re.findall(r'^!\s+total energy\s+=\s+([-\d.]+) Ry', t, re.M)
    nat = int(re.search(r'number of atoms/cell\s*=\s*(\d+)', t).group(1))
    assert es and 'JOB DONE' in t, run
    return float(es[-1]) * RY * 1000 / (nat / 4)


def landscape(comp):
    """List of (label, family, dE meV/f.u. vs uud, dense?)."""
    g = CALC / '09_gate_checks' / comp
    u05, u10 = e_fu(g / 'kpolS_s05'), e_fu(g / 'kpolS_s10')
    out = [('uud', 'K', 0.0, True),
           ('ud0', 'K', e_fu(g / 'kud0_s05') - u05, True),
           ('K ferrimagnet', 'K', e_fu(g / 'kferri_s10') - u10, True)]
    d_in1 = e_fu(g / 'checker_s05') - u05
    out.append(('in-AFM1', 'stripe', d_in1, True))
    with open(CALC / '11_kpol' / 'hull_kaf.csv') as fh:
        h = {(r['compound'], r['state']): r for r in csv.DictReader(fh)}
    d_afmip = float(h[(comp, 'AFM-ip')]['dE_vs_inAFM1_meV_fu']) + d_in1
    out.append(('in-AFM2', 'stripe', d_afmip, False))
    with open(CALC / '01_magnetic_screening' / 'screening_results.csv') as fh:
        s = {(r['group'], r['config']): r for r in csv.DictReader(fh)}
    e_afmip = float(s[(f'{comp}_u0', 'afmip')]['E_Ry_per_fu']) * RY * 1000
    out.append(('4×1 double stripe', 'stripe', e_fu(CALC / '06_referee' / 'inplane' / comp / 'dstripe') - e_afmip + d_afmip,
                False))
    for cfg, lab in (('afm2', 'AFM-c'), ('fm', 'FM'), ('nm', 'NM')):
        r = s[(f'{comp}_u0', cfg)]
        if r['converged'] != 'True':
            continue
        out.append((lab, 'primitive', float(r['E_Ry_per_fu']) * RY * 1000 - e_afmip + d_afmip, False))
    return out


def landscape_fig():
    groups = [('$\\sqrt{3}\\times\\sqrt{3}$ cell (K point)', ['uud', 'ud0', 'K ferrimagnet']),
              ('in-plane stripes (2×1, 2×2, 4×1)', ['in-AFM1', 'in-AFM2', '4×1 double stripe']),
              ('primitive cell (1×1)', ['AFM-c', 'FM', 'NM'])]
    ypos, ticks, ticklab, heads = {}, [], [], []
    y = 0.0
    for head, states in groups:
        heads.append((y, head))
        y += 0.85
        for st in states:
            ypos[st] = y
            ticks.append(y)
            ticklab.append(st)
            y += 1.0
        y += 0.35
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
    rows = []
    for k, (ax, comp) in enumerate(zip(axes, COMPS)):
        L = {lab: (fam, dE, dense) for lab, fam, dE, dense in landscape(comp)}
        for st, yy in ypos.items():
            if st not in L:
                ax.text(4, yy, 'not converged', va='center', fontsize=6.3, color=MUTED, style='italic')
                continue
            fam, dE, dense = L[st]
            col = STATE_COL.get(st, OTHER)
            ax.hlines(yy, 0, dE, color=col, lw=0.8, alpha=0.45)
            if not dense:
                ax.errorbar(dE, yy, xerr=5, fmt='none', ecolor=col, elinewidth=0.8, capsize=2, zorder=2)
            ax.plot(dE, yy, ls='none', marker='o', ms=5.2, mew=1.1, mec=col, mfc=col if dense else 'white', zorder=3)
            ax.text(dE + (8 if not dense else 5), yy, f'{dE:.0f}', va='center', ha='left', fontsize=6.5, color=INK,
                    fontweight='bold' if st == 'uud' else 'normal')
            rows.append((comp, st, fam, round(dE, 2), 'dense' if dense else 'chained'))
        for yh, head in heads:
            if k == 0:
                ax.text(0.012, yh, head, transform=blended_transform_factory(fig.transFigure, ax.transData),
                        ha='left', va='center', fontsize=6.8, color=MUTED, fontweight='bold')
            ax.axhline(yh - 0.45, color=GRID, lw=0.6) if yh > 0 else None
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_xlim(-8, 222)
        ax.set_xticks(range(0, 201, 50))
        ax.set_xlabel('ΔE relative to uud (meV/f.u.)')
        ax.tick_params(axis='y', length=0)
        panel(ax, 'ab'[k], TEX[comp])
        style(ax, grid_y=False, grid_x=True)
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks(ticks, ticklab)
    axes[0].set_ylim(y - 0.2, -0.6)
    h = [plt.Line2D([], [], ls='none', marker='o', ms=5.2, mew=1.1, mec=OTHER, mfc=OTHER,
                    label='dense matched mesh (σ = 0.005 Ry; K ferrimagnet 0.010 Ry)'),
         plt.Line2D([], [], ls='none', marker='o', ms=5.2, mew=1.1, mec=OTHER, mfc='white',
                    label='production mesh, chained via in-AFM1 (±5 meV/f.u.)')]
    fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, fontsize=6.8, bbox_to_anchor=(0.6, -0.01))
    fig.subplots_adjust(left=0.26, right=0.98, bottom=0.2, top=0.92, wspace=0.08)
    save(fig, 'figS1_energy_landscape')
    with open(CALC / '11_kpol' / 'energy_landscape.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['compound', 'state', 'cell_family', 'dE_vs_uud_meV_fu', 'source'])
        w.writerows(rows)
    print('wrote calculations/11_kpol/energy_landscape.csv')


# --------------------------------------------------------------------------------------------- Fig. 2: phonons
def phonons():
    import phonopy
    from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections
    fig = plt.figure(figsize=(7.0, 3.15))
    gs = fig.add_gridspec(1, 5, width_ratios=[2.3, 0.8, 0.3, 2.3, 0.8], wspace=0.07)
    pts = [[0, 0, 0], [0.5, 0, 0], [1 / 3, 1 / 3, 0], [0, 0, 0], [0, 0, 0.5]]
    labels = ['Γ', 'M', 'K', 'Γ', 'A']
    for k, comp in enumerate(COMPS):
        A = 'Al' if 'Al' in comp else 'Ga'
        ph = phonopy.load(CALC / '11_kpol' / 'phonon' / comp / 'phonopy_params.yaml')
        q, con = get_band_qpoints_and_path_connections([pts], npoints=61)
        ph.run_band_structure(q, path_connections=con, labels=labels)
        b = ph.get_band_structure_dict()
        ph.run_mesh([18, 18, 8], with_eigenvectors=True, is_mesh_symmetry=False)
        ph.run_projected_dos(sigma=0.08)
        pd = ph.get_projected_dos_dict()
        f, P = pd['frequency_points'], pd['projected_dos']
        syms = list(ph.primitive.symbols)
        nfu = len(syms) / 4
        proj = {el: P[[i for i, s in enumerate(syms) if s == el]].sum(axis=0) / nfu for el in ('Cr', A, 'N')}
        axb = fig.add_subplot(gs[0, 3 * k])
        axd = fig.add_subplot(gs[0, 3 * k + 1], sharey=axb)
        xoff, ticks = 0.0, [0.0]
        for d_, f_ in zip(b['distances'], b['frequencies']):
            axb.plot(d_ - d_[0] + xoff, f_, color=BAND, lw=0.55)
            xoff += d_[-1] - d_[0]
            ticks.append(xoff)
        for t in ticks[1:-1]:
            axb.axvline(t, color=GRID, lw=0.6, zorder=0)
        axb.axhline(0, color=MUTED, lw=0.5)
        axb.set_xticks(ticks, labels)
        axb.set_xlim(0, xoff)
        fmin = min(fr.min() for fr in b['frequencies'])
        axb.set_ylim(min(-1.0, fmin - 0.3), 20.5)
        panel(axb, 'ab'[k], TEX[comp])
        base = np.zeros_like(f)
        for el, col in (('Cr', C1), (A, C4), ('N', C3)):
            axd.fill_betweenx(f, base, base + proj[el], color=col, lw=0)
            base = base + proj[el]
        axd.plot(base, f, color=INK, lw=0.45)
        axd.set_xlim(0, 1.05 * base.max())
        axd.set_xticks([1.0, 2.0] if base.max() > 2.1 else [1.0])            # no 0 tick: it would collide with 'A'
        axd.set_xlabel('DOS (THz$^{-1}$ f.u.$^{-1}$)', fontsize=6.5)
        plt.setp(axd.get_yticklabels(), visible=False)
        style(axb); style(axd)
        axd.spines['bottom'].set_visible(True)
        if k == 0:
            axb.set_ylabel('Frequency (THz)')
    h = [plt.Rectangle((0, 0), 1, 1, color=C1, label='Cr'),
         plt.Rectangle((0, 0), 1, 1, color=C4, label='A (Al, Ga)'),
         plt.Rectangle((0, 0), 1, 1, color=C3, label='N'),
         plt.Line2D([], [], color=INK, lw=0.8, label='total')]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=6.8, handlelength=1.2,
               bbox_to_anchor=(0.5, -0.01), title='phonon DOS (stacked, per f.u.)', title_fontsize=6.8)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.235, top=0.91)
    save(fig, 'fig3_phonons')


# ------------------------------------------------------------------------------------------ Fig. 3: electronic
def site_moments(scfout):
    blocks = re.findall(r'Magnetic moment per site.*?\n((?:\s+atom\s+\d+.*\n)+)', scfout.read_text(errors='ignore'))
    return np.array([float(re.search(r'magn=\s*([-\d.]+)', l).group(1)) for l in blocks[-1].strip().splitlines()])


def electronic():
    W = 2.0
    fig = plt.figure(figsize=(7.0, 5.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.5, 1], hspace=0.34, wspace=0.05)
    for r, comp in enumerate(COMPS):
        A = 'Al' if 'Al' in comp else 'Ga'
        d = CALC / '11_kpol' / 'electronic' / comp
        prefix = re.search(r"prefix = '([^']+)'", (d / 'nscf.in').read_text()).group(1)
        ef = float(re.findall(r'the Fermi energy is\s+([-\d.]+) ev', (d / 'nscf.out').read_text())[-1])
        nfu = int(re.search(r'nat\s*=\s*(\d+)', (d / 'nscf.in').read_text()).group(1)) / 4
        kb = re.search(r"K_POINTS crystal_b\n(\d+)\n((?:.*\n?)+)", (d / 'bands' / 'bands.in').read_text())
        rows = kb.group(2).strip().splitlines()[: int(kb.group(1))]
        counts = [int(x.split()[3]) for x in rows]
        labs = [x.split('!')[-1].strip().replace('G', 'Γ') for x in rows]
        idx = np.concatenate([[0], np.cumsum(counts[:-1])])
        bs = ET.parse(d / 'bands' / 'bands.xml').getroot().find('.//band_structure')
        nup = int(bs.find('nbnd_up').text)
        ks = bs.findall('ks_energies')
        eig = np.array([[float(x) for x in k.find('eigenvalues').text.split()] for k in ks]) * HA_EV - ef
        kc = np.array([[float(x) for x in k.find('k_point').text.split()] for k in ks])
        x = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(kc, axis=0), axis=1))])
        axb = fig.add_subplot(gs[r, 0])
        for bnd in range(nup):                                           # spin-degenerate: spin-up set drawn
            axb.plot(x, eig[:, bnd], color=BAND, lw=0.5)
        for t in x[idx[1:-1]]:
            axb.axvline(t, color=GRID, lw=0.6, zorder=0)
        axb.axhline(0, color=MUTED, lw=0.6, ls=(0, (4, 2)))
        axb.set_xticks(x[idx], labs)
        axb.set_xlim(x[0], x[-1])
        axb.set_ylim(-W, W)
        axb.set_ylabel('E − E$_F$ (eV)')
        panel(axb, 'ab'[r], TEX[comp])
        style(axb, grid_y=False)
        mom = site_moments(d / 'scf.out')
        crm = np.abs(mom[np.abs(mom) > 0.3])
        cut = (crm.min() + crm.max()) / 2
        groups = {}
        for fpd in sorted(d.glob(f'{prefix}.pdos_atm#*')):
            m = re.search(r'atm#(\d+)\((\w+)\)_wfc#\d+\((\w)\)', fpd.name)
            i, lab, l = int(m.group(1)) - 1, m.group(2), m.group(3)
            a = np.loadtxt(fpd, comments='#')
            E = a[:, 0] - ef
            p = (a[:, 1] + a[:, 2]) / 2 / nfu
            key = ('Cr-d, larger |m|' if abs(mom[i]) > cut else 'Cr-d, smaller |m|') if lab.startswith('Cr') and l == 'd' \
                else 'N-p' if (lab == 'N' and l == 'p') else 'A-p' if (lab == A and l == 'p') else None
            if key:
                groups[key] = groups.get(key, 0) + p
        step = E[1] - E[0]
        tot = np.loadtxt(d / f'{prefix}.dos', comments='#')
        Et, T = tot[:, 0] - ef, (tot[:, 1] + tot[:, 2]) / 2 / nfu
        nef = np.interp(0, Et, T)                                        # from the unsmoothed DOS
        Ts = smooth(T, Et[1] - Et[0])
        axd = fig.add_subplot(gs[r, 1], sharey=axb)
        w = (E > -W - 0.2) & (E < W + 0.2)
        base = np.zeros(w.sum())
        for key, c in zip(['Cr-d, larger |m|', 'Cr-d, smaller |m|', 'N-p', 'A-p'], [C1, C2, C3, C4]):
            g = smooth(groups[key], step)[w]
            axd.fill_betweenx(E[w], base, base + g, color=c, lw=0)
            base = base + g
        wt = (Et > -W - 0.2) & (Et < W + 0.2)
        axd.plot(Ts[wt], Et[wt], color=INK, lw=0.6)
        axd.axhline(0, color=MUTED, lw=0.6, ls=(0, (4, 2)))
        axd.set_xlim(0, 1.08 * Ts[wt].max())
        axd.set_xlabel('DOS (states eV$^{-1}$ f.u.$^{-1}$ spin$^{-1}$)', fontsize=6.8)
        axd.text(0.98, 0.03, f'N(E$_F$) = {nef:.2f}', transform=blended_transform_factory(axd.transAxes, axd.transData),
                 ha='right', va='bottom', fontsize=6.8)
        plt.setp(axd.get_yticklabels(), visible=False)
        style(axd, grid_y=False)
    h = [plt.Rectangle((0, 0), 1, 1, color=C1, label='Cr-d, larger-|m| site'),
         plt.Rectangle((0, 0), 1, 1, color=C2, label='Cr-d, smaller-|m| sites'),
         plt.Rectangle((0, 0), 1, 1, color=C3, label='N-p'),
         plt.Rectangle((0, 0), 1, 1, color=C4, label='A-p (A = Al, Ga)'),
         plt.Line2D([], [], color=INK, lw=0.8, label='total')]
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=6.8, handlelength=1.2,
               bbox_to_anchor=(0.5, -0.005), title='projected DOS (stacked)', title_fontsize=6.8)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.135, top=0.955)
    save(fig, 'fig4_electronic')


# ------------------------------------------------------------------------------------- Fig. S2: DOS of the states
def dos_states():
    """Total DOS per spin per f.u. of every state with a completed tetrahedron nscf (failed nscf runs are skipped)."""
    states = [('uud', '11_kpol/electronic/{c}', '{c}_kpol.dos'), ('in-AFM1', '07_checker/electronic/{c}', '{c}_ck.dos'),
              ('ud0', '10_ud0/electronic/{c}', '{c}_ud0.dos'), ('in-AFM2', '05_electronic/{c}', '{c}_wide.dos')]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for k, (ax, comp) in enumerate(zip(axes, COMPS)):
        for lab, sub, fn in states:
            d = CALC / sub.format(c=comp)
            f = d / fn.format(c=comp)
            if not f.is_file() or 'JOB DONE' not in (d / 'nscf.out').read_text(errors='ignore'):
                continue
            logs = ' '.join(x.read_text(errors='ignore') for x in d.glob('dos*.out'))
            if 'Gaussian broadening' in logs and 'tetrahedron' not in logs.lower():
                continue                                    # smeared DOS (05_electronic): not comparable
            ef = float(re.findall(r'the Fermi energy is\s+([-\d.]+) ev', (d / 'nscf.out').read_text(errors='ignore'))[-1])
            nfu = int(re.search(r'nat\s*=\s*(\d+)', (d / 'nscf.in').read_text()).group(1)) / 4
            a = np.loadtxt(f, comments='#')
            E, T = a[:, 0] - ef, (a[:, 1] + a[:, 2]) / 2 / nfu
            Ts = smooth(T, E[1] - E[0])
            w = (E > -2) & (E < 2)
            ax.plot(E[w], Ts[w], color=STATE_COL[lab], lw=1.25 if lab == 'uud' else 0.85,
                    label=f'{lab}  ({np.interp(0, E, T):.2f})', zorder=3 if lab == 'uud' else 2)
        ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (4, 2)))
        ax.set_xlim(-2, 2)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_ylim(0, None)
        ax.set_xlabel('E − E$_F$ (eV)')
        panel(ax, 'ab'[k], TEX[comp])
        ax.legend(frameon=False, fontsize=6.5, loc='upper left', title='state  (N(E$_F$))', title_fontsize=6.5,
                  handlelength=1.6)
        style(ax)
    axes[0].set_ylabel('DOS (states eV$^{-1}$ f.u.$^{-1}$ spin$^{-1}$)')
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.16, top=0.9, wspace=0.1)
    save(fig, 'figS2_dos_states')


# ------------------------------------------------------------------------------------------ graphical abstract
def graphical_abstract():
    """Landscape, 2100 x 960 px: uud slab (Fig. 1b render) | energy ladder of the competing states | key results."""
    from PIL import Image
    UP, DN, NCOL = '#d95f02', '#7570b3', '#2f4f7f'                # as in render_magnetic_states_ovito.py
    img = np.asarray(Image.open(FIG / 'ga_panels' / 'panel_b.png').convert('RGBA'))
    fig = plt.figure(figsize=(7.0, 3.2))
    fig.text(0.02, 0.95, 'Compensated up-up-down K-point order in the nitride MAX phases Cr$_2$GaN and Cr$_2$AlN',
             fontsize=9, fontweight='bold', color=INK, va='top')
    ax0 = fig.add_axes([0.01, 0.12, 0.36, 0.72])
    ax0.imshow(img); ax0.axis('off')
    h = [plt.Line2D([], [], ls='none', marker='o', ms=5.5, mfc=UP, mec='none', label='Cr, up'),
         plt.Line2D([], [], ls='none', marker='o', ms=5.5, mfc=DN, mec='none', label='Cr, down'),
         plt.Line2D([], [], ls='none', marker='o', ms=4, mfc=NCOL, mec='none', label='N'),
         plt.Line2D([], [], color=INK, lw=1.8, label='antiparallel across N')]
    fig.legend(handles=h, loc='lower left', bbox_to_anchor=(0.01, 0.0), ncol=4, frameon=False, fontsize=6.5,
               columnspacing=0.9, handletextpad=0.3, handlelength=1.3)
    fig.text(0.19, 0.855, 'one Cr$_2$N slab, top view (pale: lower Cr plane)', fontsize=7, color=MUTED, ha='center')
    ax = fig.add_axes([0.45, 0.16, 0.25, 0.66])
    rows = {}
    with open(CALC / '11_kpol' / 'energy_landscape.csv') as fh:
        for r in csv.DictReader(fh):
            rows[(r['compound'], r['state'])] = float(r['dE_vs_uud_meV_fu'])
    for j, comp in enumerate(COMPS):
        lev = sorted([(rows[(comp, st)], st) for st in ('in-AFM2', 'in-AFM1', 'ud0', 'uud')])
        yl = spread([y for y, _ in lev], 6.0)
        for (y, st), ylab in zip(lev, yl):
            ax.hlines(y, j - 0.3, j + 0.3, color=INK if st == 'uud' else OTHER, lw=2.6 if st == 'uud' else 1.5)
            ax.text(j - 0.38 if j == 0 else j + 0.38, ylab, st, fontsize=6.8, va='center', color=INK,
                    ha='right' if j == 0 else 'left', fontweight='bold' if st == 'uud' else 'normal')
    ax.set_xticks([0, 1], [TEX[c] for c in COMPS])
    ax.set_xlim(-1.55, 2.15)
    ax.set_ylim(-4, 80)
    ax.set_ylabel('ΔE (meV/f.u.)')
    ax.tick_params(axis='x', length=0)
    style(ax)
    x0 = 0.745
    fig.text(x0, 0.80, 'Lowest collinear state found', fontsize=7.8, fontweight='bold', color=INK, va='top')
    items = ['29–39 meV/f.u. below the\nin-AFM1 stripe',
             'Cr$_2$GaN: K is the high-symmetry\npoint nearest the measured SDW;\n$c$ within 0.2% of experiment',
             'Cr$_2$GaN 10.5 meV/atom below,\nCr$_2$AlN 323 meV/atom above\nthe convex hull',
             'predicted 1.6% distortion is absent\nin X-ray data: PBE overestimates\nthe magnetoelastic coupling']
    y = 0.72
    for it in items:
        fig.text(x0, y, '•', fontsize=7.2, color=C1, va='top', fontweight='bold')
        fig.text(x0 + 0.015, y, it, fontsize=7.0, color=INK, va='top', linespacing=1.3)
        y -= 0.042 * (it.count('\n') + 1) + 0.04
    fig.savefig(FIG / 'graphical_abstract.png', dpi=300, facecolor='white')
    fig.savefig(FIG / 'graphical_abstract.pdf', facecolor='white')
    print('wrote', FIG / 'graphical_abstract.png')


if __name__ == '__main__':
    todo = sys.argv[1:] or ['landscape_fig', 'phonons', 'electronic', 'dos_states', 'graphical_abstract']
    for name in todo:
        globals()[name]()
