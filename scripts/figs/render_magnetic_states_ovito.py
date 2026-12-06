"""Manuscript Fig. 1 (OVITO): structure of the Cr2AN 211 MAX phase and the competing in-plane magnetic states.

Revised 2026-12-02 for the final ground state (Gate A): the uud state (working name K-AF, runs `polS`).
(a) Cr2GaN uud ground state, side view of the relaxed sqrt3 x sqrt3 cell along a supercell axis, so every column is
    one Cr sublattice and the up-up-down sequence reads across the columns (Cr2N slabs separated by Ga layers).
(b)-(e) One Cr2N slab (two Cr planes around the N plane), top view, Cr coloured by spin, all Cr2GaN:
    (b) uud ground state: up-up-down in each Cr plane on the sqrt3 x sqrt3 cell (K point), planes antiparallel across N
    (c) ud0: one sublattice non-magnetic (metastable, symmetric hexagonal cell only)
    (d) in-AFM1 (Dahlqvist's name; the "checker" runs): row-wise stripe
    (e) in-AFM2 (the July "AFM-ip"): same stripe, other registry across N
    Cross-N antiparallel counts in the subtitles are computed from the periodic cells.
All geometries and moments are the relaxed DFT ones (final coordinates and the last "Magnetic moment per site" block of
each pw.out). Moments are drawn along c (Mao et al. 2022: moments mostly along c); the calculations are collinear.

Run (see ~/.venvs/structviz/README_OVITO.md):
  LD_LIBRARY_PATH=~/.venvs/structviz/syslib/root/usr/lib/x86_64-linux-gnu \\
      ~/.venvs/structviz/bin/python scripts/figs/render_magnetic_states_ovito.py OUT.png [--draft] [--panels-only]
"""
import argparse
import re
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from PIL import Image
from ovito.data import DataCollection
from ovito.pipeline import Pipeline, StaticSource
from ovito.vis import Viewport, TachyonRenderer, VectorVis

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--draft', action='store_true')
ap.add_argument('--panels-only', action='store_true', help='write the raw panel PNGs next to OUT and stop')
ap.add_argument('--hq', action='store_true', help='option 3 (2026-12-05): heavier Tachyon settings, soft shadows, 1.6x pixels')
ap.add_argument('--persp', action='store_true', help='option 2 (2026-12-05): panel (a) as a perspective view of two slabs')
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[2]
CALC = ROOT / 'calculations'
BOHR = 0.529177210903
UP, DN = '#d95f02', '#7570b3'                 # spin colours (house style, CrN paper Fig. 1)
UPD, DND = '#8f3d00', '#433d85'               # arrow shades
COL = {'Ga': '#c9b38f', 'Al': '#b9c0c8', 'N': '#2f4f7f'}
ZERO = '#a7a7a7'                              # Cr with |m| < 0.3 muB (ud0 sublattice)
RAD = {'Cr': 0.46, 'Ga': 0.58, 'Al': 0.54, 'N': 0.28}
INK, MUTED = '#1f2328', '#59636e'
L_PER_MU, W_SPIN = 1.15, 0.13                 # arrow length (A per muB), width (A)
DPI = 150 if args.draft else 600
TMP = Path(tempfile.mkdtemp(prefix='ovito_max_'))
from matplotlib import font_manager                     # Arial, as in paper_figures.py (2026-12-05 restyle)
for _f in (Path.home() / '.local/share/fonts/arial').glob('arial*.ttf'):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({'font.size': 8, 'font.family': 'Arial', 'text.color': INK, 'pdf.fonttype': 42,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
                     'mathtext.bf': 'Arial:bold', 'mathtext.default': 'regular'})


def read_state(pw_out):
    """Relaxed cell (A), species labels, fractional positions and site moments (muB) from a vc-relax pw.out."""
    text = Path(pw_out).read_text(errors='ignore')
    blk = text.split('Begin final coordinates')[-1].split('End final coordinates')[0]
    m = re.search(r'CELL_PARAMETERS \((angstrom|alat=\s*([\d.]+))\)\n((?:.*\n){3})', blk)
    scale = 1.0 if m.group(1) == 'angstrom' else float(m.group(2)) * BOHR
    cell = np.array([[float(x) for x in l.split()] for l in m.group(3).strip().splitlines()]) * scale
    m = re.search(r'ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)', blk)
    rows = [r.split() for r in m.group(1).strip().splitlines()]
    labels = [r[0] for r in rows]
    frac = np.array([[float(x) for x in r[1:4]] for r in rows]) % 1.0
    mag_blocks = text.split('Magnetic moment per site')
    last = mag_blocks[-1].splitlines()[1:1 + len(labels)]
    mom = np.array([float(l.split('magn=')[1].split()[0]) for l in last])
    return cell, labels, frac, mom


def element(label):
    return re.match(r'[A-Z][a-z]?', label).group(0)


def replicate(cell, labels, frac, mom, n, start=(0, 0, 0)):
    """n = (n1, n2, n3) copies starting at translation `start`; returns cartesian positions, elements, moments (Cr only
    nonzero)."""
    P, E, M = [], [], []
    for i in range(start[0], start[0] + n[0]):
        for j in range(start[1], start[1] + n[1]):
            for k in range(start[2], start[2] + n[2]):
                for lab, f, mu in zip(labels, frac, mom):
                    P.append((f + [i, j, k]) @ cell)
                    E.append(element(lab))
                    M.append(mu if element(lab) == 'Cr' else 0.0)
    return np.array(P), np.array(E), np.array(M)


def render(pos, el, mom, camera_dir, up, px_w, name, cell_vecs=None, cell_origin=None, pad=1.2, colors=None,
           bonds=None, arrows=True, half=None, radii=None, persp=False):
    """Tachyon render, orthographic, framed to the projected extent of the atoms + arrows. Returns RGBA image and the
    screen extent (A) for matplotlib placement."""
    d = np.asarray(camera_dir, float); d /= np.linalg.norm(d)
    upv = np.asarray(up, float); upv -= (upv @ d) * d; upv /= np.linalg.norm(upv)
    right = np.cross(d, upv)
    tips = np.r_[pos, pos + np.c_[np.zeros((len(pos), 2)), mom * L_PER_MU / 2],
                 pos - np.c_[np.zeros((len(pos), 2)), mom * L_PER_MU / 2]]
    center = tips.mean(0)
    sx, sy = (tips - center) @ right, (tips - center) @ upv
    half_w = max(abs(sx).max(), 1e-3) + pad
    half_h = max(abs(sy).max(), 1e-3) + pad
    if half is not None:
        half_w, half_h = half
    data = DataCollection()
    if cell_vecs is not None:
        data.create_cell(np.c_[np.asarray(cell_vecs).T, cell_origin], pbc=(False, False, False))
        data.cell_.vis.line_width = 0.04
        data.cell_.vis.rendering_color = to_rgb('#9a9a9a')
    p = data.create_particles(count=len(pos))
    p.create_property('Position', data=pos)
    col = colors if colors is not None else \
        [to_rgb(ZERO if abs(mu) < 0.3 else UP if mu > 0 else DN) if e == 'Cr' else to_rgb(COL[e]) for e, mu in zip(el, mom)]
    p.create_property('Color', data=col)
    if bonds is not None:                       # (pairs, colours, widths)
        pairs, bcol, bw = bonds
        b = data.particles_.create_bonds(count=len(pairs))
        b.create_property('Topology', data=np.asarray(pairs))
        b.create_property('Color', data=np.asarray(bcol))
        b.create_property('Width', data=np.asarray(bw))
        b.vis.shading = b.vis.Shading.Normal
    p.create_property('Radius', data=radii if radii is not None else [RAD[e] for e in el])
    for sign, pname, shade in ((1, 'Spin up', UPD), (-1, 'Spin down', DND)):
        if not arrows:
            break
        v = np.zeros((len(pos), 3))
        sel = (el == 'Cr') & (np.sign(mom) == sign) & (np.abs(mom) > 0.05)
        v[sel, 2] = mom[sel] * L_PER_MU
        prop = p.create_property(pname, data=v)
        prop.vis = VectorVis(alignment=VectorVis.Alignment.Center, width=W_SPIN, color=to_rgb(shade),
                             shading=VectorVis.Shading.Normal)
    pipe = Pipeline(source=StaticSource(data=data))
    pipe.add_to_scene()
    if args.hq:
        px_w = int(px_w * 1.6)
    if persp:
        size = (int(px_w), int(round(px_w * 1.15)))
        vp = Viewport(type=Viewport.Type.Perspective, camera_dir=tuple(d), camera_pos=tuple(center - 60 * d),
                      fov=np.radians(24))
        vp.camera_up = tuple(upv)
        vp.zoom_all(size=size)
    else:
        vp = Viewport(type=Viewport.Type.Ortho, camera_dir=tuple(d), camera_pos=tuple(center - 80 * d), fov=half_h)
        vp.camera_up = tuple(upv)
        size = (int(px_w), int(round(px_w * half_h / half_w)))
    if args.hq:
        rend = TachyonRenderer(ambient_occlusion=True, ambient_occlusion_brightness=0.8, ambient_occlusion_samples=64,
                               antialiasing_samples=25, shadows=True, direct_light_intensity=0.9)
    elif args.draft:
        rend = TachyonRenderer(ambient_occlusion=False, antialiasing_samples=4, shadows=False)
    else:
        rend = TachyonRenderer(ambient_occlusion=True, ambient_occlusion_brightness=0.85, ambient_occlusion_samples=16,
                               antialiasing_samples=9, shadows=False, direct_light_intensity=0.85)
    f = TMP / f'{name}.png'
    vp.render_image(size=size, filename=str(f), background=(1, 1, 1), alpha=True, renderer=rend)
    pipe.remove_from_scene()
    img = np.asarray(Image.open(f).convert('RGBA'))
    if persp:                                   # crop to the content and use pixel units for the extent
        ys, xs = np.nonzero(img[:, :, 3] > 8)
        m = int(0.03 * max(img.shape[:2]))
        img = img[max(ys.min() - m, 0):ys.max() + m, max(xs.min() - m, 0):xs.max() + m]
        h, w = img.shape[:2]
        return img, [-w / 200, w / 200, -h / 200, h / 200], center
    return img, [-half_w, half_w, -half_h, half_h], center


def slab_rect(cell, labels, frac, mom, n, hw, hh):
    """Atoms of the Cr2N slab around z = 0 (N plane + the Cr planes at z ~ +-0.086c) from an n x n in-plane
    replication, kept inside a |x| < hw, |y| < hh rectangle (A) about the patch centre."""
    f = frac.copy()
    f[:, 2] = np.where(f[:, 2] > 0.5, f[:, 2] - 1.0, f[:, 2])          # slab around z = 0
    keep = np.abs(f[:, 2]) < 0.15
    pos, el, mu = replicate(cell, [l for l, k in zip(labels, keep) if k], f[keep], mom[keep], (n, n, 1))
    c = (np.array([n, n, 0]) / 2) @ cell
    q = pos - [c[0], c[1], 0]
    sel = (np.abs(q[:, 0]) < hw) & (np.abs(q[:, 1]) < hh)
    return q[sel], el[sel], mu[sel]


def lighten(rgb, t):
    return tuple(np.asarray(rgb) * (1 - t) + t)


def slab_scene(src, n=4, hw=6.6, hh=5.4):
    """Top view of one slab: Cr coloured by spin (lower plane lightened), N small; cross-N Cr-Cr nearest-neighbour
    bonds drawn dark if antiparallel, light if parallel."""
    cell, lab, frac, mom = read_state(CALC / src)
    pos, el, mu = slab_rect(cell, lab, frac, mom, n, hw, hh)
    cols = []
    for e, m_, z in zip(el, mu, pos[:, 2]):
        if e != 'Cr':
            cols.append(to_rgb(COL[e]))
        else:
            base = to_rgb(ZERO if abs(m_) < 0.3 else UP if m_ > 0 else DN)
            cols.append(base if z > 0 else lighten(base, 0.45))
    cr = np.where(el == 'Cr')[0]
    pairs, bcol, bw, n_anti = [], [], [], []
    for a in cr:
        if pos[a, 2] > 0:
            continue
        cnt = 0
        for b in cr:
            if pos[b, 2] < 0:
                continue
            d = np.linalg.norm(pos[b] - pos[a])
            if d < 3.0:
                anti = min(abs(mu[a]), abs(mu[b])) > 0.3 and np.sign(mu[a]) != np.sign(mu[b])
                pairs.append((a, b)); cnt += anti
                bcol.append(to_rgb(INK) if anti else to_rgb('#c8c8c8'))
                bw.append(0.16 if anti else 0.09)
    return pos, el, mu, cols, (pairs, bcol, bw)


def cross_n_counts(src):
    """For every lower-plane Cr of one slab in the periodic cell: number of antiparallel magnetic cross-N neighbours
    (Cr-Cr < 3.0 A across the N plane). Returns the sorted list of distinct counts and the overall fraction."""
    cell, lab, frac, mom = read_state(CALC / src)
    f = frac.copy()
    f[:, 2] = np.where(f[:, 2] > 0.5, f[:, 2] - 1.0, f[:, 2])
    cr = [i for i, l in enumerate(lab) if element(l) == 'Cr' and abs(f[i, 2]) < 0.15]
    lower = [i for i in cr if f[i, 2] < 0]
    upper = [i for i in cr if f[i, 2] > 0]
    counts, n_anti, n_tot = [], 0, 0
    for a in lower:
        c = 0
        for b in upper:
            for s1 in (-1, 0, 1):
                for s2 in (-1, 0, 1):
                    d = np.linalg.norm((f[b] + [s1, s2, 0] - f[a]) @ cell)
                    if d < 3.0 and min(abs(mom[a]), abs(mom[b])) > 0.3:
                        anti = np.sign(mom[a]) != np.sign(mom[b])
                        c += anti; n_anti += anti; n_tot += 1
        counts.append(c)
    return sorted(set(counts)), n_anti / max(n_tot, 1)


panels = {}
# (a) side view of the Cr2GaN uud cell along the first sqrt3 supercell vector: translations by it map every Cr sublattice
# onto itself, so each projected column is one sublattice
cell, lab, frac, mom = read_state(CALC / '08_gs_closure/kpoint/Cr2GaN/kfaf/pw.out')
pos0, el0, _ = replicate(cell, lab, frac, mom, (2, 2, 2))
view_a = cell[0]
d_a = view_a / np.linalg.norm(view_a); r_a = np.cross(d_a, [0, 0, 1.0])
xcr = (pos0 @ r_a)[el0 == 'Cr']                              # window: the Cr columns of the base replica
pos, el, mu = replicate(cell, lab, frac, mom, (2, 4, 2), start=(0, -1, 0))   # extra images so every layer is complete
xs = pos @ r_a                                               # drop images outside the Cr columns
cz = cell[2, 2]
keep = (xs > xcr.min() - 0.6) & (xs < xcr.max() + 0.6) & (pos[:, 2] > 0.25 * cz - 0.4) & (pos[:, 2] < 1.25 * cz + 0.4)
if args.persp:                                               # option 2: two slabs of a 2x2 sqrt3 patch, in perspective
    f2 = frac.copy()
    f2[:, 2] = np.where(f2[:, 2] > 0.8, f2[:, 2] - 1.0, f2[:, 2])      # whole slabs at z ~ 0 and c/2
    ppos, pel, pmu = replicate(cell, lab, f2, mom, (2, 2, 2))
    pk = (ppos[:, 2] > -0.3 * cz) & (ppos[:, 2] < 0.8 * cz)          # Ga | Cr2N | Ga | Cr2N | Ga
    panels['a'] = render(ppos[pk], pel[pk], pmu[pk], (-0.32, -1.0, -0.22), (0, 0, 1), 1700, 'a', persp=True)
else:
    panels['a'] = render(pos[keep], el[keep], mu[keep], view_a, (0, 0, 1), 1500, 'a')   # complete Ga|Cr2N|Ga|Cr2N|Ga stack
LAYERS_A = [(z - panels['a'][2][2], lab_) for z, lab_ in
            [(0.25 * cz, 'Ga'), (0.5 * cz, 'Cr$_2$N'), (0.75 * cz, 'Ga'), (cz, 'Cr$_2$N'), (1.25 * cz, 'Ga')]]

# (b)-(e) single-slab top views (from +c), same window, all Cr2GaN
STATES = [('b', '08_gs_closure/kpoint/Cr2GaN/kfaf/pw.out'),
          ('c', '08_gs_closure/kpoint/Cr2GaN/ud0_r0/pw.out'),
          ('d', '06_referee/inplane/Cr2GaN/checker/pw.out'),
          ('e', '06_referee/verify/Cr2GaN/afmip22/pw.out')]
XN = {}
for key, src in STATES:
    pos, el, mu, cols, bonds = slab_scene(src)
    rad = [RAD['Cr'] * (0.62 + 0.38 * min(abs(m_), 1.9) / 1.9) if e == 'Cr' else RAD[e] for e, m_ in zip(el, mu)]
    panels[key] = render(pos, el, mu, (0, 0, -1), (0, 1, 0), 1300, key, colors=cols, bonds=bonds, arrows=False,
                         half=(6.6 + 0.6, 5.4 + 0.6), radii=rad)     # Cr sphere size scales with |m|
    XN[key] = cross_n_counts(src)
    print(f'{key}: cross-N antiparallel per lower Cr {XN[key][0]}, fraction of magnetic pairs {XN[key][1]:.2f}')

if args.panels_only:
    out = Path(args.out)
    for k, (img, ext, _) in panels.items():
        Image.fromarray(img).save(out.with_name(f'{out.stem}_{k}.png'))
    print('panels written to', out.parent)
    raise SystemExit


def xn_text(key):
    cnt, fr = XN[key]
    if len(cnt) == 1:
        return f'cross-N pairs: {cnt[0]} of 3 antiparallel'
    return f'cross-N pairs antiparallel: {round(3 * fr, 2):g} of 3 on average'


# ---- compose: (a) tall on the left, (b)-(e) as a 2 x 2 grid ----
TITLES = {'a': r'$\mathbf{(a)}$  Cr$_2$GaN, uud state',
          'b': r'$\mathbf{(b)}$  uud (lowest state found)',
          'c': r'$\mathbf{(c)}$  ud0',
          'd': r'$\mathbf{(d)}$  in-AFM1',
          'e': r'$\mathbf{(e)}$  in-AFM2'}
SUB = {'a': (r'two Cr$_2$N slabs, perspective; arrows $\propto m$' if args.persp else
             r'view along a $\sqrt{3}$ supercell axis; c vertical'),
       'b': r'$\sqrt{3}\times\sqrt{3}$ (K): up–up–down per plane',
       'c': r'$\sqrt{3}\times\sqrt{3}$: one sublattice non-magnetic',
       'd': '2×1 stripe; ' + xn_text('d').replace('cross-N pairs: ', 'cross-N: '),
       'e': '2×1 stripe; ' + xn_text('e').replace('cross-N pairs: ', 'cross-N: ')}
FIG_W, FIG_H = 7.0, 4.9
fig = plt.figure(figsize=(FIG_W, FIG_H))
ia, ea, _ = panels['a']
wa = 1.85                                                    # in
ax = fig.add_axes([0.005, 0.13, wa / FIG_W, 0.80])
ax.imshow(ia, extent=ea, interpolation='antialiased'); ax.axis('off')
if not args.persp:
    ax.set_xlim(ea[0], ea[1] + 2.6)
    for y, txt in LAYERS_A:
        ax.text(ea[1] + 0.2, y, txt, fontsize=6.5, color=MUTED, va='center', ha='left')
ax.set_title(TITLES['a'], fontsize=8, pad=3)
ax.text(0.5, -0.02, SUB['a'], transform=ax.transAxes, ha='center', va='top', fontsize=6.5, color=MUTED)
x0 = wa / FIG_W + 0.02
wpan, hpan = (1 - x0) / 2, 0.40
for k, key in enumerate('bcde'):
    col, row = k % 2, k // 2
    img, ext, _ = panels[key]
    ax = fig.add_axes([x0 + col * wpan, 0.545 - row * 0.425, wpan - 0.015, hpan - 0.06])
    ax.imshow(img, extent=ext, interpolation='antialiased'); ax.axis('off')
    ax.set_title(TITLES[key], fontsize=8, pad=2)
    ax.text(0.5, -0.02, SUB[key], transform=ax.transAxes, ha='center', va='top', fontsize=6.3, color=MUTED)
hl = [plt.Line2D([], [], marker='o', ls='', ms=6, mfc=UP, mec='none', label='Cr, spin up'),
      plt.Line2D([], [], marker='o', ls='', ms=6, mfc=DN, mec='none', label='Cr, spin down'),
      plt.Line2D([], [], marker='o', ls='', ms=6, mfc=ZERO, mec='none', label='Cr, no moment'),
      (plt.Line2D([], [], marker='o', ls='', ms=6, mfc=lighten(to_rgb(UP), 0.45), mec='none'),
       plt.Line2D([], [], marker='o', ls='', ms=6, mfc=lighten(to_rgb(DN), 0.45), mec='none')),
      plt.Line2D([], [], marker='o', ls='', ms=6.5, mfc=COL['Ga'], mec='none', label='Ga'),
      plt.Line2D([], [], marker='o', ls='', ms=4, mfc=COL['N'], mec='none', label='N'),
      plt.Line2D([], [], color=INK, lw=1.8, label='cross-N pair, antiparallel'),
      plt.Line2D([], [], color='#c8c8c8', lw=1.2, label='parallel / non-magnetic')]
from matplotlib.legend_handler import HandlerTuple
labels_hl = [h.get_label() if not isinstance(h, tuple) else 'lower Cr plane (b–e)' for h in hl]
fig.legend(handles=hl, labels=labels_hl, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)}, loc='lower center', ncol=4, frameon=False, fontsize=6.5, handletextpad=0.3,
           columnspacing=1.2, handlelength=1.4, bbox_to_anchor=(0.5, -0.005))
fig.savefig(args.out, dpi=DPI, facecolor='white')
fig.savefig(Path(args.out).with_suffix('.pdf'), dpi=DPI, facecolor='white')   # dpi: embedded renders are resampled at this resolution
print('wrote', args.out)
