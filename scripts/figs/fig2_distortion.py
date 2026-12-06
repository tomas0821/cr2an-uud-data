#!/usr/bin/env python3
"""Manuscript Fig. 2 (chosen 2026-12-05 from the Fig. 1 options): the predicted Cmcm distortion and Cr buckling of uud
Cr2GaN, exaggerated.

Ideal reference: the relaxed kfaf cell made hexagonal at the same area and mean orientation (c unchanged), in-plane
fractional coordinates rounded to multiples of 1/3, each Cr plane flattened to its mean height. Shown geometry:
ideal + X * (relaxed - ideal), cell likewise. (a) top view of one Cr2N slab with the distorted (solid) and hexagonal
(dashed) sqrt3 x sqrt3 cells; (b) side view along a sqrt3 supercell vector of one slab, Cr buckling exaggerated.

Run: LD_LIBRARY_PATH=~/.venvs/structviz/syslib/root/usr/lib/x86_64-linux-gnu \\
     ~/.venvs/structviz/bin/python scripts/figs/fig2_distortion.py figures/fig2_distortion.png
"""
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from PIL import Image
from ovito.data import DataCollection
from ovito.pipeline import Pipeline, StaticSource
from ovito.vis import Viewport, TachyonRenderer, VectorVis

OUT = Path(sys.argv[1])
X = 8.0                                            # exaggeration factor
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'calculations/08_gs_closure/kpoint/Cr2GaN/kfaf/pw.out'
BOHR = 0.529177210903
UP, DN, UPD, DND = '#d95f02', '#7570b3', '#8f3d00', '#433d85'
COL = {'Ga': '#c9b38f', 'N': '#2f4f7f'}
RAD = {'Cr': 0.46, 'Ga': 0.58, 'N': 0.28}
INK, MUTED = '#1f2328', '#59636e'
TMP = Path(tempfile.mkdtemp(prefix='ovito_dist_'))
for _f in (Path.home() / '.local/share/fonts/arial').glob('arial*.ttf'):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({'font.size': 8, 'font.family': 'Arial', 'text.color': INK, 'pdf.fonttype': 42,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
                     'mathtext.bf': 'Arial:bold', 'mathtext.default': 'regular'})


def read_state(pw_out):
    text = Path(pw_out).read_text(errors='ignore')
    blk = text.split('Begin final coordinates')[-1].split('End final coordinates')[0]
    m = re.search(r'CELL_PARAMETERS \((angstrom|alat=\s*([\d.]+))\)\n((?:.*\n){3})', blk)
    scale = 1.0 if m.group(1) == 'angstrom' else float(m.group(2)) * BOHR
    cell = np.array([[float(x) for x in l.split()] for l in m.group(3).strip().splitlines()]) * scale
    m = re.search(r'ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)', blk)
    rows = [r.split() for r in m.group(1).strip().splitlines()]
    labels = [r[0] for r in rows]
    frac = np.array([[float(x) for x in r[1:4]] for r in rows])
    last = text.split('Magnetic moment per site')[-1].splitlines()[1:1 + len(labels)]
    mom = np.array([float(l.split('magn=')[1].split()[0]) for l in last])
    return cell, labels, frac, mom


cell, lab, frac, mom = read_state(SRC)
el = np.array([re.match(r'[A-Z][a-z]?', l).group(0) for l in lab])
# ---- ideal hexagonal reference ----
a1, a2, c = cell
area = np.linalg.norm(np.cross(a1, a2))
L = np.sqrt(2 * area / np.sqrt(3))
t1, t2 = np.arctan2(a1[1], a1[0]), np.arctan2(a2[1], a2[0])
t1i = (t1 + t2 - np.radians(120)) / 2
cell_i = np.array([[L * np.cos(t1i), L * np.sin(t1i), 0], [L * np.cos(t1i + np.radians(120)), L * np.sin(t1i + np.radians(120)), 0], c])
f = frac.copy()
f[:, 2] = np.where(f[:, 2] > 0.5, f[:, 2] - 1.0, f[:, 2])           # slab around z = 0 kept whole
fi = f.copy()
fi[:, :2] = np.round(f[:, :2] * 3) / 3
cr = el == 'Cr'
for s in (1, -1):                                                    # flatten each Cr plane of the z~0 slab
    sel = cr & (np.sign(f[:, 2]) == s) & (np.abs(f[:, 2]) < 0.15)
    fi[sel, 2] = f[sel, 2].mean()
f = fi + (f - fi) - np.round(f - fi)                                 # same periodic image as the ideal site
dist = 100 * (np.linalg.norm(a1) / np.linalg.norm(a2) - 1)
slab = np.abs(f[:, 2]) < 0.15
crs = slab & cr
big = crs & (np.abs(mom) > np.abs(mom[crs]).mean())
dz = np.abs(f[:, 2] * c[2])
buck = dz[big].mean() - dz[crs & ~big].mean()
print(f'|a1|/|a2| - 1 = {dist:.2f} %, gamma = {np.degrees(np.arccos(a1 @ a2 / np.linalg.norm(a1) / np.linalg.norm(a2))):.2f} deg; '
      f'buckling (large-|m| Cr farther from N) = {buck:.3f} A; exaggeration x{X:g}')
cell_x = cell_i + X * (cell - cell_i)
P_i, P_a = fi @ cell_i, f @ cell
P_x = P_i + X * (P_a - P_i)


def replicate(P, cellv, n):
    out, idx = [], []
    for i in range(-1, n - 1):
        for j in range(-1, n - 1):
            out.append(P + i * cellv[0] + j * cellv[1]); idx.append(np.arange(len(P)))
    return np.vstack(out), np.concatenate(idx)


def render(pos, els, mu, d, up, px_w, name, half, radii, arrows=False):
    d = np.asarray(d, float); d /= np.linalg.norm(d)
    upv = np.asarray(up, float); upv -= (upv @ d) * d; upv /= np.linalg.norm(upv)
    center = pos.mean(0)
    data = DataCollection()
    p = data.create_particles(count=len(pos))
    p.create_property('Position', data=pos)
    p.create_property('Color', data=[to_rgb(UP if m_ > 0 else DN) if e == 'Cr' else to_rgb(COL[e]) for e, m_ in zip(els, mu)])
    p.create_property('Radius', data=radii)
    if arrows:
        for sign, pname, shade in ((1, 'Spin up', UPD), (-1, 'Spin down', DND)):
            v = np.zeros((len(pos), 3)); s_ = (els == 'Cr') & (np.sign(mu) == sign)
            v[s_, 2] = mu[s_] * 0.9
            pr = p.create_property(pname, data=v)
            pr.vis = VectorVis(alignment=VectorVis.Alignment.Center, width=0.12, color=to_rgb(shade),
                               shading=VectorVis.Shading.Normal)
    pipe = Pipeline(source=StaticSource(data=data)); pipe.add_to_scene()
    vp = Viewport(type=Viewport.Type.Ortho, camera_dir=tuple(d), camera_pos=tuple(center - 80 * d), fov=half[1])
    vp.camera_up = tuple(upv)
    size = (int(px_w), int(round(px_w * half[1] / half[0])))
    rend = TachyonRenderer(ambient_occlusion=True, ambient_occlusion_brightness=0.85, ambient_occlusion_samples=16,
                           antialiasing_samples=9, shadows=False, direct_light_intensity=0.85)
    fn = TMP / f'{name}.png'
    vp.render_image(size=size, filename=str(fn), background=(1, 1, 1), alpha=True, renderer=rend)
    pipe.remove_from_scene()
    return np.asarray(Image.open(fn).convert('RGBA')), center


# ---- (a) top view of the slab, exaggerated ----
Ps, ids = replicate(P_x[slab], cell_x, 3)
es, ms = el[slab][ids], mom[slab][ids]
rad = np.array([RAD['Cr'] * (0.62 + 0.38 * min(abs(m_), 1.9) / 1.9) if e == 'Cr' else RAD[e] for e, m_ in zip(es, ms)])
upper = Ps[:, 2] > 0
keep_a = upper | (es == 'N')                                         # upper Cr plane + N (clean in-plane pattern)
ha = (6.4, 5.6)
ctr_a = np.r_[(cell_x[0] + cell_x[1])[:2] / 2, 0]
q = Ps - ctr_a
win = keep_a & (np.abs(q[:, 0]) < ha[0] + 0.6) & (np.abs(q[:, 1]) < ha[1] + 0.6)
img_a, cen_a = render(Ps[win], es[win], ms[win], (0, 0, -1), (0, 1, 0), 1400, 'a', ha, rad[win])

# ---- (b) side view along a1 of one slab, exaggerated ----
Pb, idb = replicate(P_x[slab], cell_x, 3)
eb, mb = el[slab][idb], mom[slab][idb]
view = cell_x[0] / np.linalg.norm(cell_x[0])
r_b = np.cross(view, [0, 0, 1.0])
xs = Pb @ r_b
xr = (P_x[crs] @ r_b)
wb = (xs > xr.min() - 0.3 - np.linalg.norm(cell_x[1]) * 0.5) & (xs < xr.max() + 0.3 + np.linalg.norm(cell_x[1]) * 0.5)
radb = np.array([RAD['Cr'] * (0.62 + 0.38 * min(abs(m_), 1.9) / 1.9) if e == 'Cr' else RAD[e] for e, m_ in zip(eb, mb)])
hb = (7.0, 3.0)
img_b, cen_b = render(Pb[wb], eb[wb], mb[wb], view, (0, 0, 1), 1600, 'b', hb, radb[wb], arrows=True)

# ---- compose ----
fig = plt.figure(figsize=(7.0, 3.3))
axa = fig.add_axes([0.01, 0.1, 0.43, 0.78])
axa.imshow(img_a, extent=[-ha[0], ha[0], -ha[1], ha[1]]); axa.axis('off')
for cv, sty, colr, lw in ((cell_i, (0, (3, 2)), MUTED, 0.9), (cell_x, '-', INK, 1.1)):
    o = np.r_[ctr_a[:2] - (cv[0] + cv[1])[:2] / 2] - cen_a[:2]
    corners = np.array([o, o + cv[0][:2], o + cv[0][:2] + cv[1][:2], o + cv[1][:2], o])
    axa.plot(corners[:, 0], corners[:, 1], ls=sty, color=colr, lw=lw)
axa.set_title(rf'$\mathbf{{(a)}}$  in-plane distortion ($\times${X:g})', fontsize=8.5, loc='left')
axa.text(0.5, -0.04, rf'upper Cr plane and N; {dist:.1f}% length difference of the $\sqrt{{3}}$ cell vectors' '\n'
         'solid: uud cell, dashed: hexagonal cell of equal area', transform=axa.transAxes, ha='center', va='top',
         fontsize=6.5, color=MUTED)
axb = fig.add_axes([0.5, 0.1, 0.49, 0.78])
axb.imshow(img_b, extent=[-hb[0], hb[0], -hb[1], hb[1]]); axb.axis('off')
axb.set_anchor('N'); axa.set_anchor('N')
axb.set_title(rf'$\mathbf{{(b)}}$  Cr buckling ($\times${X:g})', fontsize=8.5, loc='left')
axb.text(0.5, -0.06, rf'one Cr$_2$N slab viewed along a $\sqrt{{3}}$ cell vector; the large-moment Cr' '\n'
         rf'sits {buck:.3f} $\AA$ farther from the N plane (shown $\times${X:g}); arrows $\propto m$',
         transform=axb.transAxes, ha='center', va='top', fontsize=6.5, color=MUTED)
h = [plt.Line2D([], [], marker='o', ls='', ms=6, mfc=UP, mec='none', label='Cr, spin up'),
     plt.Line2D([], [], marker='o', ls='', ms=6, mfc=DN, mec='none', label='Cr, spin down'),
     plt.Line2D([], [], marker='o', ls='', ms=4, mfc=COL['N'], mec='none', label='N')]
fig.legend(handles=h, loc='lower right', ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.99, 0.0))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=600, facecolor='white')
fig.savefig(OUT.with_suffix('.pdf'), dpi=600, facecolor='white')
print('wrote', OUT)
