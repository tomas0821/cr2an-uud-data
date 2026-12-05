#!/usr/bin/env python3
"""K-point ferrimagnetic planes stacked antiparallel across N ("kfaf"), 2026-12-01 ~19:10.

The relaxed Cr2AlN polS state (gen_kpol2_screen.py) turned out to be, plane by plane, an up-up-down-like K-point
pattern (+1.19, +1.19, -1.69) whose partner plane across N is the time-reversed copy -> compensated overall.
That is the K-ferrimagnet of the first K screen (sdw/uud, net moment) with antiparallel coupling across N, the same
across-N preference that makes in-AFM1 beat in-AFM2. The first K screen never tried that sign flip (its r0/r1
registries only shifted colours). Here: start from each compound's relaxed K-ferri geometry (sdw_r0) and flip the
spin seeds of the Cr planes with z > 0.5 (one plane of each slab):
    z < 0.5:  colour 0 +0.4 (CrP), colours 1,2 -0.2 (CrQ)      z > 0.5:  colour 0 -0.4 (CrR), colours 1,2 +0.2 (CrS)
vc-relax, production settings, k 7x7x2. Output 08_gs_closure/kpoint/<comp>/kfaf.
"""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
KP = ROOT / 'calculations' / '08_gs_closure' / 'kpoint'
src = (ROOT / 'scripts' / 'gen_kpol2_screen.py').read_text()
ns = {'__file__': str(ROOT / 'scripts' / 'gen_kpol2_screen.py')}
exec(src.split('JOB = (KP')[0], ns)                     # reuse final_block() and vc_relax() helpers
final_block, vc_relax_tmpl = ns['final_block'], ns['vc_relax']
SEED = {'CrP': 0.4, 'CrQ': -0.2, 'CrR': -0.4, 'CrS': 0.2}
ns['SPEC'] = {v: k for k, v in SEED.items()}           # vc_relax() builds seeds as {label: key/7}; override below


def vc_relax(prefix, labels, cell, frac):
    txt = vc_relax_tmpl(prefix, labels, cell, frac)
    species = list(dict.fromkeys(labels))
    lines = [f'  starting_magnetization({i}) = {SEED[s]}' for i, s in enumerate(species, 1) if s in SEED]
    txt = re.sub(r'(  starting_magnetization\(\d+\) = [-\d.]+\n)+', '\n'.join(lines) + '\n', txt)
    return txt


JOB = (KP / 'job_kpol2_Cr2AlN_gpu.slurm').read_text()
for comp in ('Cr2AlN', 'Cr2GaN'):
    cell, lab, frac = final_block(KP / comp / 'sdw_r0' / 'pw.out')
    z = frac[:, 2] % 1.0
    new = []
    for l, zz in zip(lab, z):
        if l == 'Cr1':
            new.append('CrP' if zz < 0.5 else 'CrR')
        elif l == 'Cr3':
            new.append('CrQ' if zz < 0.5 else 'CrS')
        else:
            new.append(l)
    assert {s: new.count(s) for s in SEED} == {'CrP': 2, 'CrQ': 4, 'CrR': 2, 'CrS': 4}, new
    d = KP / comp / 'kfaf'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'pw.in').write_text(vc_relax(f'{comp}_kfaf', new, cell, frac))
    name = f'kfaf_{comp}'
    (KP / f'runs_{name}.txt').write_text(f'{comp}/kfaf\n')
    (KP / f'job_{name}_gpu.slurm').write_text(JOB.replace('kpol2_Cr2AlN', name))
    print(name)
