#!/usr/bin/env python3
"""Build a pw.x input from a template input, optionally taking the final geometry of a relaxation.

Standard library only (runs with the cluster's /usr/bin/python3 3.9 too).

  deck_from_relax.py TEMPLATE.in OUT.in [--geom RELAX.out] [--set key=value ...]
                     [--kpts "14 14 3"] [--scf] [--hubbard U]

--geom   take CELL_PARAMETERS / ATOMIC_POSITIONS from the last "Begin final coordinates" block of a
         vc-relax output (cell converted from alat units to angstrom); fails if the block is missing.
--set    replace (or add to the right namelist) a namelist variable, e.g. --set prefix="'X'".
--scf    calculation='scf' and drop the &IONS and &CELL namelists.
--hubbard U  replace any HUBBARD card with "HUBBARD (ortho-atomic)" and U Cr*-3d = U for every Cr species.
"""
import argparse
import re
import sys

BOHR = 0.529177210903
NAMELIST_OF = {'calculation': 'CONTROL', 'prefix': 'CONTROL', 'outdir': 'CONTROL', 'nstep': 'CONTROL', 'disk_io': 'CONTROL',
               'degauss': 'SYSTEM', 'conv_thr': 'ELECTRONS'}


def final_geometry(path):
    text = open(path).read()
    i = text.rfind('Begin final coordinates')
    j = text.rfind('End final coordinates')
    if i < 0 or j < i:
        sys.exit(f'{path}: no complete "Begin/End final coordinates" block (relaxation not converged?)')
    block = text[i:j].splitlines()
    cell, pos, mode = [], [], None
    alat = None
    for line in block:
        s = line.strip()
        if s.startswith('CELL_PARAMETERS'):
            mode = 'cell'
            m = re.search(r'alat\s*=\s*([0-9.]+)', s)
            if m:
                alat = float(m.group(1))
            elif 'angstrom' in s:
                alat = 1.0 / BOHR
            else:
                sys.exit(f'{path}: unexpected CELL_PARAMETERS header: {s}')
            continue
        if s.startswith('ATOMIC_POSITIONS'):
            if 'crystal' not in s:
                sys.exit(f'{path}: positions not in crystal units: {s}')
            mode = 'pos'
            continue
        if not s:
            continue
        if mode == 'cell' and len(cell) < 3:
            cell.append([float(x) * alat * BOHR for x in s.split()[:3]])
        elif mode == 'pos' and re.match(r'^[A-Z][A-Za-z0-9]*\s', s):
            pos.append(s.split()[:4])
    if len(cell) != 3 or not pos:
        sys.exit(f'{path}: could not parse the final geometry')
    return cell, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('template')
    ap.add_argument('out')
    ap.add_argument('--geom')
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--kpts')
    ap.add_argument('--scf', action='store_true')
    ap.add_argument('--hubbard', type=float)
    a = ap.parse_args()

    t = open(a.template).read()
    # split off the cards that follow the namelists
    k = t.index('ATOMIC_SPECIES')
    nml, cards = t[:k], t[k:]

    sets = dict(s.split('=', 1) for s in a.set)
    if a.scf:
        sets['calculation'] = "'scf'"
        nml = re.sub(r'&IONS.*?\n/\s*\n', '', nml, flags=re.S | re.I)
        nml = re.sub(r'&CELL.*?\n/\s*\n', '', nml, flags=re.S | re.I)
    for key, val in sets.items():
        pat = re.compile(rf'^(\s*){re.escape(key)}\s*=.*$', re.M)
        if pat.search(nml):
            nml = pat.sub(lambda m: f'{m.group(1)}{key} = {val}', nml, count=1)
        else:
            group = NAMELIST_OF.get(key, 'SYSTEM')
            nml = re.sub(rf'(&{group}\s*\n)', lambda m: m.group(1) + f'  {key} = {val}\n', nml, count=1, flags=re.I)

    species = re.search(r'ATOMIC_SPECIES\s*\n(.*?)(?=\n\s*(CELL_PARAMETERS|ATOMIC_POSITIONS|K_POINTS))', cards, re.S).group(1)
    names = [ln.split()[0] for ln in species.splitlines() if ln.strip()]

    if a.geom:
        cell, pos = final_geometry(a.geom)
        tmpl_pos = re.search(r'ATOMIC_POSITIONS.*?\n(.*?)(?=\n\s*K_POINTS)', cards, re.S).group(1)
        tmpl_names = [ln.split()[0] for ln in tmpl_pos.splitlines() if ln.strip()]
        if [p[0] for p in pos] != tmpl_names:
            sys.exit('species order of the relaxed geometry differs from the template')
        cell_txt = 'CELL_PARAMETERS angstrom\n' + ''.join(f'  {x:.10f} {y:.10f} {z:.10f}\n' for x, y, z in cell)
        pos_txt = 'ATOMIC_POSITIONS crystal\n' + ''.join(f'  {n} {x} {y} {z}\n' for n, x, y, z in pos)
        cards = re.sub(r'CELL_PARAMETERS.*?(?=ATOMIC_POSITIONS)', lambda m: cell_txt, cards, count=1, flags=re.S)
        cards = re.sub(r'ATOMIC_POSITIONS.*?(?=K_POINTS)', lambda m: pos_txt, cards, count=1, flags=re.S)

    if a.kpts:
        cards = re.sub(r'(K_POINTS automatic\s*\n)\s*[0-9 ]+\n', lambda m: m.group(1) + f'  {a.kpts} 0 0 0\n', cards, count=1)

    if a.hubbard is not None:
        cards = re.sub(r'HUBBARD.*\Z', '', cards, flags=re.S).rstrip() + '\n'
        crs = [n for n in names if n.startswith('Cr')]
        cards += 'HUBBARD (ortho-atomic)\n' + ''.join(f'  U {n}-3d {a.hubbard}\n' for n in crs)

    open(a.out, 'w').write(nml + cards)


if __name__ == '__main__':
    main()
