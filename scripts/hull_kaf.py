#!/usr/bin/env python3
"""Convex-hull distances of Cr2AlN / Cr2GaN with the final K-AF ground state (plan v3 claim C5, 2026-12-02).

Reproduces the Tier-1 hull table of calculations/06_referee/ANALYSIS_2026-08-01.md section 2 (which was computed
inline and never saved) and adds the K-AF rows. All runs are PBE U=0, PSLibrary PAW, 70/560 Ry, MV 0.015 Ry.
Every energy is the last '!' (final SCF) energy in pw.out.

Reference sets
  paper     : calculations/02_relax_formation only (July set: tetragonal AFM-[001] CrN, no Cr3Ga / Al3Cr)
  corrected : paper + 06_referee/hull (CrN AFM-[110]2 uudd, Cr3Ga NM/FM/AFM, Al3Cr NM/FM, eps-Cr2N AFM variants);
              the hull picks the lowest entry per composition.
Compound ground states, per f.u.
  AFM-ip    : 01_magnetic_screening/screening_results.csv (published July state)
  in-AFM1   : 06_referee/inplane/<comp>/checker (2x2x1, 8 f.u., k 6x6x2)
  K-AF      : 08_gs_closure/kpoint/<comp>/polS (sqrt3 x sqrt3, 6 f.u., k 7x7x2); kfaf is the same state (< 0.01 meV/f.u.)
  K-AF(dense): in-AFM1 energy shifted by the dense matched-mesh K-AF - in-AFM1 margin (09_gate_checks, 12x12x3 vs
              14x14x3) at sigma 0.015 / 0.010 / 0.005, as a cross-check on the production-mesh difference.
The hull is built from the references only; targets are placed against it with allow_negative=True, so a negative
distance means below the hull (stable), by that amount.

Usage: ~/.venvs/ia-libro/bin/python scripts/hull_kaf.py   -> prints the table, writes calculations/11_kpol/hull_kaf.csv
"""
import csv
import re
from pathlib import Path

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
RY_EV = 13.605693123
ATOMS_FU = 4


def last_energy_ry(run):
    es = re.findall(r'^!\s+total energy\s+=\s+([-\d.]+) Ry', (run / 'pw.out').read_text(errors='ignore'), re.M)
    assert es and 'JOB DONE' in (run / 'pw.out').read_text(errors='ignore'), run
    return float(es[-1])


def composition(run):
    """Cell composition from pw.in: species label -> element via the pseudopotential file name."""
    t = (run / 'pw.in').read_text()
    spec = re.search(r'ATOMIC_SPECIES\n((?:\s*\S+\s+[\d.]+\s+\S+\n)+)', t).group(1)
    el = {l.split()[0]: l.split()[2].split('.')[0].split('_')[0] for l in spec.strip().splitlines()}
    pos = re.search(r'ATOMIC_POSITIONS.*\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n?)+)', t).group(1)
    counts = {}
    for l in pos.strip().splitlines():
        e = el[l.split()[0]]
        counts[e] = counts.get(e, 0) + 1
    return Composition(counts)


def entry(run, name):
    return PDEntry(composition(run), last_energy_ry(run) * RY_EV, name=name)


paper = [entry(d, d.name) for d in sorted((CALC / '02_relax_formation').iterdir()) if (d / 'pw.out').is_file()]
extra = [entry(d, d.name) for d in sorted((CALC / '06_referee' / 'hull').iterdir()) if (d / 'pw.out').is_file()]
REFSETS = {'paper': paper, 'corrected': paper + extra}

afmip = {}
with open(CALC / '01_magnetic_screening' / 'screening_results.csv') as fh:
    for r in csv.DictReader(fh):
        if r['config'] == 'afmip' and r['group'].endswith('_u0'):
            afmip[r['group'].split('_')[0]] = float(r['E_Ry_per_fu']) * RY_EV


def per_fu(run):
    c = composition(run)
    nfu = c.num_atoms / ATOMS_FU
    return last_energy_ry(run) * RY_EV / nfu


targets = {}          # (comp, label) -> energy per f.u. (eV)
for comp in ('Cr2AlN', 'Cr2GaN'):
    targets[(comp, 'AFM-ip')] = afmip[comp]
    e_chk = per_fu(CALC / '06_referee' / 'inplane' / comp / 'checker')
    targets[(comp, 'in-AFM1')] = e_chk
    targets[(comp, 'K-AF')] = per_fu(CALC / '08_gs_closure' / 'kpoint' / comp / 'polS')
    for s in ('s15', 's10', 's05'):
        g = CALC / '09_gate_checks' / comp
        margin = per_fu(g / f'kpolS_{s}') - per_fu(g / f'checker_{s}')
        targets[(comp, f'K-AF(dense {s})')] = e_chk + margin

rows = []
print('Hull distance (meV/atom; negative = below the hull). Energies per f.u. relative to in-AFM1 in meV.\n')
print(f'{"compound":8s} {"state":17s} {"dE vs in-AFM1":>14s} {"paper refs":>11s} {"corrected":>10s}   decomposition (corrected)')
for (comp, label), e_fu in targets.items():
    els = {str(e) for e in Composition(comp).elements}
    t = PDEntry(Composition(comp), e_fu, name=f'{comp} {label}')
    out = {}
    for setname, refs in REFSETS.items():
        sub = [r for r in refs if {str(e) for e in r.composition.elements} <= els]
        pd_ = PhaseDiagram(sub)
        decomp, eh = pd_.get_decomp_and_e_above_hull(t, allow_negative=True)
        out[setname] = (eh * 1000, ' + '.join(f'{x.name}' for x in sorted(decomp, key=lambda x: x.name)))
    de = (e_fu - targets[(comp, 'in-AFM1')]) * 1000
    print(f'{comp:8s} {label:17s} {de:+14.1f} {out["paper"][0]:+11.1f} {out["corrected"][0]:+10.1f}   {out["corrected"][1]}')
    rows.append({'compound': comp, 'state': label, 'dE_vs_inAFM1_meV_fu': round(de, 2),
                 'Ehull_paper_meV_atom': round(out['paper'][0], 2),
                 'Ehull_corrected_meV_atom': round(out['corrected'][0], 2),
                 'facet_corrected': out['corrected'][1]})

dest = CALC / '11_kpol' / 'hull_kaf.csv'
with open(dest, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f'\nwritten {dest.relative_to(ROOT)}')
