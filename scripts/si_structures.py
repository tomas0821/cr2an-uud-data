#!/usr/bin/env python3
"""SI structure table + magnetic CIFs for every U = 0 magnetic state (plan v3 §4.3), 2026-12-02.

Usage: ~/.venvs/ia-libro/bin/python scripts/si_structures.py
  -> structures/relaxed_U0/<comp>_<state>.mcif (P1, with Cr moments; pymatgen CifWriter write_magmoms)
  -> structures/relaxed_U0/structure_table.csv, and a printed table

Every structure is the final frame of a vc-relax (PBE, U = 0, PSLibrary PAW, 70/560 Ry, MV 0.015 Ry); moments are QE's
sphere-integrated site moments from the last SCF of that run. No energies here: the cells and k-meshes differ, so the
energy landscape belongs in its own matched-mesh table (09_gate_checks / hull_kaf.py), not in this one.
Columns:
  a_eq   equivalent hexagonal a = sqrt(2 |a x b| / (sqrt3 m)), m = in-plane multiplicity of the cell (n_fu / 2)
  CrCr   in-plane nearest-neighbour Cr-Cr distances within a Cr layer, min-max (spread = in-plane distortion)
  Cr-N, Cr-A   bond-length ranges; |m_Cr| the distinct Cr moment magnitudes; M the net moment per cell
  SG     nuclear space group of the relaxed cell (spglib, symprec 2e-3 A, the size of the relaxation residuals). No magnetic space group is given on purpose:
         the runs are collinear without SOC, so the moment direction is undefined and an MSG (which depends on it)
         would be arbitrary; the proper classification of these states is a collinear spin group.
Experimental Cr2GaN reference for the volume check: a = 2.874 A, c = 12.756 A (Tong 2019, room-temperature Rietveld).
"""
import csv
from pathlib import Path

import numpy as np
import spglib
from ase.io import read
from ase.neighborlist import neighbor_list
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifWriter

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
OUT = ROOT / 'structures' / 'relaxed_U0'
EXP = {'Cr2GaN': (2.874, 12.756)}   # Tong 2019 room-temperature Rietveld refinement
STATES = [  # (label, run dir template)
    ('NM', '01_magnetic_screening/{c}_u0/nm'),
    ('FM', '01_magnetic_screening/{c}_u0/fm'),
    ('AFM-c', '01_magnetic_screening/{c}_u0/afm2'),
    ('in-AFM2', '01_magnetic_screening/{c}_u0/afmip'),
    ('in-AFM1', '06_referee/inplane/{c}/checker'),
    ('4x1 double stripe', '06_referee/inplane/{c}/dstripe'),
    ('K ferrimagnet', '08_gs_closure/kpoint/{c}/sdw_r0'),
    ('ud0', '08_gs_closure/kpoint/{c}/ud0_r0'),
    # uud: the kfaf relaxation (sign-flipped ferrimagnet start) keeps Cmcm exactly; polS is the same state and energy
    # (within 0.01 meV/f.u.) in an equivalent domain but carries a ~1.5 mA residual asymmetry (P2_1/m at symprec 1e-3)
    ('uud', '08_gs_closure/kpoint/{c}/kfaf'),
]
TAG = {'NM': 'NM', 'FM': 'FM', 'AFM-c': 'AFMc', 'in-AFM2': 'inAFM2', 'in-AFM1': 'inAFM1',
       '4x1 double stripe': 'dstripe', 'K ferrimagnet': 'Kferri', 'ud0': 'ud0', 'uud': 'uud'}


def rng(x, fmt='{:.3f}'):
    x = np.asarray(x)
    return fmt.format(x.min()) if np.ptp(x) < 5e-4 else (fmt + '-' + fmt).format(x.min(), x.max())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for comp in ('Cr2AlN', 'Cr2GaN'):
        A = 'Al' if 'Al' in comp else 'Ga'
        for label, tmpl in STATES:
            run = CALC / tmpl.format(c=comp)
            out = (run / 'pw.out').read_text(errors='ignore')
            if 'JOB DONE' not in out or 'End final coordinates' not in out:
                print(f'{comp} {label}: skipped (vc-relax not finished/converged: {run.relative_to(ROOT)})')
                continue
            at = read(run / 'pw.out', index=-1)
            try:
                mom = at.get_magnetic_moments()
            except Exception:
                mom = np.zeros(len(at))
            nfu = len(at) / 4
            cell = at.cell
            area = np.linalg.norm(np.cross(cell[0], cell[1]))
            a_eq = np.sqrt(2 * area / (np.sqrt(3) * nfu / 2))
            c = np.linalg.norm(cell[2])
            vfu = at.get_volume() / nfu
            gamma = at.cell.cellpar()[5]
            sym = np.array(at.get_chemical_symbols())
            i, j, dv = neighbor_list('ijD', at, 3.4)
            d = np.linalg.norm(dv, axis=1)
            crcr = d[(sym[i] == 'Cr') & (sym[j] == 'Cr') & (np.abs(dv[:, 2]) < 0.3)]
            crn = d[(sym[i] == 'Cr') & (sym[j] == 'N') & (d < 2.4)]
            cra = d[(sym[i] == 'Cr') & (sym[j] == A) & (d < 3.2)]
            mcr = np.abs(mom[sym == 'Cr'])
            mags = sorted({round(float(m), 2) for m in mcr})
            M = float(mom.sum())
            nuc = spglib.get_symmetry_dataset((at.cell[:], at.get_scaled_positions(), at.numbers), symprec=2e-3)
            sg = f'{nuc.international} ({nuc.number})'
            dv_exp = ''
            if comp in EXP:
                ae, ce = EXP[comp]
                dv_exp = f'{100 * (vfu / (np.sqrt(3) / 2 * ae ** 2 * ce / 2) - 1):+.1f}'
            # magnetic CIF (P1); the collinear moments are written along z by convention (no SOC: direction undefined)
            s = AseAtomsAdaptor.get_structure(at)
            s.add_site_property('magmom', [float(m) for m in mom])
            fn = OUT / f'{comp}_{TAG[label]}.mcif'
            CifWriter(s, write_magmoms=True).write_file(fn)
            row = {'compound': comp, 'state': label, 'source_run': str(run.relative_to(ROOT)), 'natoms': len(at),
                   'nfu': nfu, 'a_eq_A': round(a_eq, 4), 'c_A': round(c, 4), 'gamma_deg': round(gamma, 2),
                   'V_fu_A3': round(vfu, 3), 'dV_vs_exp_pct': dv_exp, 'CrCr_inplane_A': rng(crcr),
                   'CrN_A': rng(crn), f'CrA_A': rng(cra), 'abs_m_Cr_uB': ' / '.join(f'{m:.2f}' for m in mags),
                   'M_cell_uB': round(M, 2), 'nuclear_SG': sg, 'mcif': fn.name}
            rows.append(row)
    hdr = ['compound', 'state', 'nfu', 'a_eq_A', 'c_A', 'gamma_deg', 'V_fu_A3', 'dV_vs_exp_pct', 'CrCr_inplane_A',
           'CrN_A', 'CrA_A', 'abs_m_Cr_uB', 'M_cell_uB', 'nuclear_SG']
    print(' | '.join(hdr))
    for r in rows:
        print(' | '.join(str(r[h]) for h in hdr))
    with open(OUT / 'structure_table.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'\n{len(rows)} structures -> {OUT.relative_to(ROOT)}/')


if __name__ == '__main__':
    main()
