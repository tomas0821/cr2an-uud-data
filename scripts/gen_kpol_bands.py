#!/usr/bin/env python3
"""K-AF band structures (plan v3 claim C8), 2026-12-02. Writes inputs only; submitting is a separate, approved step.

Usage: gen_kpol_bands.py <Cr2AlN|Cr2GaN> [nbnd]

Builds calculations/11_kpol/electronic/<comp>/bands/bands.in from that compound's nscf.in (same cell, positions,
species and seeds). pw.x 'bands' then reads the converged scf charge density, which the job copies from ../tmp
without the nscf wavefunctions, so the DOS/PDOS outputs stay untouched.
Lessons from 2026-12-01/02:
  - cg bands stalled (in-AFM1, 148694), and the Cr2GaN K-AF Davidson nscf failed with 'too many bands not converged'.
  - What worked (148831): Davidson + extra empty bands (nbnd 200 for Cr2GaN) + conv_thr 1d-6 (ethr ~ 4e-10),
    on a CPU 'shared' node (32 ranks max per job; p-shared QOS).
Path: Gamma-M-K-Gamma-A-L-H-A in the reciprocal basis of the sqrt3 x sqrt3 cell (pseudo-hexagonal; the cell has
gamma ~119.5 deg, so the three M points differ by the ~1.7 % distortion. One representative M is plotted, as for
the 2x2x1 in-AFM1 bands). Eigenvalues are read from the XML afterwards (bands.x dies on these magnetic cells).
Also writes calculations/11_kpol/job_kpbands_<comp>_cpu.slurm.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KP = ROOT / 'calculations' / '11_kpol'
PATH = [((0.0, 0.0, 0.0), 40, 'G'), ((0.5, 0.0, 0.0), 23, 'M'), ((1 / 3, 1 / 3, 0.0), 46, 'K'),
        ((0.0, 0.0, 0.0), 15, 'G'), ((0.0, 0.0, 0.5), 40, 'A'), ((0.5, 0.0, 0.5), 23, 'L'),
        ((1 / 3, 1 / 3, 0.5), 46, 'H'), ((0.0, 0.0, 0.5), 1, 'A')]
NBND = {'Cr2AlN': 160, 'Cr2GaN': 200}      # occupied per spin: 108 / 138 (nelec 216 / 276)

comp = sys.argv[1]
nbnd = int(sys.argv[2]) if len(sys.argv) > 2 else NBND[comp]
src = KP / 'electronic' / comp / 'nscf.in'
t = src.read_text()
prefix = re.search(r"prefix = '([^']+)'", t).group(1)
t = re.sub(r"calculation = '[^']+'", "calculation = 'bands'", t)
t = re.sub(r"  occupations = '[^']+'\n", "  occupations = 'smearing'\n  smearing = 'marzari-vanderbilt'\n  degauss = 0.015\n", t)
t = re.sub(r"  nbnd = \d+\n", "", t)
t = t.replace("  nosym = .true.\n", f"  nosym = .true.\n  nbnd = {nbnd}\n")
t = re.sub(r"  diagonalization = '[^']+'\n", "", t)
t = re.sub(r"  conv_thr = [\d.dDeE+-]+\n", "  diagonalization = 'david'\n  conv_thr = 1.0d-6\n", t)
t = re.sub(r"  tprnfor = .true.\n", "", t)
kp = 'K_POINTS crystal_b\n%d\n' % len(PATH) + ''.join(
    '  %.7f %.7f %.7f %d  ! %s\n' % (*q, n, lab) for q, n, lab in PATH)
t = re.sub(r'K_POINTS automatic\n.*\n', kp, t)
for must in ("calculation = 'bands'", f'nbnd = {nbnd}', "diagonalization = 'david'", 'conv_thr = 1.0d-6',
             'crystal_b', "occupations = 'smearing'"):
    assert must in t, must
assert 'tetrahedra' not in t
d = KP / 'electronic' / comp / 'bands'
d.mkdir(parents=True, exist_ok=True)
(d / 'bands.in').write_text(t)

job = f"""#!/bin/bash
# K-AF bands for {comp} (gen_kpol_bands.py). CPU shared node: p-shared QOS allows at most 32 CPUs and 1 node per job.
#SBATCH --job-name=kpbands_{comp}
#SBATCH --partition=shared
#SBATCH --qos=cpu
#SBATCH --account=c4139
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%j.out
module purge
module load qe/7.5-cpu
export OMP_NUM_THREADS=1
BASE="$SLURM_SUBMIT_DIR"
cd "$BASE/electronic/{comp}/bands" || exit 1
mkdir -p tmp/{prefix}.save
# converged scf charge density + XML (+ PAW/UPF copies), without the nscf wavefunctions
for f in ../tmp/{prefix}.save/*; do case "${{f##*/}}" in wfc*|atomic_proj.xml) ;; *) cp -p "$f" tmp/{prefix}.save/ ;; esac; done
ls tmp/{prefix}.save/charge-density.dat tmp/{prefix}.save/data-file-schema.xml || exit 1
grep -q "JOB DONE" bands.out 2>/dev/null || srun --input=none --mpi=pmix -n 32 pw.x -nk 8 -inp bands.in > bands.out
echo "$(date) bands $(grep -c 'JOB DONE' bands.out) | not-converged warnings $(grep -c 'eigenvalues not converged' bands.out)"
"""
(KP / f'job_kpbands_{comp}_cpu.slurm').write_text(job)
print(f'{comp}: nbnd {nbnd}, {sum(n for _, n, _ in PATH[:-1]) + 1} k-points -> {d.relative_to(ROOT)}/bands.in, '
      f'job_kpbands_{comp}_cpu.slurm')
