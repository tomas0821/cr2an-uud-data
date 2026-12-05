#!/usr/bin/env python3
"""Dense-mesh / smearing checks for a relaxed polarized-node K state (pol_anti or pol_para, gen_kpol_screen.py).

Usage: gen_kpol_checks.py <Cr2AlN|Cr2GaN> <pol_anti|pol_para>

Single-point SCFs on the relaxed geometry, 14x14x3 (same matched mesh as the kferri / kud0 checks in
09_gate_checks), at degauss 0.015 / 0.010 / 0.005 Ry, so the result compares directly with the existing
checker_s15/s10/s05 and kud0_s15/s10/s05 points. One GPU job per SCF (1 h 30 min limit, so each can backfill
alongside other users' multi-GPU reservations). Writes calculations/09_gate_checks/<comp>/k<variant>_<s>/ and
job_k<variant>_<comp>_<s>_gpu.slurm + runs_*.txt; prints the job names.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
OUT = CALC / '09_gate_checks'
BOHR = 0.529177210903
SMEAR = {'s15': 0.015, 's10': 0.010, 's05': 0.005}


def final_geometry(pw_out):
    text = pw_out.read_text(errors='ignore')
    assert 'JOB DONE' in text, f'{pw_out} not finished'
    blk = text.split('Begin final coordinates')[-1].split('End final coordinates')[0]
    m = re.search(r'CELL_PARAMETERS \((angstrom|alat=\s*([\d.]+))\)\n((?:.*\n){3})', blk)
    scale = 1.0 if m.group(1) == 'angstrom' else float(m.group(2)) * BOHR
    cell = [[float(x) * scale for x in l.split()] for l in m.group(3).strip().splitlines()]
    m = re.search(r'ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)', blk)
    return cell, [r.split()[:4] for r in m.group(1).strip().splitlines()]


def scf_input(src_in, cell, rows, degauss, prefix):
    t = src_in.read_text()
    t = re.sub(r"calculation = '[^']+'", "calculation = 'scf'", t)
    t = re.sub(r"prefix = '[^']+'", f"prefix = '{prefix}'", t)
    t = re.sub(r"degauss = [\d.]+", f"degauss = {degauss}", t)
    t = re.sub(r"&IONS\n/\n", "", t)
    t = re.sub(r"&CELL\n(?:.*\n)*?/\n", "", t)
    t = re.sub(r"CELL_PARAMETERS angstrom\n(?:.*\n){3}",
               "CELL_PARAMETERS angstrom\n" + "\n".join("  %.10f %.10f %.10f" % tuple(v) for v in cell) + "\n", t)
    t = re.sub(r"ATOMIC_POSITIONS crystal\n(?:\s*\S+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\n)+",
               "ATOMIC_POSITIONS crystal\n" + "\n".join(f"  {r[0]}  {r[1]} {r[2]} {r[3]}" for r in rows) + "\n", t)
    t = re.sub(r"K_POINTS automatic\n.*\n", "K_POINTS automatic\n  14 14 3 0 0 0\n", t)
    assert "vc-relax" not in t and "&CELL" not in t and "14 14 3" in t
    return t


JOB = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%j.out
module purge
module load qe/7.5-gpu
source /opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/hpcx-init-ompi.sh && hpcx_load
export PMIX_INSTALL_PREFIX=$OPAL_PREFIX OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,smcuda
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
BASE="$SLURM_SUBMIT_DIR"
while read -r RUN; do
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    [ -f pw.out ] && grep -q "JOB DONE" pw.out && continue
    srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp pw.in > pw.out
    echo "$(date) $RUN: $(grep -m1 'GPU acceleration' pw.out) | $(grep -c 'JOB DONE' pw.out) done"
done < "$BASE/runs_{name}.txt"
"""

comp, variant = sys.argv[1], sys.argv[2]
src = CALC / '08_gs_closure' / 'kpoint' / comp / variant
cell, rows = final_geometry(src / 'pw.out')
for tag, dg in SMEAR.items():
    run = f'{comp}/k{variant}_{tag}'
    d = OUT / run
    d.mkdir(parents=True, exist_ok=True)
    (d / 'pw.in').write_text(scf_input(src / 'pw.in', cell, rows, dg, f'{comp}_k{variant}_{tag}'))
    name = f'k{variant}_{comp}_{tag}'
    (OUT / f'runs_{name}.txt').write_text(run + '\n')
    (OUT / f'job_{name}_gpu.slurm').write_text(JOB.format(name=name))
    print(name)
