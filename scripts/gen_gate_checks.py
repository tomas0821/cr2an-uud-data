#!/usr/bin/env python3
"""Gate-A robustness check + Cr2GaN band structure (2026-12-01, after the WP2A interim results).

calculations/09_gate_checks/<comp>/<state>_<smear>/pw.in   single-point SCFs on the RELAXED geometries:
    state  checker  in-AFM1, 32-atom 2x2x1 cell (06_referee/inplane/<comp>/checker), dense k 12x12x3
           kferri   K-point up-down-down state, 24-atom sqrt3 cell (08_gs_closure/kpoint/<comp>/sdw_r0), dense k 14x14x3
    smear  s15 (degauss 0.015 Ry, production) and s10 (0.010 Ry)
  Both dense meshes are ~2x the production linear density (6x6x2 and 7x7x2) and equal to each other within 2 %
  (k spacing |b|/24 vs |b|/(14*sqrt3) = |b|/24.2), so the K-vs-checker energy difference is compared on a matched
  footing; the s10 pair measures the smearing sensitivity seen in the July convergence table (+-3 meV/f.u.).
  Everything else is the production input (copied from the source pw.in; only calculation, cell, positions,
  K_POINTS, degauss and prefix change), so the magnetic seeds are the ones that produced each state.

calculations/07_checker/bands/Cr2GaN/{scf.in,bands.in}   in-AFM1 bands along G-M-K-G-A of the 2x2x1 cell
  (scf copied from 07_checker/electronic/Cr2GaN/scf.in; pw.x 'bands', nbnd 240; the GPU module has pw.x only, so the
  eigenvalues are read from the XML afterwards, as in July).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALC = ROOT / 'calculations'
OUT = CALC / '09_gate_checks'
BOHR = 0.529177210903

STATES = {'checker': ('06_referee/inplane/{c}/checker', (12, 12, 3)),
          'kferri': ('08_gs_closure/kpoint/{c}/sdw_r0', (14, 14, 3))}
SMEAR = {'s15': 0.015, 's10': 0.010}


def final_geometry(pw_out):
    text = pw_out.read_text(errors='ignore')
    blk = text.split('Begin final coordinates')[-1].split('End final coordinates')[0]
    m = re.search(r'CELL_PARAMETERS \((angstrom|alat=\s*([\d.]+))\)\n((?:.*\n){3})', blk)
    scale = 1.0 if m.group(1) == 'angstrom' else float(m.group(2)) * BOHR
    cell = [[float(x) * scale for x in l.split()] for l in m.group(3).strip().splitlines()]
    m = re.search(r'ATOMIC_POSITIONS \(crystal\)\n((?:\s*\S+(?:\s+[-\d.Ee+]+){3}.*\n)+)', blk)
    rows = [r.split()[:4] for r in m.group(1).strip().splitlines()]
    return cell, rows


def scf_input(src_in, cell, rows, kmesh, degauss, prefix):
    t = src_in.read_text()
    t = re.sub(r"calculation = '[^']+'", "calculation = 'scf'", t)
    t = re.sub(r"prefix = '[^']+'", f"prefix = '{prefix}'", t)
    t = re.sub(r"degauss = [\d.]+", f"degauss = {degauss}", t)
    t = re.sub(r"&IONS\n/\n", "", t)
    t = re.sub(r"&CELL\n(?:.*\n)*?/\n", "", t)
    cell_s = "CELL_PARAMETERS angstrom\n" + "\n".join("  %.10f %.10f %.10f" % tuple(v) for v in cell) + "\n"
    t = re.sub(r"CELL_PARAMETERS angstrom\n(?:.*\n){3}", cell_s, t)
    pos_s = "ATOMIC_POSITIONS crystal\n" + "\n".join(f"  {r[0]}  {r[1]} {r[2]} {r[3]}" for r in rows) + "\n"
    t = re.sub(r"ATOMIC_POSITIONS crystal\n(?:\s*\S+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\n)+", pos_s, t)
    t = re.sub(r"K_POINTS automatic\n.*\n", f"K_POINTS automatic\n  {kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0\n", t)
    assert "vc-relax" not in t and "&CELL" not in t
    return t


GPU_JOB = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%j.out
# GPU recipe as 08_gs_closure/job_*_gpu.slurm (validated mnse2 setup): 1 A100, 1 rank x 8 threads, -nk 1 -nd 1.
module purge
module load qe/7.5-gpu
source /opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/hpcx-init-ompi.sh && hpcx_load
export PMIX_INSTALL_PREFIX=$OPAL_PREFIX OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,smcuda
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
BASE="$SLURM_SUBMIT_DIR"
echo "$(date) host $(hostname)"; nvidia-smi -L
{body}
"""
LOOP = """while read -r RUN; do
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    [ -f pw.out ] && grep -q "JOB DONE" pw.out && continue
    srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp pw.in > pw.out
    echo "$(date) $RUN: $(grep -m1 'GPU acceleration' pw.out) | $(grep -c 'JOB DONE' pw.out) done"
done < "$BASE/runs_{name}.txt"
"""

for comp in ('Cr2AlN', 'Cr2GaN'):
    runs = []
    for state, (src, kmesh) in STATES.items():
        sdir = CALC / src.format(c=comp)
        cell, rows = final_geometry(sdir / 'pw.out')
        for tag, dg in SMEAR.items():
            d = OUT / comp / f'{state}_{tag}'
            d.mkdir(parents=True, exist_ok=True)
            (d / 'pw.in').write_text(scf_input(sdir / 'pw.in', cell, rows, kmesh, dg, f'{comp}_{state}_{tag}'))
            runs.append(f'{comp}/{state}_{tag}')
    name = f'gate_{comp}'
    (OUT / f'runs_{name}.txt').write_text("\n".join(runs) + "\n")
    (OUT / f'job_{name}_gpu.slurm').write_text(GPU_JOB.format(name=name, body=LOOP.format(name=name)))
    print(name, runs)

# --- Cr2GaN in-AFM1 band structure
B = CALC / '07_checker' / 'bands' / 'Cr2GaN'
B.mkdir(parents=True, exist_ok=True)
scf = (CALC / '07_checker' / 'electronic' / 'Cr2GaN' / 'scf.in').read_text()
scf = scf.replace("prefix = 'Cr2GaN_ck'", "prefix = 'Cr2GaN_ckb'")
(B / 'scf.in').write_text(scf)
bands = re.sub(r"calculation = 'scf'", "calculation = 'bands'", scf)
bands = re.sub(r"  tstress = \.true\.\n  tprnfor = \.true\.\n", "", bands)
bands = bands.replace("  nspin = 2\n", "  nspin = 2\n  nbnd = 240\n")
# Davidson stops with "too many bands are not converged" for this non-SCF run (job 148692, as in July 32872);
# use cg, which July's electronic chain also fell back to.
bands = re.sub(r"&ELECTRONS\n", "&ELECTRONS\n  diago_full_acc = .true.\n  diagonalization = 'cg'\n", bands)
path = ("K_POINTS crystal_b\n5\n"
        "  0.0000000 0.0000000 0.0 40  ! G\n"
        "  0.5000000 0.0000000 0.0 23  ! M\n"
        "  0.3333333 0.3333333 0.0 46  ! K\n"
        "  0.0000000 0.0000000 0.0 15  ! G\n"
        "  0.0000000 0.0000000 0.5 1   ! A\n")
bands = re.sub(r"K_POINTS automatic\n.*\n", path, bands)
assert "calculation = 'bands'" in bands and "crystal_b" in bands
(B / 'bands.in').write_text(bands)
body = """cd "$BASE"
grep -q "JOB DONE" scf.out 2>/dev/null || \\
srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp scf.in > scf.out
srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp bands.in > bands.out
echo "$(date) scf: $(grep -c 'JOB DONE' scf.out) bands: $(grep -c 'JOB DONE' bands.out)"
"""
(B / 'job_bands_Cr2GaN_gpu.slurm').write_text(GPU_JOB.format(name='bands_Cr2GaN', body=body))
print('bands deck:', B)

# --- 2026-12-01 13:50: the up-down-zero K state (ud0_r0) came out lowest for Cr2AlN; dense-k check for it too,
# per compound once its relaxation has finished (same 14x14x3 mesh and smearings as kferri).
for comp in ('Cr2AlN', 'Cr2GaN'):
    sdir = CALC / '08_gs_closure' / 'kpoint' / comp / 'ud0_r0'
    if not (sdir / 'pw.out').exists() or 'JOB DONE' not in (sdir / 'pw.out').read_text(errors='ignore'):
        continue
    runs = []
    cell, rows = final_geometry(sdir / 'pw.out')
    for tag, dg in SMEAR.items():
        d = OUT / comp / f'kud0_{tag}'
        d.mkdir(parents=True, exist_ok=True)
        (d / 'pw.in').write_text(scf_input(sdir / 'pw.in', cell, rows, (14, 14, 3), dg, f'{comp}_kud0_{tag}'))
        runs.append(f'{comp}/kud0_{tag}')
    name = f'gate_ud0_{comp}'
    (OUT / f'runs_{name}.txt').write_text("\n".join(runs) + "\n")
    (OUT / f'job_{name}_gpu.slurm').write_text(GPU_JOB.format(name=name, body=LOOP.format(name=name)))
    print(name, runs)

# --- 2026-12-01 15:30: Cr2GaN ud0 came out +5..+7 meV/f.u. above in-AFM1 on the production mesh, and in Cr2AlN going
# from degauss 0.015 to 0.010 moved ud0 - checker by -7 meV/f.u. -> add a third smearing (0.005 Ry) for the
# checker and ud0 states of both compounds, for a sigma -> 0 extrapolation of the ud0 - checker difference.
S05 = 0.005
smear_runs = {'Cr2AlN': [], 'Cr2GaN': []}
for comp in ('Cr2AlN', 'Cr2GaN'):
    for state, src, kmesh in (('checker', f'06_referee/inplane/{comp}/checker', (12, 12, 3)),
                              ('kud0', f'08_gs_closure/kpoint/{comp}/ud0_r0', (14, 14, 3))):
        sdir = CALC / src
        if 'JOB DONE' not in (sdir / 'pw.out').read_text(errors='ignore'):
            continue
        cell, rows = final_geometry(sdir / 'pw.out')
        d = OUT / comp / f'{state}_s05'
        d.mkdir(parents=True, exist_ok=True)
        (d / 'pw.in').write_text(scf_input(sdir / 'pw.in', cell, rows, kmesh, S05, f'{comp}_{state}_s05'))
        smear_runs[comp].append(f'{comp}/{state}_s05')
# Cr2GaN: ud0 at s15/s10 first (the decisive pair), then the s05 pair; Cr2AlN: the s05 pair only
jobs = {'gate_s_Cr2GaN': [r for r in ('Cr2GaN/kud0_s15', 'Cr2GaN/kud0_s10') if (OUT / r / 'pw.in').exists()]
        + smear_runs['Cr2GaN'],
        'gate_s_Cr2AlN': smear_runs['Cr2AlN']}
for name, runs in jobs.items():
    if not runs:
        continue
    (OUT / f'runs_{name}.txt').write_text("\n".join(runs) + "\n")
    (OUT / f'job_{name}_gpu.slurm').write_text(GPU_JOB.format(name=name, body=LOOP.format(name=name)))
    print(name, runs)
