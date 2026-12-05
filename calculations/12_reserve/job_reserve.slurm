#!/bin/bash
# Reserve runs for the CCM referee response (2026-12-05, user OK: 9 jobs on shared, 32 cores each).
# Submit from the campaign root (/scratch/global/tomas.rojas_s/max_phase):
#   sbatch --job-name=NAME --time=LIMIT --export=ALL,RUN=<run dir relative to the root>[,FROM_RELAX=1] 12_reserve/job_reserve.slurm
# FROM_RELAX=1 builds pw.in (scf, 14x14x3, U=1.5) from ../uud_relax's final geometry before running.
#SBATCH --partition=shared
#SBATCH --qos=cpu
#SBATCH --account=c4139
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --mem=100G
#SBATCH --output=slurm-%x-%j.out
module purge
module load qe/7.5-cpu
export OMP_NUM_THREADS=1
ulimit -s unlimited
ROOT="$SLURM_SUBMIT_DIR"
cd "$ROOT/$RUN" || exit 1
echo "$(date) host $(hostname) run $RUN"
if [ -n "$FROM_RELAX" ]; then
  comp=$(basename "$(dirname "$PWD")")
  python3 -I "$ROOT/12_reserve/deck_from_relax.py" ../uud_relax/pw.in pw.in --geom ../uud_relax/pw.out --scf \
    --kpts "14 14 3" --set "prefix='${comp}_uud_u15_sp'" --set "disk_io='nowf'" --hubbard 1.5 || exit 1
fi
grep -q "JOB DONE" pw.out 2>/dev/null && { echo "already done"; exit 0; }
srun --input=none --mpi=pmix -n 32 pw.x -nk 8 -inp pw.in > pw.out
grep -q "JOB DONE" pw.out || { echo "$(date) pw.x did not finish"; exit 1; }
if grep -q "calculation *= *'vc-relax'" pw.in; then
  grep -q "End final coordinates" pw.out || { echo "$(date) relaxation not converged"; exit 1; }
fi
echo "$(date) done: $(grep '^!' pw.out | tail -1)"
