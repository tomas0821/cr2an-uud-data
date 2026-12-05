#!/bin/bash
# Cr2GaN K-AF DOS/PDOS on a CPU shared node (2026-12-02, user OK): the GPU queue was blocked behind other jobs.
# shared partition QOS p-shared caps jobs at 32 cpus / 1 node.
# scf is already done (GPU build, same QE 7.5 format); this runs the Davidson nbnd=200 nscf, then dos.x + projwfc.x.
#SBATCH --job-name=kpelec_Cr2GaN_cpu
#SBATCH --partition=shared
#SBATCH --qos=cpu
#SBATCH --account=c4139
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
module purge
module load qe/7.5-cpu
export OMP_NUM_THREADS=1
ulimit -s unlimited   # projwfc.x segfaulted (forrtl 174) in partialdos with the default stack, job 148701
BASE="$SLURM_SUBMIT_DIR"
echo "$(date) host $(hostname)"
cd "$BASE/electronic/Cr2GaN"
grep -q "JOB DONE" scf.out 2>/dev/null || { echo "scf.out missing or unfinished"; exit 1; }
grep -q "JOB DONE" nscf.out 2>/dev/null || srun --input=none --mpi=pmix -n 32 pw.x -nk 8 -inp nscf.in > nscf.out
grep -q "JOB DONE" nscf.out || { echo "$(date) nscf failed"; exit 1; }
srun --input=none --mpi=pmix -n 8 dos.x -inp dos.in > dos.out
srun --input=none --mpi=pmix -n 8 projwfc.x -inp projwfc.in > projwfc.out
echo "$(date) nscf $(grep -c 'JOB DONE' nscf.out) dos $(grep -c 'JOB DONE' dos.out) projwfc $(grep -c 'JOB DONE' projwfc.out)"
