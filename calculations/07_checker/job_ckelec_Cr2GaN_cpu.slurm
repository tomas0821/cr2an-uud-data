#!/bin/bash
# Cr2GaN in-AFM1 DOS rerun (2026-12-02, user OK). The Aug nscf (job 119886 era) failed with 'too many bands are not
# converged', so its DOS was dos.x on the smeared SCF data (invalid). Recipe of 148831 / 148980: Davidson,
# nbnd 268 (= 1.46 x nelec/2, same headroom as K-AF Cr2GaN 200/138), conv_thr 1d-6. dos.x only (no PDOS needed).
# shared partition QOS p-shared caps jobs at 32 cpus / 1 node. scf already done (Aug, same QE 7.5 format).
#SBATCH --job-name=ckelec_Cr2GaN_cpu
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
ulimit -s unlimited
BASE="$SLURM_SUBMIT_DIR"
echo "$(date) host $(hostname)"
cd "$BASE/electronic/Cr2GaN"
grep -q "JOB DONE" scf.out 2>/dev/null || { echo "scf.out missing or unfinished"; exit 1; }
grep -q "JOB DONE" nscf.out 2>/dev/null || srun --input=none --mpi=pmix -n 32 pw.x -nk 8 -inp nscf.in > nscf.out
grep -q "JOB DONE" nscf.out || { echo "$(date) nscf failed"; exit 1; }
srun --input=none --mpi=pmix -n 8 dos.x -inp dos.in > dos.out
echo "$(date) nscf $(grep -c 'JOB DONE' nscf.out) dos $(grep -c 'JOB DONE' dos.out) | not-converged warnings $(grep -c 'eigenvalues not converged' nscf.out)"
