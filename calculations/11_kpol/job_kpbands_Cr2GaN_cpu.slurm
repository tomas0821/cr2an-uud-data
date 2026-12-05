#!/bin/bash
# K-AF bands for Cr2GaN (gen_kpol_bands.py). CPU shared node: p-shared QOS allows at most 32 CPUs and 1 node per job.
#SBATCH --job-name=kpbands_Cr2GaN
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
cd "$BASE/electronic/Cr2GaN/bands" || exit 1
mkdir -p tmp/Cr2GaN_kpol.save
# converged scf charge density + XML (+ PAW/UPF copies), without the nscf wavefunctions
for f in ../tmp/Cr2GaN_kpol.save/*; do case "${f##*/}" in wfc*|atomic_proj.xml) ;; *) cp -p "$f" tmp/Cr2GaN_kpol.save/ ;; esac; done
ls tmp/Cr2GaN_kpol.save/charge-density.dat tmp/Cr2GaN_kpol.save/data-file-schema.xml || exit 1
grep -q "JOB DONE" bands.out 2>/dev/null || srun --input=none --mpi=pmix -n 32 pw.x -nk 8 -inp bands.in > bands.out
echo "$(date) bands $(grep -c 'JOB DONE' bands.out) | not-converged warnings $(grep -c 'eigenvalues not converged' bands.out)"
