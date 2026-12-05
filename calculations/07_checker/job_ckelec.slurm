#!/bin/bash
#SBATCH --job-name=ckelec
#SBATCH --partition=mpi
#SBATCH --qos=cpu
#SBATCH --account=c4139
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --output=slurm-%j.out

module load qe/7.5-cpu
BASE="$SLURM_SUBMIT_DIR"
for COMP in Cr2AlN Cr2GaN; do
    cd "$BASE/electronic/$COMP" || continue
    srun --input=none --mpi=pmix pw.x -nk 8 -inp scf.in > scf.out
    srun --input=none --mpi=pmix pw.x -nk 8 -inp nscf.in > nscf.out
    srun --input=none --mpi=pmix -n 8 dos.x -inp dos.in > dos.out
    srun --input=none --mpi=pmix -n 8 projwfc.x -inp projwfc.in > projwfc.out
done
