#!/bin/bash
#SBATCH --job-name=dos_fix
#SBATCH --partition=mpi
#SBATCH --qos=cpu
#SBATCH --account=c4139
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --output=slurm-%j.out

module load qe/7.5-cpu
BASE="$SLURM_SUBMIT_DIR"
for COMP in Cr2AlN Cr2GaN; do
    cd "$BASE/../05_electronic/$COMP" || exit 1
    srun --input=none --mpi=pmix -n 8 dos.x -inp "$BASE/dos_fix/$COMP/dos.in" > dos_wide.out
    srun --input=none --mpi=pmix -n 8 projwfc.x -inp "$BASE/dos_fix/$COMP/projwfc.in" > projwfc_wide.out
done
