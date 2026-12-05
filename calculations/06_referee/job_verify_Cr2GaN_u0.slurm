#!/bin/bash
#SBATCH --job-name=verify_Cr2GaN_u0
#SBATCH --partition=mpi
#SBATCH --qos=cpu
#SBATCH --account=c4139
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --output=slurm-%j.out

module load qe/7.5-cpu
BASE="$SLURM_SUBMIT_DIR"
while read -r RUN; do
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    [ -f pw.out ] && grep -q "JOB DONE" pw.out && continue
    srun --input=none --mpi=pmix pw.x -nk 8 -inp pw.in > pw.out
done < "$BASE/runs_verify_Cr2GaN_u0.txt"
