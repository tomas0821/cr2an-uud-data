#!/bin/bash
#SBATCH --job-name=max_screen
#SBATCH --partition=serial
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --output=slurm-%A_%a.out

# QOS caps submissions at 20 jobs -> each array task runs several configs sequentially.
# Usage: sbatch --array=0-N job.slurm [runlist.txt] [runs_per_task]
module load qe/7.5-cpu

BASE="$SLURM_SUBMIT_DIR"
LIST="$BASE/${1:-runs.txt}"
RPT="${2:-2}"
for OFF in $(seq 1 "$RPT"); do
    LINE=$((RPT * SLURM_ARRAY_TASK_ID + OFF))
    RUN=$(sed -n "${LINE}p" "$LIST")
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    mpirun -np "$SLURM_NTASKS" pw.x -nk 4 -inp pw.in > pw.out
done
