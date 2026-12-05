#!/bin/bash
#SBATCH --job-name=max_phon
#SBATCH --partition=parallel
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --output=slurm-%A_%a.out

# Usage: sbatch --array=0-N job.slurm <runlist> <runs_per_task>
module load qe/7.5-cpu

BASE="$SLURM_SUBMIT_DIR"
LIST="$BASE/${1:?runlist required}"
RPT="${2:-4}"
for OFF in $(seq 1 "$RPT"); do
    LINE=$((RPT * SLURM_ARRAY_TASK_ID + OFF))
    RUN=$(sed -n "${LINE}p" "$LIST")
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    mpirun -np "$SLURM_NTASKS" pw.x -nk 2 -inp pw.in > pw.out
    rm -rf tmp
done
