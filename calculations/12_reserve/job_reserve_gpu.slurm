#!/bin/bash
# GPU version of job_reserve.slurm (2026-12-05, user OK): the two U = 1.5 uud single points moved off shared
# once A100s freed up. First DFT+U run on the GPU build in this project.
# Submit from the campaign root: sbatch --job-name=NAME --time=LIMIT --export=ALL,RUN=<dir>[,FROM_RELAX=1] 12_reserve/job_reserve_gpu.slurm
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH --output=slurm-%x-%j.out
module purge
module load qe/7.5-gpu
source /opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/hpcx-init-ompi.sh && hpcx_load
export PMIX_INSTALL_PREFIX=$OPAL_PREFIX OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,smcuda
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
ROOT="$SLURM_SUBMIT_DIR"
cd "$ROOT/$RUN" || exit 1
echo "$(date) host $(hostname) run $RUN"
if [ -n "$FROM_RELAX" ]; then
  comp=$(basename "$(dirname "$PWD")")
  /usr/bin/python3 -I "$ROOT/12_reserve/deck_from_relax.py" ../uud_relax/pw.in pw.in --geom ../uud_relax/pw.out --scf \
    --kpts "14 14 3" --set "prefix='${comp}_uud_u15_sp'" --set "disk_io='nowf'" --hubbard 1.5 || exit 1
fi
grep -q "JOB DONE" pw.out 2>/dev/null && { echo "already done"; exit 0; }
srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp pw.in > pw.out
echo "$(date) $(grep -m1 'GPU acceleration' pw.out)"
grep -q "JOB DONE" pw.out || { echo "$(date) pw.x did not finish"; exit 1; }
echo "$(date) done: $(grep '^!' pw.out | tail -1)"
