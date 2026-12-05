#!/bin/bash
#SBATCH --job-name=ckph_missing_b_g
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%j.out
# GPU version of job_ckph_missing_b.slurm (moved off the full mpi partition 2026-12-01, user request).
# Environment = the validated qe/7.5-gpu recipe from mnse2 stage_c (job_g1_gpu.sh, benchmark 147486:
# GPU build reproduces the CPU build to 2e-7 Ry, forces within 6e-5 Ry/Bohr). One A100, one MPI rank,
# 8 OpenMP threads, -nk 1 -nd 1. Slurm's --gres sets CUDA_VISIBLE_DEVICES, so no gpu_bind.sh.
module purge
module load qe/7.5-gpu
source /opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/hpcx-init-ompi.sh && hpcx_load
export PMIX_INSTALL_PREFIX=$OPAL_PREFIX OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,smcuda
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
BASE="$SLURM_SUBMIT_DIR"
echo "$(date) host $(hostname)"; nvidia-smi -L
while read -r RUN; do
    [ -z "$RUN" ] && continue
    cd "$BASE/$RUN" || continue
    [ -f pw.out ] && grep -q "JOB DONE" pw.out && continue
    srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp pw.in > pw.out
    echo "$(date) $RUN: $(grep -m1 'GPU acceleration' pw.out) | $(grep -c '^!' pw.out) scf | $(grep -c 'JOB DONE' pw.out) done"
done < "$BASE/runs_ckph_missing_b.txt"
