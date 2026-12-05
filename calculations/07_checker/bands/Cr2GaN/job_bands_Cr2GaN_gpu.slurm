#!/bin/bash
#SBATCH --job-name=bands_Cr2GaN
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
# GPU recipe as 08_gs_closure/job_*_gpu.slurm (validated mnse2 setup): 1 A100, 1 rank x 8 threads, -nk 1 -nd 1.
module purge
module load qe/7.5-gpu
source /opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/hpcx-init-ompi.sh && hpcx_load
export PMIX_INSTALL_PREFIX=$OPAL_PREFIX OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,smcuda
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
BASE="$SLURM_SUBMIT_DIR"
echo "$(date) host $(hostname)"; nvidia-smi -L
cd "$BASE"
grep -q "JOB DONE" scf.out 2>/dev/null || \
srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp scf.in > scf.out
srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp bands.in > bands.out
echo "$(date) scf: $(grep -c 'JOB DONE' scf.out) bands: $(grep -c 'JOB DONE' bands.out)"

