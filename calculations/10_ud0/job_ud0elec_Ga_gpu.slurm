#!/bin/bash
#SBATCH --job-name=ud0elec_Ga
#SBATCH --partition=gpu
#SBATCH --account=c5071
#SBATCH --qos=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
# validated qe/7.5-gpu recipe (mnse2 stage_c g1): 1 A100, 1 rank x 8 OpenMP threads, -nk 1 -nd 1
module purge
module load qe/7.5-gpu
source /opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/hpcx-init-ompi.sh && hpcx_load
export PMIX_INSTALL_PREFIX=$OPAL_PREFIX OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,smcuda
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
BASE="$SLURM_SUBMIT_DIR"
echo "$(date) host $(hostname)"; nvidia-smi -L
cd "$BASE/electronic/Cr2GaN"
grep -q "JOB DONE" scf.out 2>/dev/null || srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp scf.in > scf.out
grep -q "JOB DONE" nscf.out 2>/dev/null || srun --input=none --mpi=pmix -n 1 --cpus-per-task=8 pw.x -nk 1 -nd 1 -inp nscf.in > nscf.out
# dos.x / projwfc.x are only in the CPU build: leave the HPC-X Open MPI environment and switch modules
hpcx_unload 2>/dev/null; unset OPAL_PREFIX PMIX_INSTALL_PREFIX OMPI_MCA_pml OMPI_MCA_btl
module purge; module load qe/7.5-cpu; export OMP_NUM_THREADS=1
ulimit -s unlimited   # projwfc.x segfaulted (forrtl 174) in partialdos with the default stack, job 148701
srun --input=none --mpi=pmix -n 8 --cpus-per-task=1 dos.x -inp dos.in > dos.out
srun --input=none --mpi=pmix -n 8 --cpus-per-task=1 projwfc.x -inp projwfc.in > projwfc.out
echo "$(date) scf $(grep -c 'JOB DONE' scf.out) nscf $(grep -c 'JOB DONE' nscf.out) dos $(grep -c 'JOB DONE' dos.out) projwfc $(grep -c 'JOB DONE' projwfc.out)"
