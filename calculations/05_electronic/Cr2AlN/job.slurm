#!/bin/bash
#SBATCH --job-name=max_elec_Cr2AlN
#SBATCH --partition=serial
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --output=slurm-%j.out

module load qe/7.5-cpu
cd "$SLURM_SUBMIT_DIR"

mpirun -np 16 pw.x -nk 4 -inp scf.in > scf.out || exit 1
mpirun -np 16 pw.x -nk 4 -inp nscf.in > nscf.out || exit 1
mpirun -np 16 dos.x -inp dos.in > dos_run.out
mpirun -np 16 projwfc.x -inp projwfc.in > projwfc_run.out
mpirun -np 16 pw.x -nk 4 -inp bands.in > bands.out || exit 1
mpirun -np 16 bands.x -inp bands_up.in > bands_up_run.out
mpirun -np 16 bands.x -inp bands_dw.in > bands_dw_run.out
