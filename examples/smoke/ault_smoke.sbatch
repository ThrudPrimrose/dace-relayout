#!/bin/bash -l
# Copyright 2026 ETH Zurich and the relayout authors.
#SBATCH -A g34
#SBATCH -p long
#SBATCH -w ault18
#SBATCH -t 00:30:00
#SBATCH --mem=0
#SBATCH -N 1
#SBATCH -n 2
#SBATCH -J relayout-smoke
#SBATCH -o relayout-smoke-%j.out
#SBATCH -e relayout-smoke-%j.err

set -euo pipefail
module load openmpi/4.1.1
export OMP_NUM_THREADS=8
export PATH="$HOME/tools/cc/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/tools/cc/lib64:$HOME/tools/cc/lib:${LD_LIBRARY_PATH:-}"

cd /scratch/ybudanaz/relayout-smoke

python3 -m venv venv
. venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet numpy mpi4py pydantic

echo "=== numpy/mpi4py"
python -c 'import numpy, mpi4py; print(numpy.__version__, mpi4py.__version__)'

echo "=== gather vs bulk"
srun -n 2 --cpu-bind=cores python gather_vs_bulk.py --cells 4096 --levels 90 --reps 50 --warmup 10 | tee mpi.csv

echo "=== compile icon_vt_layout"
gcc -O3 -march=native -fopenmp -DREAL=double icon_vt_layout.c -o vt_fp64
gcc -O3 -march=native -fopenmp -DREAL=float icon_vt_layout.c -o vt_fp32
gcc -O3 -march=native -fopenmp -DREAL=_Float16 icon_vt_layout.c -o vt_fp16

echo "=== icon_vt_layout"
for dt in fp64 fp32 fp16; do
  ./vt_$dt 131072 90 131072 15 2> vt_$dt.err | tee vt_$dt.csv
  tail -n 1 vt_$dt.err
done

echo "DONE"
