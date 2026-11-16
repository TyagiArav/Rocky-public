#!/bin/bash -l
# SCC job wrapper: runs a command inside the repo's environment on one core.
#   qsub -P rlvn -N name -o runs/logs/scc -l h_rt=04:00:00 experiments/scc/run.sh python -m rocky.learn.train ...
#$ -j y
#$ -cwd
module load python3/3.12.4
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=${MUJOCO_GL:-egl}  # nodes have no display; EGL renders offscreen (osmesa crashes)
export PATH="$PWD/.venv/bin:$PATH"
echo "host $(hostname) | $(lscpu | grep 'Model name' | sed 's/.*: *//') | start $(date)"
"$@"
status=$?
echo "end $(date) status $status"
exit $status
