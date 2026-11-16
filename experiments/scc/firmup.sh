#!/bin/bash -l
# Array job: one line of firmup_tasks.txt (label, reward file, seed) per task, 1M steps, one core.
#   qsub -P rlvn -N rk_firmup -t 1-40 -o runs/logs/scc -l h_rt=06:00:00 experiments/scc/firmup.sh
# Afterwards experiments/scc/firmup_summary.sh writes the per-reward summaries from the finished runs.
#$ -j y
#$ -cwd
read -r label path seed < <(sed -n "${SGE_TASK_ID}p" experiments/scc/firmup_tasks.txt)
exec experiments/scc/run.sh python -m rocky.learn.confirm --name push_rewards_firmup_$label \
    --reward "$label=$path" --seeds "$seed" --parallel 1
