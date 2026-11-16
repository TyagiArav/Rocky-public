#!/bin/bash -l
# After the firmup array finishes: score every run on the held-out set and write one summary per reward.
#   qsub -P rlvn -N rk_summary -o runs/logs/scc -l h_rt=01:00:00 experiments/scc/firmup_summary.sh
#$ -j y
#$ -cwd
cut -d" " -f1,2 experiments/scc/firmup_tasks.txt | sort -u | while read -r label path; do
    seeds=$(awk -v l="$label" '$1==l{print $3}' experiments/scc/firmup_tasks.txt | tr "\n" " ")
    experiments/scc/run.sh python -m rocky.learn.confirm --name push_rewards_firmup_$label \
        --reward "$label=$path" --seeds $seeds --parallel 1
done
