"""Train the blue-cylinder push skill on another seed, with the task and reward of the registered one.

    experiments/scc/run.sh python experiments/scc/cylinder_seed.py 1
"""
import json
import sys

from rocky.brain.curiosity import REPO, RESULTS, train

entry = json.loads((RESULTS / "blue_cylinder.json").read_text())["learned"]["registered"]
seed = int(sys.argv[1])
print(train(REPO / "runs" / "curiosity" / f"push_blue_cylinder_seed{seed}_{entry['steps']}", entry["env_kwargs"],
            entry["reward_file"], entry["steps"], seed))
