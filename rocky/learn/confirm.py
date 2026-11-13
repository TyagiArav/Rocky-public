"""Confirmation runs: train fixed reward files on fresh seeds and score them on the held-out set.

No Gemini calls. Used to check that a gap between two rewards holds on seeds that played no part in
choosing them.

    uv run python -m rocky.learn.confirm --name push_rewards_confirm --seeds 5 6 7 8 9 \
        --reward oneshot=experiments/results/push_rewards_3seed/B_oneshot/rewards/reward_0.py \
        --reward video_rev4=experiments/results/push_rewards_3seed/D_iter_video/rewards/reward_4.py
"""

from __future__ import annotations

import argparse

import numpy as np

from rocky.learn.experiment import REPO, Experiment, _write_json


def run(name: str, rewards: dict[str, str], seeds: list[int], steps: int = 1_000_000, parallel: int = 5,
        results_root=None, runs_root=None) -> dict:
    exp = Experiment(dict(name=name, base_config="experiments/configs/push_manual.yaml", seeds=seeds,
                          full_steps=steps, parallel=parallel, success_threshold=0.5),
                     results_root=results_root, runs_root=runs_root)
    for label, path in rewards.items():
        if not (REPO / path).is_file():
            raise ValueError(f"no reward file at {path}")
    # One job list so both rewards share the worker pool; scoring happens after all training.
    jobs = [dict(exp._job(f"{label}/seed{s}", path, steps, s), condition=label)
            for label, path in rewards.items() for s in seeds]
    exp.train(jobs)
    out = []
    for label, path in rewards.items():
        scores = [exp.score(j) for j in jobs if j["condition"] == label]
        sr = np.array([s["heldout_success"] for s in scores])
        out.append(dict(reward=label, reward_file=path, seeds=seeds, steps=steps,
                        heldout_success_per_seed=sr.tolist(), heldout_success_mean=float(sr.mean()),
                        heldout_success_std=float(sr.std()),
                        steps_to_threshold_per_seed=[s["steps_to_threshold"] for s in scores]))
    _write_json(exp.out / "summary.json", dict(rewards=out))
    lines = ["| Reward | Held-out success (mean ± sd) | Per seed |", "| --- | --- | --- |"]
    lines += [f"| {r['reward']} | {r['heldout_success_mean']:.0%} ± {r['heldout_success_std']:.0%} | "
              f"{', '.join(f'{x:.0%}' for x in r['heldout_success_per_seed'])} |" for r in out]
    (exp.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return dict(rewards=out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True, help="results folder name under experiments/results")
    p.add_argument("--reward", action="append", required=True, metavar="LABEL=PATH")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--parallel", type=int, default=5)
    a = p.parse_args(argv)
    run(a.name, dict(r.split("=", 1) for r in a.reward), a.seeds, a.steps, a.parallel)


if __name__ == "__main__":
    main()
