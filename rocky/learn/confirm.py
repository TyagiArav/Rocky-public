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


def write_oneshots(name: str, n: int, gemini_mode: str | None = None) -> list[str]:
    """Ask Gemini for `n` more independent one-shot rewards (same prompt, a new nonce each).

    They show how much one-shot rewards differ from each other, which is the baseline a revised
    reward has to beat. Saved under experiments/results/<name>/rewards/oneshot_<k>.py.
    """
    from rocky.brain.gemini import GeminiClient
    from rocky.learn.reward_loop import oneshot_prompt, write_reward

    client = GeminiClient.from_config(mode=gemini_mode)
    d = REPO / "experiments" / "results" / name / "rewards"
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in range(1, n + 1):
        path = d / f"oneshot_{k}.py"
        if not path.exists():
            w = write_reward(client, oneshot_prompt(100), tag=f"{name}/oneshot_{k}", nonce=f"resample{k}")
            if not w.ok:
                raise RuntimeError(f"one-shot reward {k} failed validation on every attempt: {w.attempts}")
            path.write_text(w.source)
            _write_json(d / f"oneshot_{k}.meta.json", dict(
                validation_failures=w.validation_failures, attempts=w.attempts, cost_usd=w.cost_usd,
                reasoning=w.reasoning, sandbox=w.sandbox.to_dict() if w.sandbox else None))
        paths.append(str(path.relative_to(REPO)))
    return paths


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True, help="results folder name under experiments/results")
    p.add_argument("--reward", action="append", metavar="LABEL=PATH")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--parallel", type=int, default=5)
    p.add_argument("--write-oneshots", type=int, metavar="N", help="only ask Gemini for N fresh one-shot rewards")
    p.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    a = p.parse_args(argv)
    if a.write_oneshots:
        print("\n".join(write_oneshots(a.name, a.write_oneshots, a.gemini_mode)))
        return
    if not a.reward or not a.seeds:
        p.error("--reward and --seeds are required")
    run(a.name, dict(r.split("=", 1) for r in a.reward), a.seeds, a.steps, a.parallel)


if __name__ == "__main__":
    main()
