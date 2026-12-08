"""Does a learned correction on top of a stored plan beat the plan when the table is disturbed? Sim only.

    uv run python scripts/on_request/residual.py train slide --steps 600000     # learn the correction (SAC)
    uv run python scripts/on_request/residual.py score slide                    # the held-out setups of disturb.py
    uv run python scripts/on_request/residual.py score slide --policy <zip>

The plan (from data/skills/plans.json, picked by a word of its command) runs as written while a small policy shifts the
gripper tip sideways by up to 2.5 cm, four times a second (rocky/learn/residual.py). Training: the plan's own unshifted
runs fill the learner's memory first (the demonstrations), then SAC learns from the fixed goal checks' verdict at the
end of each run, on practice setups that are nudged 80% of the time. Scoring uses the same 200 held-out setups, nudges
and seeds as scripts/on_request/disturb.py, so the numbers sit beside disturb.json's. Success is the fixed checks with
no arm-table contact. Writes experiments/results/on_request/residual/<word>/. No Gemini calls.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import disturb as D  # noqa: E402

OUT = D.OUT / "residual"
VALIDATION_SEED = 60_000  # setups the policy is picked on; the held-out ones are only used to score
TRAIN_SEED = 90_000


def pick(word: str):
    from rocky.brain import author as A

    entries = A.library_entries()
    k = next(i for i, e in enumerate(entries) if word in e["command"].lower())
    return k, entries[k]


def _run(job):
    entry, kw, configs, policy = job
    from rocky.brain import author as A
    from rocky.learn import residual as R

    decide = R.load_policy(policy) if policy not in (None, "zero") else (lambda obs: np.zeros(2)) if policy == "zero" else None
    env = A._env(kw)
    goal = (entry["goal"], tuple(entry.get("beyond") or []))
    return [R.run_with_policy(env, entry["plan"], goal, c, decide) for c in configs]


def run_all(pool, entry, kw, configs, policy) -> list[dict]:
    n = max(1, pool._max_workers)
    parts = list(pool.map(_run, [(entry, kw, configs[i::n], policy) for i in range(n) if configs[i::n]]))
    out = [None] * len(configs)
    for i, part in enumerate(parts):
        out[i::n] = part
    return out


def setups(pool, k, entry, kw, n, seed, disturb_seed):
    """(calm setups, the same setups nudged), as disturb.py makes them."""
    from rocky.brain import author as A
    from rocky.skills import plan as P

    goal = (entry["goal"], tuple(entry.get("beyond") or []))
    configs = A.make_configs(n, seed, kw)
    calm = A.practise(entry["plan"], goal, configs, kw, pool, detail=False)
    target = P.first_object(entry["plan"], [o["name"] for o in entry["objects"]])
    return configs, D.disturbed("nudge", configs, calm, target, kw, disturb_seed + k)


def train(a) -> int:
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from rocky.learn import residual as R

    k, entry = pick(a.word)
    kw = D.env_kwargs(entry)
    out = OUT / a.word
    out.mkdir(parents=True, exist_ok=True)
    n_envs = max(1, (os.cpu_count() or 4) - 2)
    torch.set_num_threads(2)
    venv = SubprocVecEnv([partial(R.make_env, entry, kw, TRAIN_SEED + a.seed * 1000 + i) for i in range(n_envs)])
    model = SAC("MlpPolicy", venv, learning_rate=3e-4, buffer_size=1_000_000, batch_size=512, gamma=0.98, tau=0.01, train_freq=1,
                gradient_steps=max(1, n_envs // 2), learning_starts=0, ent_coef="auto_0.05", policy_kwargs=dict(net_arch=[256, 256]),
                seed=a.seed, device="cpu", verbose=0)
    with torch.no_grad():  # start as the plan: the policy's first answers are almost no shift
        model.actor.mu.weight.mul_(0.01)
        model.actor.mu.bias.zero_()
    log = []

    # the demonstrations: the plan's own runs, shift zero, successes and failures alike
    obs = venv.reset()
    zeros = np.zeros((n_envs, 2), dtype=np.float32)
    done_eps, wins = 0, 0
    while done_eps < a.demos:
        nxt, rew, done, infos = venv.step(zeros)
        real_next = nxt.copy()
        for i, d in enumerate(done):
            if d:
                real_next[i] = infos[i]["terminal_observation"]
                done_eps += 1
                wins += int(infos[i]["is_success"])
        model.replay_buffer.add(obs, real_next, zeros, rew, done, infos)
        obs = nxt
    print(f"demonstrations: {done_eps} runs of the plan as written, {wins / done_eps:.0%} passed, {model.replay_buffer.size() * n_envs} decisions stored", flush=True)
    model._last_obs = obs

    with ProcessPoolExecutor(max_workers=n_envs) as pool:
        _, val = setups(pool, k, entry, kw, a.val_n, VALIDATION_SEED, D.DISTURB_SEED + 500)
        base = float(np.mean([e["success"] for e in run_all(pool, entry, kw, val, None)]))
        print(f"validation, plan as written: {base:.1%}", flush=True)
        log.append(dict(steps=0, validation=base))
        best, t0, done_steps = base, time.time(), 0
        while done_steps < a.steps:
            model.learn(total_timesteps=a.eval_every, reset_num_timesteps=False, progress_bar=False)
            done_steps += a.eval_every
            model.save(out / "last.zip")
            eps = run_all(pool, entry, kw, val, str(out / "last.zip"))
            score = float(np.mean([e["success"] for e in eps]))
            log.append(dict(steps=done_steps, validation=score, contact_runs=sum(e["arm_table_contacts"] > 0 for e in eps),
                            minutes=round((time.time() - t0) / 60, 1)))
            if score > best:
                best = score
                model.save(out / "policy.zip")
            print(f"{done_steps:>8d} decisions  validation {score:.1%}  best {best:.1%}  {log[-1]['minutes']} min", flush=True)
            (out / "training.json").write_text(json.dumps(dict(command=entry["command"], seed=a.seed, demos=a.demos, validation_n=a.val_n,
                                                               plan_as_written=base, curve=log), indent=1))
    venv.close()
    return 0


def score(a) -> int:
    from rocky.brain import author as A

    k, entry = pick(a.word)
    kw = D.env_kwargs(entry)
    out = OUT / a.word
    policy = a.policy or str(out / "policy.zip")
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 1)) as pool:
        calm, nudged = setups(pool, k, entry, kw, a.n, A.HELDOUT_SEED, D.DISTURB_SEED)
        goal = (entry["goal"], tuple(entry.get("beyond") or []))
        rows = {}
        for world, configs in (("calm", calm), ("nudge", nudged)):
            rows[world] = dict(
                as_written=D.stats(A.practise(entry["plan"], goal, configs, kw, pool, detail=False)),
                with_checks=D.stats(A.practise(entry["plan"], goal, configs, kw, pool, detail=False, check=True)),
                zero_shift=D.stats(run_all(pool, entry, kw, configs, "zero")))
            eps = run_all(pool, entry, kw, configs, policy)
            rows[world]["learned"] = dict(D.stats(eps), mean_largest_shift_cm=round(float(np.mean([e["largest_shift_cm"] for e in eps])), 2),
                                          shim_rejections=int(sum(e["shim_rejections"] for e in eps)))
            for name, r in rows[world].items():
                print(f"{world:5s} {name:11s} {r['success']:.1%}  contact runs {r['runs_with_arm_table_contact']}  {r['mean_seconds']:.1f} s", flush=True)
    (out / "score.json").write_text(json.dumps(dict(command=entry["command"], n=a.n, policy=str(Path(policy).relative_to(REPO)) if Path(policy).is_relative_to(REPO) else policy,
                                                    heldout_seed=A.HELDOUT_SEED, disturb_seed=D.DISTURB_SEED, rows=rows), indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("word")
    t.add_argument("--steps", type=int, default=600_000)
    t.add_argument("--eval-every", type=int, default=50_000)
    t.add_argument("--demos", type=int, default=600)
    t.add_argument("--val-n", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("word")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--policy")
    a = ap.parse_args(argv)
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1)  # kill -USR1 <pid> prints where a stuck run is
    return train(a) if a.cmd == "train" else score(a)


if __name__ == "__main__":
    sys.exit(main())
