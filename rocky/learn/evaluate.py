"""Score a policy on fixed push configurations with the independent success check.

    uv run python -m rocky.learn.evaluate runs/<run>/policy.zip
    uv run python -m rocky.learn.evaluate --make-heldout     # (re)write experiments/heldout.json

Success is `info["is_success"]` on the final step of each episode: block within
2 cm of the target at episode end. The reward plays no part.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np

import rocky.sim  # noqa: F401
from rocky.sim.push_env import DEFAULT_RANDOMIZATION

REPO = Path(__file__).resolve().parents[2]
HELDOUT_PATH = REPO / "experiments" / "heldout.json"
HELDOUT_SEED = 518_2026  # never used for training or validation
VALIDATION_SEED = 9_999

Policy = Callable[[np.ndarray], np.ndarray]


def make_configs(n: int, seed: int, env_id: str = "RockyPush-v0", env_kwargs: dict | None = None) -> list[dict]:
    """n fully pinned episode configs (block, target, size, mass, friction, arm start).

    `env_kwargs` matters only for task variants that change what is sampled (object shape, size ranges).
    """
    env = gym.make(env_id, **(env_kwargs or {}))
    rng = np.random.default_rng(seed)
    configs = []
    for _ in range(n):
        cfg = env.unwrapped.sample_config(rng)
        cfg["home_noise"] = (rng.uniform(-1, 1, 5) * DEFAULT_RANDOMIZATION["home_noise"]).tolist()
        configs.append(cfg)
    env.close()
    return configs


def load_heldout(path: Path = HELDOUT_PATH) -> list[dict]:
    return json.loads(Path(path).read_text())["configs"]


def run_episode(env: gym.Env, policy: Policy, config: dict) -> dict:
    obs, _ = env.reset(options={"config": config})
    total, done, info = 0.0, False, {}
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        total += reward
        done = terminated or truncated
    return dict(success=bool(info["is_success"]), final_dist=float(info["block_target_dist"]), ret=total)


def evaluate(policy: Policy, configs: list[dict], env: gym.Env | None = None, env_id: str = "RockyPush-v0",
             env_kwargs: dict | None = None) -> dict:
    own = env is None
    env = env or gym.make(env_id, **(env_kwargs or {}))
    episodes = [run_episode(env, policy, c) for c in configs]
    if own:
        env.close()
    return dict(
        success_rate=float(np.mean([e["success"] for e in episodes])),
        mean_final_dist=float(np.mean([e["final_dist"] for e in episodes])),
        mean_return=float(np.mean([e["ret"] for e in episodes])),
        n=len(episodes),
        episodes=episodes,
    )


def sb3_policy(model) -> Policy:
    return lambda obs: model.predict(obs, deterministic=True)[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("policy", nargs="?", help="saved SB3 SAC policy (.zip)")
    p.add_argument("--configs", type=Path, default=HELDOUT_PATH)
    p.add_argument("--out", type=Path, help="where to write results JSON (default: next to the policy)")
    p.add_argument("--make-heldout", action="store_true", help="write the held-out set and exit")
    p.add_argument("--n", type=int, default=50)
    args = p.parse_args(argv)

    if args.make_heldout:
        if args.configs.exists():
            raise SystemExit(f"{args.configs} already exists; delete it first if you really mean to replace it")
        args.configs.write_text(json.dumps(
            dict(env_id="RockyPush-v0", seed=HELDOUT_SEED, success_threshold_m=0.02,
                 configs=make_configs(args.n, HELDOUT_SEED)), indent=1))
        print(f"wrote {args.n} configs to {args.configs}")
        return
    if not args.policy:
        p.error("give a policy path or --make-heldout")

    from stable_baselines3 import SAC

    from rocky.learn.train import env_kwargs

    model = SAC.load(args.policy, device="cpu")
    run_cfg = Path(args.policy).parent / "config.json"  # the run's task variant (observation, action mode, ...)
    kwargs = env_kwargs(json.loads(run_cfg.read_text())) if run_cfg.exists() else {}
    result = evaluate(sb3_policy(model), load_heldout(args.configs), env_kwargs=kwargs)
    result["policy"] = str(args.policy)
    result["configs"] = str(args.configs)
    out = args.out or Path(args.policy).with_suffix(".heldout.json")
    out.write_text(json.dumps(result, indent=1))
    print(f"success {result['success_rate']:.0%} ({sum(e['success'] for e in result['episodes'])}/{result['n']}), "
          f"mean final distance {result['mean_final_dist'] * 100:.1f} cm -> {out}")


if __name__ == "__main__":
    main()
