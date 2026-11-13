"""Curiosity loop v0, sim only: see an object, notice no learned skill covers it, learn to push it.

    uv run python -m rocky.brain.curiosity --scene scene.json --gemini-mode auto --steps 1000000

One pass:
  1. One Gemini call turns the overhead frame into a scene spec (rocky.perception.scene_spec).
  2. Each object is checked against the skill library. One that no learned skill covers is unfamiliar.
  3. For the first unfamiliar object, a push task is built around it: its shape, and sizes within
     +/- 25% of what the camera measured. Mass, friction, start and target are randomized as usual.
  4. Skills already in the library for that shape are tried on the new task first. If one passes,
     it is recorded as covering the new object and nothing is trained.
  5. Otherwise SAC trains in sim on a reward file that has passed the sandbox.
  6. The policy is scored by the fixed success check on 50 held-out setups of the new task. It joins
     the library only if it passes `min_success`; the `push_learned` skill can then use it.

Nothing here commands a robot. Training and scoring happen in MuJoCo; the result is a file in the
library. Not in v0: Gemini proposing the interaction (always push) and per-object reward revision.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from rocky.io.backends import START_SPEED_CAP
from rocky.learn.evaluate import HELDOUT_SEED, evaluate, make_configs, sb3_policy
from rocky.sim.scene import SIZE_RANGE_M
from rocky.skills.library import SkillLibrary

REPO = Path(__file__).resolve().parents[2]
BASE_CONFIG = "experiments/configs/push_manual.yaml"
DEFAULT_REWARD = "experiments/rewards/manual.py"
RESULTS = REPO / "experiments" / "results" / "curiosity"
SIZE_SPREAD = 0.25  # train on sizes within this fraction of the measured one
MIN_SUCCESS = 0.6
HELDOUT_N = 50
EPISODE_STEPS = 150  # 100 steps at the experiments' 1.5 rad/s cap is the same motion budget


def size_ranges(half_extents, spread: float = SIZE_SPREAD) -> list[list[float]]:
    """A (low, high) half-extent range per axis around a measured size, kept inside the scene limits."""
    h = np.asarray(half_extents, dtype=float)
    lo = np.clip(h * (1 - spread), *SIZE_RANGE_M)
    hi = np.clip(h * (1 + spread), *SIZE_RANGE_M)
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(lo, hi)]


def task_for(obj) -> dict:
    """gym.make keyword arguments for a push task built around one observed object.

    The speed cap is the robot backend's, so the policy learns under the limit it will run with.
    """
    return dict(object_shape=obj.shape, randomization=dict(block_half_size=size_ranges(obj.aabb)),
                max_joint_speed=START_SPEED_CAP, max_episode_steps=EPISODE_STEPS)


def _score(policy_zip: Path, configs: list[dict], env_kwargs: dict) -> dict:
    from stable_baselines3 import SAC

    r = evaluate(sb3_policy(SAC.load(policy_zip, device="cpu")), configs, env_kwargs=env_kwargs)
    return dict(success_rate=r["success_rate"], mean_final_dist_cm=round(r["mean_final_dist"] * 100, 2), n=r["n"])


def train(run_dir: Path, env_kwargs: dict, reward_file: str, steps: int, seed: int) -> Path:
    """One SAC run on the task. Returns the policy path; a finished run is not repeated."""
    policy = run_dir / "policy.zip"
    if policy.exists():
        return policy
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((REPO / BASE_CONFIG).read_text())
    cfg.update(reward_file=reward_file, total_steps=steps, env_kwargs={k: v for k, v in env_kwargs.items() if k != "max_episode_steps"},
               max_episode_steps=env_kwargs["max_episode_steps"])
    (run_dir / "train_config.yaml").write_text(yaml.safe_dump(cfg))
    with (run_dir / "train.log").open("w") as log:
        proc = subprocess.run([sys.executable, "-m", "rocky.learn.train", "--config", str(run_dir / "train_config.yaml"),
                               "--seed", str(seed), "--run-dir", str(run_dir), "--skip-benchmark"],
                              cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not policy.exists():
        raise RuntimeError(f"training failed; see {run_dir / 'train.log'}")
    return policy


def familiarity(spec, library: SkillLibrary) -> list[dict]:
    """For each object in a scene spec: the learned skill that covers it, or None."""
    out = []
    for o in spec.objects:
        hit = library.find(o.shape, o.aabb)
        out.append(dict(name=o.name, shape=o.shape, half_extents=[round(v, 4) for v in o.aabb],
                        skill=hit["name"] if hit else None))
    return out


def learn_object(obj, library: SkillLibrary, steps: int, seed: int = 0, reward_file: str = DEFAULT_REWARD,
                 min_success: float = MIN_SUCCESS, runs_root: Path | None = None, force_train: bool = False,
                 heldout_n: int = HELDOUT_N, log=print) -> dict:
    """Get a push skill for one object: reuse a library skill that already works on it, or train one."""
    from rocky.learn.sandbox import validate_reward

    env_kwargs = task_for(obj)
    ranges = env_kwargs["randomization"]["block_half_size"]
    configs = make_configs(heldout_n, HELDOUT_SEED, env_kwargs=env_kwargs)
    name = library.unique_name(f"push_{obj.name}")
    report = dict(object=obj.name, shape=obj.shape, half_extents=[round(v, 4) for v in obj.aabb], size_ranges=ranges,
                  env_kwargs=env_kwargs, min_success=min_success, tried=[], trained=None, registered=None)
    cover = dict(shape=obj.shape, half_size_low=[r[0] for r in ranges], half_size_high=[r[1] for r in ranges])

    # What is already known comes first: a skill for the same shape may work on this size without training.
    for e in sorted((e for e in library.entries() if e["shape"] == obj.shape and e["interaction"] == "push"),
                    key=lambda e: -e["heldout_success"]):
        kw = dict(env_kwargs, max_joint_speed=e["env_kwargs"].get("max_joint_speed", START_SPEED_CAP),
                  max_episode_steps=e["env_kwargs"].get("max_episode_steps", EPISODE_STEPS))
        s = _score(library.policy_path(e), configs, kw)
        report["tried"].append(dict(skill=e["name"], **s))
        log(f"  existing skill {e['name']} on {obj.name}: {s['success_rate']:.0%}")
        if s["success_rate"] >= min_success and not force_train:
            report["registered"] = library.add(name, library.policy_path(e), env_kwargs=kw, heldout_success=s["success_rate"],
                                               learned_by="transfer", source_skill=e["name"], object=obj.name, **cover)
            return report

    check = validate_reward((REPO / reward_file).read_text())
    if not check.ok:
        raise ValueError(f"reward file {reward_file} failed sandbox validation: {check.errors}")
    run_dir = (runs_root or REPO / "runs" / "curiosity") / f"{name}_seed{seed}_{steps}"
    log(f"  training {name}: {steps:,} steps, seed {seed}, reward {reward_file}")
    policy = train(run_dir, env_kwargs, reward_file, steps, seed)
    s = _score(policy, configs, env_kwargs)
    report["trained"] = dict(run_dir=str(run_dir.relative_to(REPO)) if run_dir.is_relative_to(REPO) else str(run_dir),
                             steps=steps, seed=seed, reward_file=reward_file, **s)
    log(f"  held-out success on {obj.name}: {s['success_rate']:.0%} (needs {min_success:.0%})")
    if s["success_rate"] >= min_success:
        report["registered"] = library.add(name, policy, env_kwargs=env_kwargs, heldout_success=s["success_rate"],
                                           learned_by="training", steps=steps, seed=seed, reward_file=reward_file,
                                           object=obj.name, **cover)
    return report


def explore(rocky, client, library: SkillLibrary | None = None, steps: int = 1_000_000, width: int = 640,
            height: int = 480, log=print, **learn_kwargs) -> dict:
    """One pass of the loop on whatever the overhead camera shows."""
    from rocky.perception.pointing import png_bytes
    from rocky.perception.scene_spec import scene_from_image

    library = library or SkillLibrary()
    frame = rocky.robot.look("overhead", width, height)
    calibration, camera_xyz = rocky.robot.camera_calibration("overhead", width, height)
    est = scene_from_image(client, png_bytes(frame), calibration, width, height, camera_xyz, tag="curiosity")
    if not est.ok:
        return dict(success=False, problems=est.problems, objects=[], learned=None)
    try:  # the flat green target marker is sometimes reported as an object; it is not one
        marker = np.asarray(rocky.robot.locate("target"))[:2]
        keep = [o for o in est.spec.objects if np.linalg.norm(np.asarray(o.pos) - marker) > 0.02]
        if keep and len(keep) < len(est.spec.objects):
            est.spec.objects[:] = keep
    except KeyError:
        pass
    objects = familiarity(est.spec, library)
    for o in objects:
        log(f"  sees {o['name']} ({o['shape']}, half-extents {o['half_extents']} m): "
            + (f"covered by {o['skill']}" if o["skill"] else "unfamiliar"))
    new = next((o for o, f in zip(est.spec.objects, objects) if f["skill"] is None), None)
    if new is None:
        return dict(success=True, problems=est.problems, objects=objects, learned=None)
    learned = learn_object(new, library, steps, log=log, **learn_kwargs)
    return dict(success=learned["registered"] is not None, problems=est.problems, objects=objects, learned=learned,
                scene=est.spec.to_dict())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scene", type=Path, help="scene spec JSON for the sim table (default: the standard block scene)")
    p.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reward-file", default=DEFAULT_REWARD)
    p.add_argument("--min-success", type=float, default=MIN_SUCCESS)
    p.add_argument("--force-train", action="store_true", help="train even if an existing skill already passes")
    p.add_argument("--out", type=Path, help="write the report JSON here")
    a = p.parse_args(argv)

    from rocky.brain.gemini import GeminiClient
    from rocky.io.backends import SimBackend
    from rocky.sim.scene import SceneSpec
    from rocky.tools.api import Rocky

    scene = SceneSpec.from_dict(json.loads(a.scene.read_text())) if a.scene else None
    report = explore(Rocky(SimBackend(scene)), GeminiClient.from_config(mode=a.gemini_mode), steps=a.steps, seed=a.seed,
                     reward_file=a.reward_file, min_success=a.min_success, force_train=a.force_train)
    out = a.out or RESULTS / f"{(report.get('learned') or {}).get('object', 'nothing_new')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("success", "objects")}, indent=1))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
