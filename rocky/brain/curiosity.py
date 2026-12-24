"""Curiosity loop v0, sim only: see an object, notice no learned skill covers it, learn to push it.

    uv run python -m rocky.brain.curiosity --scene scene.json --gemini-mode auto --steps 1000000

One pass:
  1. One Gemini call turns the overhead frame into a scene spec (rocky.perception.scene_spec).
  2. Each object is checked against the skill library. One that no learned skill covers is unfamiliar.
  3. For the first unfamiliar object, a push task is built around it: its shape, and sizes within
     +/- 25% of what the camera measured. Mass, friction, start and target are randomized as usual.
  4. Skills already in the library for that shape are tried on the new task first. If one passes,
     it is recorded as covering the new object and nothing is trained.
  5. Otherwise SAC trains in sim on a reward file that has passed the sandbox. Training starts from
     the closest skill in the library when there is one (fine-tuning), and from scratch otherwise.
     It stops before the step budget once the policy is confirmed a margin above `min_success` on
     validation setups (rocky.learn.train.EarlyStop); `--no-early-stop` always trains the full budget.
  6. The policy is scored by the fixed success check on 200 held-out setups of the new task. It joins
     the library only if it passes `min_success`; the `push_learned` skill can then use it.
  7. If it fails and a Gemini client is given, the failures are diagnosed on separate validation setups.
     When a specific problem shows up (the object tipping over, or the arm not pushing it at all), Gemini
     revises the reward for that problem, and steps 5 and 6 run again with the revised reward. One
     revision by default.

Nothing here commands a robot. Training and scoring happen in MuJoCo; the result is a file in the
library. Not in v0: Gemini proposing the interaction (always push).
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
from rocky.learn import fingerprint as fp
from rocky.learn.evaluate import HELDOUT_SEED, VALIDATION_SEED, evaluate, make_configs, sb3_policy
from rocky.sim.scene import SIZE_RANGE_M
from rocky.skills.library import TABLE_SLACK_M, SkillLibrary

REPO = Path(__file__).resolve().parents[2]
BASE_CONFIG = "experiments/configs/push_manual.yaml"
DEFAULT_REWARD = "experiments/rewards/manual.py"
RESULTS = REPO / "experiments" / "results" / "curiosity"
SIZE_SPREAD = 0.25  # train on sizes within this fraction of the measured one
MIN_SUCCESS = 0.6
REWARDS = REPO / "experiments" / "rewards" / "curiosity"
DIAGNOSIS_N = 200  # validation setups the failures are diagnosed on; never the held-out ones
HELDOUT_N = 200  # 50 was too few: a skill that scored 64% on 50 setups scored 56% on 200
EPISODE_STEPS = 150  # 100 steps at the experiments' 1.5 rad/s cap is the same motion budget
N_ENVS = 8  # simulation copies per training run, with UPDATE_RATIO gradient updates per transition relative to the
UPDATE_RATIO = 0.25  # base config. Gradient updates are about 90% of the run time, so copies alone gain at most 20%;
# 8 copies at a quarter of the updates run about 4x the steps per minute. On 200 held-out setups, three seeds each:
# box 96 / 94 / 93.5% at 1.2M steps (1 copy, 1M steps: 86 / 87 / 86), can 56.5 / 60 / 70.5% at 2M (1 copy: 67 / 61 / 52.5).
# Below about 1M steps this setting is worse (box at 300k: 27.5% against 46.5%). --n-envs 1 --update-ratio 1 is the old one
STOP_MARGIN = 0.10  # training stops early at min_success plus this, confirmed on validation setups. 0.05 was too thin:
# the box skill at 500k steps scored 78% on the confirmation setups and 62% on the held-out ones


def size_ranges(half_extents, spread: float = SIZE_SPREAD) -> list[list[float]]:
    """A (low, high) half-extent range per axis around a measured size, kept inside the scene limits."""
    h = np.asarray(half_extents, dtype=float)
    lo = np.clip(h * (1 - spread), *SIZE_RANGE_M)
    hi = np.clip(h * (1 + spread), *SIZE_RANGE_M)
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(lo, hi)]


def task_for(obj, table_z: float = 0.0) -> dict:
    """gym.make keyword arguments for a push task built around one observed object, on a table at `table_z`.

    The speed cap is the robot backend's, so the policy learns under the limit it will run with.
    """
    task = dict(object_shape=obj.shape, randomization=dict(block_half_size=size_ranges(obj.aabb)),
                max_joint_speed=START_SPEED_CAP, max_episode_steps=EPISODE_STEPS)
    return dict(task, table_z=float(table_z)) if table_z else task  # 0 is the default, left out as in earlier skills


def _score(policy_zip: Path, configs: list[dict], env_kwargs: dict) -> dict:
    from stable_baselines3 import SAC

    r = evaluate(sb3_policy(SAC.load(policy_zip, device="cpu")), configs, env_kwargs=env_kwargs)
    return dict(success_rate=r["success_rate"], mean_final_dist_cm=round(r["mean_final_dist"] * 100, 2), n=r["n"])


def closest_skill(library: SkillLibrary, shape: str, half_extents, env_kwargs: dict, interaction: str = "push") -> dict | None:
    """The library skill to start fine-tuning from: same speed cap, episode length and table height, same shape if
    there is one, then the nearest trained size. None if no skill qualifies."""
    h = np.asarray(half_extents, dtype=float)
    same_task = [e for e in library.entries() if e["interaction"] == interaction
                 and all(e["env_kwargs"].get(k) == env_kwargs.get(k) for k in ("max_joint_speed", "max_episode_steps"))
                 and abs(e["env_kwargs"].get("table_z", 0.0) - env_kwargs.get("table_z", 0.0)) <= TABLE_SLACK_M]

    def distance(e):
        centre = (np.asarray(e["half_size_low"]) + np.asarray(e["half_size_high"])) / 2
        return (e["shape"] != shape, float(np.linalg.norm(centre - h)))

    return min(same_task, key=distance) if same_task else None


def trained_steps(run_dir: Path, steps: int) -> tuple[int, bool]:
    """Steps a finished run actually trained, and whether it stopped before its budget of `steps`."""
    record = run_dir / "early_stop.json"
    r = json.loads(record.read_text()) if record.exists() else {}
    return r.get("steps", steps), r.get("stopped_early", False)


def train(run_dir: Path, env_kwargs: dict, reward_file: str, steps: int, seed: int, init_policy: Path | None = None,
          checkpoint_every: int | None = None, stop_at_success: float | None = None, stop_trigger: float | None = None,
          stop_confirm_episodes: int | None = None, n_envs: int = 1, update_ratio: float = 1.0) -> Path:
    """One SAC run on the task. Returns the policy path; a finished run of the same job is not repeated.

    `n_envs` simulation copies are stepped together and `update_ratio` scales the gradient updates per
    transition (rocky.learn.train.sac_settings). The same job means the same reward code, task, settings,
    seed, steps and starting policy (rocky.learn.fingerprint); any other finished run is moved aside.

    With `stop_at_success` the run ends before `steps` once the policy is confirmed at that success rate
    on validation setups; `trained_steps` then says how far it got.
    """
    policy = run_dir / "policy.zip"
    cfg = yaml.safe_load((REPO / BASE_CONFIG).read_text())
    cfg.update(reward_file=reward_file, total_steps=steps, env_kwargs={k: v for k, v in env_kwargs.items() if k != "max_episode_steps"},
               max_episode_steps=env_kwargs["max_episode_steps"])
    wanted = fp.fingerprint((REPO / reward_file).read_text(), cfg, steps, seed, init_policy, n_envs=n_envs, update_ratio=update_ratio)
    if fp.finished(run_dir, wanted, cfg):
        if stop_at_success is None and trained_steps(run_dir, steps)[1]:
            raise RuntimeError(f"{run_dir} holds a run that stopped early, and a full {steps:,}-step run was asked for; "
                               "move it away to train again")
        return policy
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_config.yaml").write_text(yaml.safe_dump(cfg))
    fp.write(run_dir, wanted)
    with (run_dir / "train.log").open("w") as log:
        proc = subprocess.run([sys.executable, "-m", "rocky.learn.train", "--config", str(run_dir / "train_config.yaml"),
                               "--seed", str(seed), "--run-dir", str(run_dir), "--skip-benchmark"]
                              + (["--init-policy", str(init_policy)] if init_policy else [])
                              + (["--checkpoint-every", str(checkpoint_every)] if checkpoint_every else [])
                              + (["--stop-at-success", str(stop_at_success)] if stop_at_success is not None else [])
                              + (["--stop-trigger", str(stop_trigger)] if stop_trigger is not None else [])
                              + (["--stop-confirm-episodes", str(stop_confirm_episodes)] if stop_confirm_episodes else [])
                              + (["--n-envs", str(n_envs)] if n_envs != 1 else [])
                              + (["--update-ratio", str(update_ratio)] if update_ratio != 1.0 else []),
                              cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0 or not policy.exists():
        raise RuntimeError(f"training failed; see {run_dir / 'train.log'}")
    return policy


def revise_reward(client, policy_zip: Path, reward_file: str, env_kwargs: dict, train_steps: int, name: str,
                  out_dir: Path | None = None, n: int = DIAGNOSIS_N, clips: int = 3, earlier: list[dict] = (),
                  revision: int = 1, log=print) -> dict:
    """Diagnose a trained policy and, if a specific problem shows up, have Gemini revise the reward for it.

    The diagnosis uses validation setups, so the held-out score stays independent of the reward.
    `earlier` lists the rewards tried before this one as {reward_file, diagnosis, train_steps}, oldest first.
    Returns the diagnosis, and `reward_file` (the revised reward, sandbox-validated) when one was written.
    """
    from stable_baselines3 import SAC

    from rocky.learn.reward_io import load_reward
    from rocky.learn.reward_loop import diagnose, failure_clips, problem_prompt, rollouts, write_reward

    policy = sb3_policy(SAC.load(policy_zip, device="cpu"))
    configs = make_configs(n, VALIDATION_SEED, env_kwargs=env_kwargs)
    d = diagnose(policy, configs, env_kwargs)
    out = dict(diagnosis=d, reward_file=None, based_on=reward_file, train_steps=train_steps)
    log(f"  diagnosis on {n} validation setups: {d['success_rate']:.0%} success, failures {d['failures']}, problem: {d['problem']}")
    if d["problem"] is None:
        return out
    reward = load_reward(REPO / reward_file)
    shown = rollouts(policy, reward, [configs[i] for i in d["problem_setups"][:clips]], env_kwargs, record=True)
    clip, n_clips = failure_clips(shown, max_clips=clips)
    before = [dict(source=(REPO / e["reward_file"]).read_text(), diagnosis=e["diagnosis"], train_steps=e["train_steps"]) for e in earlier]
    prompt = problem_prompt(reward.source, d, train_steps, env_kwargs["max_episode_steps"], env_kwargs, n_clips, before)
    written = write_reward(client, prompt, tag=f"curiosity/{name}/rev{revision}_{d['problem']}", nonce=name, video=clip)
    out.update(attempts=written.attempts, cost_usd=written.cost_usd, reasoning=written.reasoning, saw_clips=n_clips)
    if written.ok:
        path = (out_dir or REWARDS) / f"{name}_rev{revision}_{d['problem']}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(written.source)
        out["reward_file"] = str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
    return out


def familiarity(spec, library: SkillLibrary, table_z: float = 0.0) -> list[dict]:
    """For each object in a scene spec: the learned skill that covers it on a table at `table_z`, or None."""
    out = []
    for o in spec.objects:
        hit = library.find(o.shape, o.aabb, table_z=table_z)
        out.append(dict(name=o.name, shape=o.shape, half_extents=[round(v, 4) for v in o.aabb],
                        skill=hit["name"] if hit else None))
    return out


def learn_object(obj, library: SkillLibrary, steps: int, seed: int = 0, reward_file: str = DEFAULT_REWARD,
                 min_success: float = MIN_SUCCESS, runs_root: Path | None = None, force_train: bool = False,
                 heldout_n: int = HELDOUT_N, fine_tune: bool = True, checkpoint_every: int | None = None,
                 client=None, rewards_dir: Path | None = None, max_revisions: int = 1, early_stop: bool = True,
                 stop_margin: float = STOP_MARGIN, stop_confirm_episodes: int | None = None, n_envs: int = N_ENVS,
                 update_ratio: float = UPDATE_RATIO, table_z: float = 0.0, log=print) -> dict:
    """Get a push skill for one object: reuse a library skill that already works on it, or train one.

    With `fine_tune`, training starts from the closest library skill instead of from random weights.
    With `early_stop`, a run ends before `steps` once a confirmation on validation setups (never the
    held-out ones) reaches `min_success + stop_margin`; a routine validation score of `min_success`
    triggers the confirmation. `steps_trained` and `stopped_early` in the report say what happened.
    With `client` (Gemini), a policy that fails the gate gets a reward revision aimed at the problem
    its failures show, and another training run, up to `max_revisions` times.
    """
    from rocky.learn.sandbox import validate_reward

    env_kwargs = task_for(obj, table_z)
    ranges = env_kwargs["randomization"]["block_half_size"]
    configs = make_configs(heldout_n, HELDOUT_SEED, env_kwargs=env_kwargs)
    name = library.unique_name(f"push_{obj.name}")
    report = dict(object=obj.name, shape=obj.shape, half_extents=[round(v, 4) for v in obj.aabb], size_ranges=ranges,
                  env_kwargs=env_kwargs, min_success=min_success, tried=[], trained=None, revisions=[], registered=None)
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

    start = closest_skill(library, obj.shape, obj.aabb, env_kwargs) if fine_tune else None
    suffix = f"_from_{start['name']}" if start else ""
    root = runs_root or REPO / "runs" / "curiosity"

    def attempt(reward_file: str, tag: str = "") -> tuple[Path, dict]:
        check = validate_reward((REPO / reward_file).read_text())
        if not check.ok:
            raise ValueError(f"reward file {reward_file} failed sandbox validation: {check.errors}")
        run_dir = root / f"{name}_seed{seed}_{steps}{suffix}{tag}"
        log(f"  training {name}: {steps:,} steps, seed {seed}, reward {reward_file}"
            + (f", starting from {start['name']}" if start else ", from scratch"))
        policy = train(run_dir, env_kwargs, reward_file, steps, seed,
                       init_policy=library.policy_path(start) if start else None, checkpoint_every=checkpoint_every,
                       stop_at_success=round(min_success + stop_margin, 6) if early_stop else None,
                       stop_trigger=min_success if early_stop else None, stop_confirm_episodes=stop_confirm_episodes,
                       n_envs=n_envs, update_ratio=update_ratio)
        done, early = trained_steps(run_dir, steps)
        if early:
            log(f"  stopped early at {done:,} of {steps:,} steps")
        s = _score(policy, configs, env_kwargs)
        log(f"  held-out success on {obj.name}: {s['success_rate']:.0%} (needs {min_success:.0%})")
        return policy, dict(init_skill=start["name"] if start else None,
                            run_dir=str(run_dir.relative_to(REPO)) if run_dir.is_relative_to(REPO) else str(run_dir),
                            steps=steps, steps_trained=done, stopped_early=early, seed=seed, reward_file=reward_file, **s)

    policy, result = attempt(reward_file)
    report["trained"] = result
    tried = []  # rewards before the current one, for the next revision prompt
    while result["success_rate"] < min_success and client is not None and len(report["revisions"]) < max_revisions:
        k = len(report["revisions"]) + 1
        rev = revise_reward(client, policy, result["reward_file"], env_kwargs, result["steps_trained"], name, rewards_dir,
                            earlier=tried, revision=k, log=log)
        report["revisions"].append(rev)
        if not rev["reward_file"]:
            break
        tried.append(dict(reward_file=result["reward_file"], diagnosis=rev["diagnosis"], train_steps=result["steps_trained"]))
        policy, result = attempt(rev["reward_file"], f"_rev{k}_{rev['diagnosis']['problem']}")
        rev["trained"] = result
    if result["success_rate"] >= min_success:
        report["registered"] = library.add(name, policy, env_kwargs=env_kwargs, heldout_success=result["success_rate"],
                                           learned_by="fine-tuning" if start else "training",
                                           init_skill=start["name"] if start else None, steps=result["steps_trained"], seed=seed,
                                           reward_file=result["reward_file"], object=obj.name, **cover)
    return report


def explore(rocky, client, library: SkillLibrary | None = None, steps: int = 1_000_000, width: int = 640,
            height: int = 480, revise: bool = True, table_z: float | None = None, log=print, **learn_kwargs) -> dict:
    """One pass of the loop on whatever the overhead camera shows. `revise` allows one reward revision.
    Skills are looked up and trained for a table at `table_z` (default: the table the robot is looking at)."""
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
    table_z = float(getattr(rocky.robot, "table_z", 0.0)) if table_z is None else float(table_z)
    objects = familiarity(est.spec, library, table_z)
    for o in objects:
        log(f"  sees {o['name']} ({o['shape']}, half-extents {o['half_extents']} m): "
            + (f"covered by {o['skill']}" if o["skill"] else "unfamiliar"))
    new = next((o for o, f in zip(est.spec.objects, objects) if f["skill"] is None), None)
    if new is None:
        return dict(success=True, problems=est.problems, objects=objects, learned=None)
    learned = learn_object(new, library, steps, client=client if revise else None, table_z=table_z, log=log, **learn_kwargs)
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
    p.add_argument("--from-scratch", action="store_true", help="do not fine-tune from the closest library skill")
    p.add_argument("--checkpoint-every", type=int, help="save training checkpoints this often (steps)")
    p.add_argument("--no-revision", action="store_true", help="do not ask Gemini to revise the reward when the policy fails")
    p.add_argument("--no-early-stop", action="store_true", help="always train the full step budget")
    p.add_argument("--stop-margin", type=float, default=STOP_MARGIN,
                   help="early stopping needs this much validation success above --min-success")
    p.add_argument("--n-envs", type=int, default=N_ENVS, help="simulation copies stepped together in one training run")
    p.add_argument("--update-ratio", type=float, default=UPDATE_RATIO, help="gradient updates per transition relative to the "
                   "base config; 1 with --n-envs 1 is the earlier, slower setting")
    p.add_argument("--table-z", type=float, help="table height in the arm's base frame, in metres, to train for "
                   "(default: the sim scene's; the real table is minus base_height_m in data/hardware.json)")
    p.add_argument("--out", type=Path, help="write the report JSON here")
    a = p.parse_args(argv)

    from rocky.brain.gemini import GeminiClient
    from rocky.io.backends import SimBackend
    from rocky.sim.scene import SceneSpec
    from rocky.tools.api import Rocky

    scene = SceneSpec.from_dict(json.loads(a.scene.read_text())) if a.scene else None
    client = GeminiClient.from_config(mode=a.gemini_mode)
    report = explore(Rocky(SimBackend(scene)), client, steps=a.steps, seed=a.seed,
                     reward_file=a.reward_file, min_success=a.min_success, force_train=a.force_train,
                     fine_tune=not a.from_scratch, checkpoint_every=a.checkpoint_every,
                     revise=not a.no_revision, early_stop=not a.no_early_stop, stop_margin=a.stop_margin,
                     n_envs=a.n_envs, update_ratio=a.update_ratio, table_z=a.table_z)
    out = a.out or RESULTS / f"{(report.get('learned') or {}).get('object', 'nothing_new')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("success", "objects")}, indent=1))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
