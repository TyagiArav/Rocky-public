"""Record videos of a policy's episodes on held-out setups, for the evidence folder.

    uv run python -m rocky.learn.record --policy runs/curiosity/push_block_seed0_1000000/policy.zip \
        --name box_skill --title "Box skill (push_block)" --task experiments/results/curiosity/block.json

Writes evidence/videos/<name>/setup_<k>_<outcome>.mp4 (front and overhead cameras side by side, real
time, a caption bar underneath) and evidence/videos/<name>/episodes.json, then rebuilds
evidence/README.md from every episodes.json it finds. Sim only: nothing here commands a robot.

By default it records the first `--count` successful setups among the first `--search` held-out ones;
`--outcome failure` or `--outcome any` records other episodes the same way.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import rocky.sim  # noqa: F401
from rocky.learn.evaluate import HELDOUT_SEED, make_configs, sb3_policy

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / "evidence"
FPS = 20  # one frame per 0.05 s control step, so playback is real time
VIEW = (480, 360)
HOLD_FRAMES = 20  # the last frame is held for a second


def caption_bar(text: str, width: int, height: int = 40) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (24, 24, 24))
    ImageDraw.Draw(img).text((10, 14), text, fill=(235, 235, 235))
    return np.asarray(img)


def record_episode(env, policy, config: dict, label: str) -> tuple[list[np.ndarray], dict]:
    """Frames and the outcome of one episode. The outcome comes from the env's fixed success check."""
    u = env.unwrapped

    def frame(step: int, dist: float) -> np.ndarray:
        views = np.hstack([u.render(camera=c, width=VIEW[0], height=VIEW[1]) for c in ("front", "overhead")])
        text = f"{label}   t = {step * u.control_dt:4.1f} s   object to target: {dist * 100:4.1f} cm"
        return np.vstack([views, caption_bar(text, views.shape[1])])

    obs, _ = env.reset(options={"config": config})
    s = u.state()
    start = float(np.linalg.norm(s["block_pos"][:2] - s["target_pos"][:2]))
    frames, done, info, step = [frame(0, start)], False, {}, 0
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        step += 1
        frames.append(frame(step, info["block_target_dist"]))
        done = terminated or truncated
    q = u.state()["block_quat"]
    tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1))))
    frames += [frames[-1]] * HOLD_FRAMES
    return frames, dict(success=bool(info["is_success"]), start_dist_cm=round(start * 100, 1),
                        final_dist_cm=round(info["block_target_dist"] * 100, 2), final_tilt_deg=round(tilt, 1), steps=step)


def record(policy_zip: Path, name: str, title: str, env_kwargs: dict, count: int = 4, search: int = 60,
           outcome: str = "success", evidence: Path = EVIDENCE, note: str = "") -> list[dict]:
    import imageio.v3 as iio
    from stable_baselines3 import SAC

    out = evidence / "videos" / name
    out.mkdir(parents=True, exist_ok=True)
    policy = sb3_policy(SAC.load(policy_zip, device="cpu"))
    configs = make_configs(search, HELDOUT_SEED, env_kwargs=env_kwargs)
    env = gym.make("RockyPush-v0", **env_kwargs)
    episodes, tried, succeeded = [], 0, 0
    for k, cfg in enumerate(configs):
        if len(episodes) >= count:
            break
        frames, r = record_episode(env, policy, cfg, f"{title}   setup {k}")
        tried, succeeded = tried + 1, succeeded + r["success"]
        if outcome != "any" and r["success"] != (outcome == "success"):
            continue
        path = out / f"setup_{k:03d}_{'success' if r['success'] else 'failure'}.mp4"
        iio.imwrite(path, np.stack(frames), fps=FPS, codec="libx264")
        episodes.append(dict(file=path.name, setup=k, **r, object_half_size_cm=[round(v * 100, 1) for v in cfg["block_half_size"]],
                             mass_g=round(cfg["block_mass"] * 1000), friction=round(cfg["friction"], 2)))
    env.close()
    rel = policy_zip.resolve()
    meta = dict(name=name, title=title, note=note, policy=str(rel.relative_to(REPO)) if rel.is_relative_to(REPO) else str(rel),
                env_kwargs=env_kwargs, outcome_filter=outcome, setups="held-out (seed %d), in order" % HELDOUT_SEED,
                tried=tried, succeeded_among_tried=succeeded, episodes=episodes)
    (out / "episodes.json").write_text(json.dumps(meta, indent=1))
    write_index(evidence)
    return episodes


def write_index(evidence: Path = EVIDENCE) -> Path:
    """evidence/README.md: every recorded video, grouped by policy."""
    lines = ["# Evidence", "",
             "Videos of trained policies in the MuJoCo simulation (no hardware). Left: front camera. Right: overhead camera.",
             "Red object, green target marker. Success is the fixed check: object centre within 2 cm of the target on the last step.",
             "Setups are held-out ones the policy never trained on, taken in order. A folder that shows only successes says so,",
             "with how many setups were run to find them; the measured success rates are in `experiments/results/`.", "",
             "Recorded with `uv run python -m rocky.learn.record` (see the module docstring).", ""]
    for f in sorted((evidence / "videos").glob("*/episodes.json")):
        m = json.loads(f.read_text())
        shown = {"success": "successful episodes only", "failure": "failed episodes only", "any": "every episode"}[m["outcome_filter"]]
        lines += [f"## {m['title']}", "", *([m["note"], ""] if m["note"] else []),
                  f"Policy: `{m['policy']}`. Showing {shown}: {m['succeeded_among_tried']} of the first {m['tried']} setups succeeded.", "",
                  "| Video | Setup | Result | Start distance | Final distance | Final tilt | Object half-size (cm) | Mass | Friction |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        lines += [f"| [{e['file']}](videos/{m['name']}/{e['file']}) | {e['setup']} | {'success' if e['success'] else 'failure'} | "
                  f"{e['start_dist_cm']} cm | {e['final_dist_cm']} cm | {e['final_tilt_deg']:.0f} deg | "
                  f"{' x '.join(str(v) for v in e['object_half_size_cm'])} | {e['mass_g']} g | {e['friction']} |" for e in m["episodes"]]
        lines.append("")
    path = evidence / "README.md"
    path.write_text("\n".join(lines))
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--name", required=True, help="folder name under evidence/videos")
    p.add_argument("--title", help="heading and caption (default: the name)")
    p.add_argument("--task", type=Path, help="JSON file with an `env_kwargs` entry (a curiosity report); default: the experiment task")
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--search", type=int, default=60, help="how many held-out setups to look through")
    p.add_argument("--outcome", choices=["success", "failure", "any"], default="success")
    p.add_argument("--note", default="")
    a = p.parse_args(argv)
    if a.task:
        kw = json.loads(a.task.read_text())["env_kwargs"]
    else:
        import yaml

        from rocky.learn.train import env_kwargs

        kw = env_kwargs(yaml.safe_load((REPO / "experiments/configs/push_manual.yaml").read_text()))
    for e in record(a.policy, a.name, a.title or a.name, kw, a.count, a.search, a.outcome, note=a.note):
        print(f"{e['file']}: {'success' if e['success'] else 'failure'}, {e['final_dist_cm']} cm from target")
    print(f"index: {EVIDENCE / 'README.md'}")


if __name__ == "__main__":
    main()
