"""Gemini writes and revises reward functions for the push task.

Pieces used by the experiment runner (rocky.learn.experiment):
  write_reward     prompt -> validated reward source (re-asks when the sandbox rejects it)
  oneshot_prompt   condition B
  revision_prompt  conditions C and D: previous code plus training feedback
  feedback         numbers Gemini sees after a run: curve, success, component statistics
  failure_clips    condition D: short low-resolution videos of failed rollouts

Pieces used by the curiosity loop (rocky.brain.curiosity), where a reward is revised only when a
specific problem shows up in the trained policy:
  diagnose         what went wrong in each failed episode, and whether the object tipping over is the problem
  problem_prompt   the reward, the evidence for that one problem, and a request to fix it
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np

from rocky.learn.reward_io import Reward, compile_reward
from rocky.learn.sandbox import SandboxResult, sample_states, validate_reward
from rocky.sim.rewards import STATE_SPEC

MAX_WRITE_ATTEMPTS = 3


def _short(path: str) -> str:
    """Log path from data/ onward, so results files do not carry machine-specific paths."""
    return path[path.index("data/gemini_logs"):] if "data/gemini_logs" in path else path

SYSTEM = (
    "You are a reinforcement learning engineer writing reward functions in Python. "
    "Reply with one fenced python code block and, after it, at most three sentences on your reasoning."
)

TASK = """\
Task: a 5-joint SO-101 robot arm with a closed gripper must push a small block across a table so that the
block's centre ends within 2 cm of a target point. Each episode is {steps} control steps of 0.05 s. The block
({object}, mass 20 to 150 g, friction 0.3 to 1.0) and the target start 5 to 15 cm
apart at random positions in front of the robot. The gripper tip starts about 8 cm above the table.

The policy is trained with Soft Actor-Critic (gamma 0.98) for a fixed budget of environment steps. Success is
judged by a separate fixed check (block within 2 cm of the target on the last step). Your reward is used only
for training and never affects that check, so the only way to do well is a reward that teaches the push.

Write the reward as Python source with this interface:

    def components(state) -> dict[str, float]   # the named terms of your reward
    def reward(state) -> float                  # must equal sum(components(state).values())

`state` is a dict of numpy arrays describing the situation after the action was applied:

{state_spec}

Rules: import only math and numpy. No other imports, no file or network access, no classes, lambdas,
while loops, or global state. Return finite Python floats; keep each step's reward within about +/-10.
Do not modify `state`."""


BOX = "a box with half-extents 1.25 to 2.5 cm"


def object_text(env_kwargs: dict | None) -> str:
    """The object a task variant uses, in the words of the task description."""
    kw = env_kwargs or {}
    shape, size = kw.get("object_shape", "box"), (kw.get("randomization") or {}).get("block_half_size")
    if shape == "box" and size is None:
        return BOX
    r = np.asarray(size if size is not None else (0.0125, 0.025), dtype=float) * 100
    r = np.tile(r, (3, 1)) if r.ndim == 1 else r
    x, z = (f"{lo:.1f} to {hi:.1f} cm" for lo, hi in (r[0], r[2]))
    if shape == "cylinder":
        return f"an upright cylinder, like a can, with radius {x} and half-height {z}; it is still called the block"
    if shape == "sphere":
        return f"a ball with radius {x}; it is still called the block"
    return "a box with half-extents " + ", ".join(f"{lo:.1f} to {hi:.1f} cm" for lo, hi in r) + " (x, y, z)"


def task_text(episode_steps: int = 100, env_kwargs: dict | None = None) -> str:
    return TASK.format(steps=episode_steps, state_spec=STATE_SPEC, object=object_text(env_kwargs))


def oneshot_prompt(episode_steps: int = 100) -> str:
    return task_text(episode_steps) + "\n\nWrite the reward function now."


def extract_code(reply: str) -> str:
    """The last fenced python block in the reply, or the whole reply if there is none."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.DOTALL)
    return (blocks[-1] if blocks else reply).strip() + "\n"


@dataclass
class WrittenReward:
    source: str | None  # None if every attempt failed validation
    validation_failures: int
    attempts: list[dict] = field(default_factory=list)  # prompt key, errors, cost per attempt
    cost_usd: float = 0.0
    sandbox: SandboxResult | None = None
    reasoning: str = ""

    @property
    def ok(self) -> bool:
        return self.source is not None


def write_reward(client, prompt: str, tag: str, nonce: str = "", video=None, states=None,
                 max_attempts: int = MAX_WRITE_ATTEMPTS) -> WrittenReward:
    """Ask for reward code and validate it. Sandbox errors are sent back for another try."""
    states = states if states is not None else sample_states()
    out = WrittenReward(None, 0)
    ask = prompt
    for attempt in range(max_attempts):
        reply = client.call("reward", ask, video=video, system=SYSTEM, tag=tag, nonce=f"{nonce}/try{attempt}")
        source = extract_code(reply.text)
        result = validate_reward(source, states)
        out.cost_usd += 0.0 if reply.replayed else reply.cost_usd
        out.attempts.append(dict(key=reply.key, log_dir=_short(reply.log_dir), ok=result.ok, errors=result.errors,
                                 cost_usd=reply.cost_usd, replayed=reply.replayed))
        if result.ok:
            out.source, out.sandbox = source, result
            out.reasoning = reply.text.split("```")[-1].strip()
            return out
        out.validation_failures += 1
        ask = (prompt + "\n\nYour previous answer was rejected by the validator:\n\n```python\n" + source +
               "```\n\nErrors:\n" + "\n".join(f"- {e}" for e in result.errors) + "\n\nFix these and write the full reward again.")
    return out


# ---- feedback after a training run ---------------------------------------------------
def read_curve(run_dir: Path) -> list[dict]:
    with (Path(run_dir) / "progress.csv").open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def rollouts(policy, reward: Reward, configs: list[dict], env_kwargs: dict | None = None,
             record: bool = False, frame_size=(160, 120), frame_every: int = 2) -> list[dict]:
    """Run the policy on fixed configs, recording per-step reward components and task-level facts."""
    env = gym.make("RockyPush-v0", reward_fn=reward.reward, **(env_kwargs or {}))
    u = env.unwrapped
    episodes = []
    for cfg in configs:
        obs, _ = env.reset(options={"config": cfg})
        start = u.state()["block_pos"].copy()
        comps, rewards, frames, gaps, done, info = {}, [], [], [], False, {}
        while not done:
            action = policy(obs)
            obs, r, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            s = u.state(action)
            rewards.append(r)
            gaps.append(float(np.linalg.norm(s["ee_pos"] - s["block_pos"])))
            if reward.components is not None:
                for k, v in reward.components(s).items():
                    comps.setdefault(k, []).append(float(v))
            if record and len(rewards) % frame_every == 0:
                frames.append(u.render(camera="front", width=frame_size[0], height=frame_size[1]))
        end = u.state()["block_pos"]
        episodes.append(dict(
            success=bool(info["is_success"]), final_dist=float(info["block_target_dist"]),
            start_dist=float(np.linalg.norm(start[:2] - u.state()["target_pos"][:2])),
            block_moved=float(np.linalg.norm(end[:2] - start[:2])), min_gripper_block_gap=min(gaps),
            ret=float(np.sum(rewards)), components=comps, frames=frames,
        ))
    env.close()
    return episodes


def feedback(run_dir: Path, episodes: list[dict]) -> dict:
    """The numbers shown to Gemini after a run. Everything here is independent of the reward's own scale."""
    names = sorted({k for e in episodes for k in e["components"]})
    comp = {}
    for k in names:
        per_step = np.concatenate([e["components"][k] for e in episodes])
        thirds = np.array_split(np.mean([e["components"][k] for e in episodes], axis=0), 3)
        comp[k] = dict(mean=float(per_step.mean()), std=float(per_step.std()), min=float(per_step.min()),
                       max=float(per_step.max()), early=float(thirds[0].mean()), late=float(thirds[2].mean()),
                       share_of_return=0.0)
    total = sum(abs(c["mean"]) for c in comp.values()) or 1.0
    for c in comp.values():
        c["share_of_return"] = abs(c["mean"]) / total
    return dict(
        curve=[dict(steps=int(r["steps"]), success_rate=r["success_rate"], final_dist_cm=round(r["mean_final_dist_m"] * 100, 1),
                    mean_return=r["mean_return"]) for r in read_curve(run_dir)],
        success_rate=float(np.mean([e["success"] for e in episodes])),
        mean_final_dist_cm=float(np.mean([e["final_dist"] for e in episodes]) * 100),
        mean_start_dist_cm=float(np.mean([e["start_dist"] for e in episodes]) * 100),
        mean_block_moved_cm=float(np.mean([e["block_moved"] for e in episodes]) * 100),
        episodes_block_moved_over_1cm=float(np.mean([e["block_moved"] > 0.01 for e in episodes])),
        mean_closest_gripper_block_gap_cm=float(np.mean([e["min_gripper_block_gap"] for e in episodes]) * 100),
        mean_return=float(np.mean([e["ret"] for e in episodes])),
        components=comp, n_episodes=len(episodes),
    )


def format_feedback(fb: dict, train_steps: int, full_steps: int | None = None) -> str:
    short = (f" This is a short judging run; the final policy trains for {full_steps:,} steps, so low absolute "
             "success here is expected. Compare trends, not totals.") if full_steps and full_steps > train_steps else ""
    lines = [f"Training: {train_steps:,} SAC steps.{short} Evaluation: {fb['n_episodes']} fixed episodes, deterministic policy.",
             f"Success rate (independent check): {fb['success_rate']:.0%}",
             f"Block-to-target distance: {fb['mean_start_dist_cm']:.1f} cm at the start, {fb['mean_final_dist_cm']:.1f} cm at the end (mean)",
             f"Block moved: {fb['mean_block_moved_cm']:.1f} cm on average; it moved more than 1 cm in {fb['episodes_block_moved_over_1cm']:.0%} of episodes",
             f"Closest the gripper tip got to the block centre: {fb['mean_closest_gripper_block_gap_cm']:.1f} cm (mean). "
             "The block's half-width is 1.25 to 2.5 cm, so about 2 to 3 cm already means the tip is touching it",
             f"Mean episode return under your reward: {fb['mean_return']:.1f}", "",
             "Learning curve (validation, every evaluation):", "steps, success_rate, final_dist_cm, mean_return"]
    lines += [f"{c['steps']}, {c['success_rate']:.2f}, {c['final_dist_cm']}, {c['mean_return']:.1f}" for c in fb["curve"]]
    if fb["components"]:
        lines += ["", "Reward components, per step over the evaluation episodes:",
                  "name: mean, std, min, max | mean in first third of episode -> last third | share of |return|"]
        lines += [f"{k}: {c['mean']:.3f}, {c['std']:.3f}, {c['min']:.3f}, {c['max']:.3f} | {c['early']:.3f} -> {c['late']:.3f} | {c['share_of_return']:.0%}"
                  for k, c in fb["components"].items()]
    return "\n".join(lines)


def revision_prompt(history: list[dict], episode_steps: int = 100, with_video: bool = False, n_clips: int = 0) -> str:
    """history: [{source, feedback_text}] oldest first. The latest attempt is shown in full, earlier ones too."""
    parts = [task_text(episode_steps), "", "You have written rewards for this task before. Each was used to train a "
             "policy from scratch, with these results:"]
    for i, h in enumerate(history):
        parts += ["", f"--- Reward {i + 1} ---", "```python", h["source"].rstrip(), "```", "", h["feedback_text"]]
    if with_video:
        parts += ["", f"The attached video shows {n_clips} failed evaluation episodes of the policy trained with reward "
                  f"{len(history)}, one after another (red block, green target marker, yellow arm)."]
    parts += ["", "Diagnose why the latest policy falls short, then write an improved reward. "
              "Change what the evidence says is wrong; keep what works."]
    return "\n".join(parts)


def failure_clips(episodes: list[dict], max_clips: int = 3, fps: int = 10) -> tuple[bytes | None, int]:
    """One MP4 of up to `max_clips` failed episodes back to back, with a short white flash between them."""
    import imageio.v3 as iio

    failed = [e for e in episodes if not e["success"] and e["frames"]][:max_clips]
    if not failed:
        return None, 0
    frames = []
    for e in failed:
        frames += e["frames"] + [np.full_like(e["frames"][0], 255)] * 3
    buf = io.BytesIO()
    iio.imwrite(buf, np.stack(frames), extension=".mp4", fps=fps, codec="libx264")
    return buf.getvalue(), len(failed)


# ---- revising a reward for one specific problem -----------------------------------------
TIPPING_SHARE = 0.3  # tipping is "the problem" when at least this share of failed episodes end tipped over
NOT_PUSHING_SHARE = 0.5  # not pushing is "the problem" when the object never moved in this share of failed episodes
PROBLEMS = {  # problem -> (failure category it is read from, what the prompt says about it)
    "not_pushing": ("never_moved",
                    "The main problem is that the arm does not push the block: in most episodes the block never moves. "
                    "Compare what the reward pays per step for staying clear of the block with what it pays for a push that "
                    "may go wrong; a policy that leaves the block alone must not be the safe, well-paid choice."),
    "tipping": ("tipped",
                "The main problem is that the arm tips the block over. A block lying on its side rolls or slides unpredictably "
                "and rarely ends on the target. `block_quat`, `block_pos[2]`, `block_size`, `ee_pos` and `joint_vel` are all "
                "in `state`, so a reward can tell a clean push from one that knocks the block over."),
}


def diagnose(policy, configs: list[dict], env_kwargs: dict | None = None) -> dict:
    """Run the policy on fixed setups and say how the failures happened (categories from rocky.learn.rescore)."""
    from rocky.learn.rescore import CATEGORIES, ended_tipped, record_episode

    env = gym.make("RockyPush-v0", **(env_kwargs or {}))
    eps = [record_episode(env, policy, c) for c in configs]
    env.close()
    failed = [e for e in eps if not e["success"]]
    tilted = [e for e in eps if e["tip_step"] is not None]
    upright = [e for e in eps if e["tip_step"] is None]
    slender = np.array([c["block_half_size"][2] / max(c["block_half_size"][:2]) for c in configs])
    was_tilted = np.array([e["tip_step"] is not None for e in eps])
    contact_to_tip = [e["tip_step"] - e["first_contact_step"] for e in tilted if e["first_contact_step"] is not None]
    rate = lambda xs: float(np.mean([e["success"] for e in xs])) if xs else None  # noqa: E731
    d = dict(
        n=len(eps), success_rate=rate(eps),
        failures={k: sum(e["category"] == k for e in failed) for k in CATEGORIES if any(e["category"] == k for e in failed)},
        tilted_share=len(tilted) / len(eps), success_when_tilted=rate(tilted), success_when_upright=rate(upright),
        ended_tipped_share=float(np.mean([ended_tipped(e) for e in eps])),
        median_steps_contact_to_tilt=float(np.median(contact_to_tip)) if contact_to_tip else None,
        median_dist_at_tilt_cm=float(np.median([e["dist_at_tip"] for e in tilted]) * 100) if tilted else None,
        tilted_share_tall=float(was_tilted[slender >= np.median(slender)].mean()),
        tilted_share_short=float(was_tilted[slender < np.median(slender)].mean()),
        median_height_over_width=float(np.median(slender)),
    )
    share = lambda k: d["failures"].get(k, 0) / len(failed) if failed else 0.0  # noqa: E731
    d["problem"] = ("not_pushing" if share("never_moved") >= NOT_PUSHING_SHARE else
                    "tipping" if share("tipped") >= TIPPING_SHARE else None)
    d["problem_setups"] = [i for i, e in enumerate(eps) if d["problem"] and e["category"] == PROBLEMS[d["problem"]][0]]
    return d


def format_diagnosis(d: dict) -> str:
    from rocky.learn.rescore import CATEGORIES, TILT_DEG

    pct = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    lines = [f"Evaluation: {d['n']} fixed episodes, deterministic policy. Success rate (independent check): {d['success_rate']:.0%}", "",
             "How the failed episodes ended (each failure has one category):"]
    lines += [f"- {k}: {n}  ({CATEGORIES[k]})" for k, n in sorted(d["failures"].items(), key=lambda kv: -kv[1])]
    lines += ["", f"The block tilted more than {TILT_DEG:.0f} degrees from upright at some step in {d['tilted_share']:.0%} of episodes "
              f"and was still tipped over at the end in {d['ended_tipped_share']:.0%}.",
              f"Success rate when it tilted: {pct(d['success_when_tilted'])}. Success rate when it stayed upright: {pct(d['success_when_upright'])}."]
    if d["median_steps_contact_to_tilt"] is not None:
        lines.append(f"The tilt starts {d['median_steps_contact_to_tilt']:.0f} control steps after the arm first touches the block (median), "
                     f"with the block still {d['median_dist_at_tilt_cm']:.1f} cm from the target, so it is knocked over at first contact.")
    lines.append(f"Blocks taller than the median height-to-width ratio ({d['median_height_over_width']:.2f}) tilted in "
                 f"{d['tilted_share_tall']:.0%} of episodes; shorter ones in {d['tilted_share_short']:.0%}.")
    return "\n".join(lines)


def problem_prompt(source: str, diagnosis: dict, train_steps: int, episode_steps: int = 100, env_kwargs: dict | None = None,
                   n_clips: int = 0, earlier: list[dict] = ()) -> str:
    """Ask for a revision of one reward that fixes the one problem its policy shows.

    `earlier`: [{source, diagnosis, train_steps}] for the rewards tried before this one, oldest first, so a
    revision that traded one problem for another is visible.
    """
    if diagnosis["problem"] not in PROBLEMS:
        raise ValueError(f"no revision prompt for problem {diagnosis['problem']!r}")
    attempts = [*earlier, dict(source=source, diagnosis=diagnosis, train_steps=train_steps)]
    parts = [task_text(episode_steps, env_kwargs), "", "Each reward below was used to train a policy from scratch, with these results."
             if len(attempts) > 1 else "The reward below was used to train a policy from scratch, with these results."]
    for i, a in enumerate(attempts):
        parts += ["", f"--- Reward {i + 1}, trained for {a['train_steps']:,} SAC steps ---", "```python", a["source"].rstrip(), "```", "",
                  format_diagnosis(a["diagnosis"])]
    parts += ["", f"About reward {len(attempts)}, the latest: " + PROBLEMS[diagnosis["problem"]][1]]
    if n_clips:
        parts += ["", f"The attached video shows {n_clips} evaluation episodes of the latest policy with this problem, one after "
                  "another (red block, green target marker, yellow arm)."]
    parts += ["", "Revise the latest reward so the policy learns to push the block to the target without this problem"
              + (" and without bringing back the problems of the earlier rewards. " if earlier else ". ")
              + "Change only what the problem needs and keep the parts that work."]
    return "\n".join(parts)
