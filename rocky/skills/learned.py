"""Learned skills: run a policy from the skill library on a robot backend.

The policy sees the same observation it trained on and its actions go out through `robot.command`,
so every joint target passes the safety shim exactly as a scripted skill's does.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from rocky.sim.push_env import home_arm, push_observation
from rocky.sim.rewards import SUCCESS_THRESHOLD_M, push_success
from rocky.skills.library import SkillLibrary
from rocky.skills.registry import SkillResult, skill

LIBRARY = SkillLibrary()  # tests point this at a temporary folder
DEFAULT_EPISODE_STEPS = 100
TRAINED_DT = 0.05  # control period of the training environment, seconds
TRAINED_SPEED = 1.0  # its joint speed cap, rad/s, unless the skill's entry says otherwise
SAG_FLOOR_M = 0.012  # a real arm's workspace floor is raised this much while a policy runs
# On a real arm the policy is abandoned when the object is this close to the edge of the mat the camera
# follows, the measured tip is this close to the table, or a joint is held this far from its command.
EDGE_X, EDGE_Y, TIP_MIN_M, LEAD_MAX = (0.10, 0.35), 0.15, 0.002, 0.30


class Abandoned(RuntimeError):
    """A learned skill was given up part-way; the arm is still powered and where it was."""


def _watch(robot, object: str, cmd, table_z: float) -> None:
    q = robot.joints()
    gap = float(robot.kin.fk(q)[2]) - table_z
    lead = float(np.abs(np.asarray(cmd) - q)[:5].max())
    p = robot.locate(object)
    if gap < TIP_MIN_M:
        raise Abandoned(f"the tip was {gap * 1000:.0f} mm above the table")
    if lead > LEAD_MAX:
        raise Abandoned(f"a joint was held {lead:.2f} rad from its command")
    if not (EDGE_X[0] < p[0] < EDGE_X[1] and abs(p[1]) < EDGE_Y):
        raise Abandoned(f"{object} was near the edge of the mat at {np.round(p[:2], 3).tolist()}")


@lru_cache(maxsize=4)
def _load(path: str, mtime: float):
    from stable_baselines3 import SAC

    return SAC.load(path, device="cpu")


def _go_home(robot, gripper: float, table_z: float = 0.0, tol: float = 0.02) -> None:
    home_q = home_arm(robot.kin, table_z)
    home = np.append(home_q, gripper)
    for _ in range(200):
        robot.command(home)
        if robot.shim.stopped or np.allclose(robot.joints()[:5], home_q, atol=tol):
            return


def run_push_policy(robot, model, object: str, target_xy, half_extents, steps: int, relative_obs: bool = True,
                    table_z: float = 0.0) -> None:
    """Start from the training home pose, then let the policy act for one episode.

    A policy step moves each joint by at most speed cap x control period. A robot that runs slower than
    training keeps the same step by using a longer period (0.4 rad/s x 0.125 s = 1.0 rad/s x 0.05 s): the
    episode is then the trained one in slow motion, and joint speeds are shown to the policy on its own clock."""
    slow = float(getattr(robot, "control_dt", TRAINED_DT)) / TRAINED_DT
    watched = bool(getattr(robot, "camera_sees_objects", False))  # a real arm
    gripper = float(robot.shim.limits.joint_low[-1])  # closed, as in training
    _go_home(robot, gripper, table_z)
    for _ in range(steps):
        if robot.shim.stopped:
            return
        obs = push_observation(robot.joints(), robot.joint_velocities() * slow, robot.ee_pos(), robot.locate(object),
                               robot.object_quat(object), target_xy, half_extents, relative_obs)
        action = np.clip(model.predict(obs, deterministic=True)[0], -1.0, 1.0)
        reference = robot.joints() if robot.shim.last_command is None else robot.shim.last_command
        target = np.array(reference, dtype=float)
        target[:5] += action * robot.shim.max_step()[:5]
        target[-1] = gripper
        cmd = robot.command(target)
        if watched and not robot.shim.stopped:
            _watch(robot, object, cmd, float(getattr(robot, "table_z", table_z)))


@skill("push_learned", "Push a named object to a target with a policy the sim lab trained for that kind of object.",
       {"object": "object name", "to?": "target [x, y] in metres; defaults to the scene's target marker"})
def push_learned(robot, object, to=None) -> SkillResult:
    spec = robot.object_spec(object)
    table_z = float(getattr(robot, "table_z", 0.0))
    entry = LIBRARY.find(spec.shape, spec.aabb, table_z=table_z)
    if entry is None:
        return SkillResult(False, f"no learned push skill covers {object} ({spec.shape}, half-extents "
                                  f"{np.round(spec.aabb, 3).tolist()} m, table at z = {table_z:+.3f} m); it is unfamiliar")
    target = np.asarray(robot.locate("target")[:2] if to is None else to, dtype=float)
    if target.shape != (2,) or not np.all(np.isfinite(target)):
        raise ValueError(f"expected [x, y], got {to!r}")
    robot.shim.check_ee_target([target[0], target[1], 0.10])
    path = LIBRARY.policy_path(entry)
    kw = entry.get("env_kwargs", {})
    args = (robot, _load(str(path), path.stat().st_mtime), object, target, spec.aabb,
            int(kw.get("max_episode_steps", DEFAULT_EPISODE_STEPS)), kw.get("relative_obs", True), kw.get("table_z", 0.0))
    try:
        if hasattr(robot, "slow_motion"):  # a real arm: the trained step, in slow motion, over a raised floor
            with robot.slow_motion(float(kw.get("max_joint_speed", TRAINED_SPEED)) * TRAINED_DT, SAG_FLOOR_M):
                run_push_policy(*args)
        else:
            run_push_policy(*args)
    except Abandoned as exc:
        return SkillResult(False, f"gave up pushing {object}: {exc} (skill {entry['name']})", dict(skill=entry["name"], abandoned=True))
    dist = float(np.linalg.norm(robot.locate(object)[:2] - target))
    ok = push_success(robot.locate(object), [target[0], target[1], 0.0], SUCCESS_THRESHOLD_M)
    return SkillResult(ok, f"{object} is {dist * 100:.1f} cm from the target (skill {entry['name']})",
                       dict(final_dist_m=dist, skill=entry["name"]))
