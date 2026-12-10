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
# The overhead camera cannot see an object the arm is over, which is most of a push. While it cannot, a real
# arm reckons where the object is from its own motion: nothing can be inside the jaw, so a low jaw that moves
# into the object's last place has pushed it out ahead (the object taken as a disc, the jaw as a bar JAW_R thick:
# the part of its last JAW_M that is below the object's top, since a jaw reaching over an object pushes nothing). The policy is shown that reckoned place, so it goes on
# pushing toward the target instead of chasing a stale one. A burst of pushing ends when the object (seen or
# reckoned) is within NEAR_M of the target, or has been reckoned BLIND_TRAVEL_M along since the camera last
# placed it. The arm then folds away for a clear look, and pushes again if that look does not pass the success
# check: LOOKS bursts at most, fewer when three in a row leave the object where it was (to within STALL_M).
# A burst that left it there had reckoned a push that did not happen (the jaw came down beside the object,
# not into it), so the next burst takes the jaw and object as SNUG_M closer before it counts a push.
NEAR_M, BLIND_TRAVEL_M, LOOKS, STALL_M, JAW_M, JAW_R, SNUG_M = 0.01, 0.06, 6, 0.005, 0.06, 0.008, 0.006
# A policy has only learned pushes of at least its training's shortest (`push_distance`, 5 cm unless the skill's
# entry says otherwise); asked for less, it comes down on the object. So a burst with less than that left is
# shown a target that far along the same line, and ends when the object is at, or level with, the real one.
MIN_PUSH_M = 0.05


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


def _pushed_out(place, tip, approach, radius: float, top: float):
    """Where an unseen object is at the least, given the jaw now at `tip` and pointing along `approach`:
    `place`, moved out of the part of the jaw that is below `top`, the height of the object's top."""
    tip, approach = np.asarray(tip, dtype=float), np.asarray(approach, dtype=float)
    if tip[2] >= top:
        return place  # the jaw is over the object, not against it
    low = JAW_M if approach[2] > -1e-6 else min(JAW_M, (top - tip[2]) / -approach[2])  # the jaw slopes up from its tip
    back = -low * approach[:2]
    along = float(np.clip(np.dot(place - tip[:2], back) / max(float(back @ back), 1e-12), 0.0, 1.0))
    nearest = tip[:2] + along * back
    gap = float(np.linalg.norm(place - nearest))
    if gap >= radius + JAW_R or gap < 1e-6:
        return place
    return nearest + (place - nearest) * (radius + JAW_R) / gap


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
                    table_z: float = 0.0, snug: float = 0.0, stop_at=None) -> str:
    """Start from the training home pose, then let the policy act for one episode. Returns why it ended:
    "steps" (the episode ran out), "stopped", or on a real arm "near" or "blind" (see NEAR_M, BLIND_TRAVEL_M).
    While a real arm hides the object from the camera, the policy is shown where the arm's own motion puts it.
    `stop_at`, on a real arm, is where the push should end when that is short of `target_xy` (see MIN_PUSH_M).

    A policy step moves each joint by at most speed cap x control period. A robot that runs slower than
    training keeps the same step by using a longer period (0.4 rad/s x 0.125 s = 1.0 rad/s x 0.05 s): the
    episode is then the trained one in slow motion, and joint speeds are shown to the policy on its own clock."""
    slow = float(getattr(robot, "control_dt", TRAINED_DT)) / TRAINED_DT
    watched = bool(getattr(robot, "camera_sees_objects", False))  # a real arm
    gripper = float(robot.shim.limits.joint_low[-1])  # closed, as in training
    _go_home(robot, gripper, table_z)
    seen_at = getattr(robot, "object_seen_at", None)  # when the camera last placed the object (a real arm)
    last_seen, blind = seen_at(object) if seen_at else None, 0.0
    radius = float(np.mean(half_extents[:2])) - snug  # see SNUG_M
    place = robot.locate(object).copy()  # the object as the policy is shown it: seen, or reckoned while hidden
    goal = np.asarray(target_xy if stop_at is None else stop_at, dtype=float)
    line = goal - place[:2]  # from the object to where the push should end
    for _ in range(steps):
        if robot.shim.stopped:
            return "stopped"
        if hasattr(robot, "step_end"):  # a real arm, still gliding through its last step: the arm as that step ends
            q, velocity = robot.step_end()
            tip = robot.kin.fk(q)
        else:
            q, velocity, tip = robot.joints(), robot.joint_velocities(), robot.ee_pos()
        obs = push_observation(q, velocity * slow, tip, place if watched else robot.locate(object),
                               robot.object_quat(object), target_xy, half_extents, relative_obs)
        action = np.clip(model.predict(obs, deterministic=True)[0], -1.0, 1.0)
        if hasattr(robot, "command_reference"):  # a real arm: the end of the step it is still gliding through
            reference = robot.command_reference()
        else:
            reference = robot.joints() if robot.shim.last_command is None else robot.shim.last_command
        target = np.array(reference, dtype=float)
        target[:5] += action * robot.shim.max_step()[:5]
        target[-1] = gripper
        cmd = robot.command(target)
        if watched and not robot.shim.stopped:
            z0 = float(getattr(robot, "table_z", table_z))
            _watch(robot, object, cmd, z0)
            where = robot.locate(object)
            seen = seen_at(object) if seen_at else None
            if seen_at is None or seen != last_seen:  # the camera placed it again
                last_seen, blind, place = seen, 0.0, where.copy()
            else:  # hidden: reckon it from the jaw
                q = robot.joints()
                moved = _pushed_out(place[:2], robot.kin.fk(q), robot.kin.approach(q), radius, z0 + 2 * half_extents[2] + 0.005)
                blind += float(np.linalg.norm(moved - place[:2]))
                place[:2] = moved
            if float(np.linalg.norm(place[:2] - goal)) <= NEAR_M or (stop_at is not None and float((goal - place[:2]) @ line) <= 0.0):
                return "near"  # at it, or (pushed toward a target beyond it) level with it
            if blind >= BLIND_TRAVEL_M:
                return "blind"
    return "stopped" if robot.shim.stopped else "steps"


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
    args = (robot, _load(str(path), path.stat().st_mtime), object)
    more = (spec.aabb, int(kw.get("max_episode_steps", DEFAULT_EPISODE_STEPS)), kw.get("relative_obs", True), kw.get("table_z", 0.0))
    watched = bool(getattr(robot, "camera_sees_objects", False))  # a real arm: push in bursts, look in between
    bursts, stalls, was = 0, 0, robot.locate(object)[:2].copy()
    try:
        for bursts in range(1, (LOOKS if watched else 1) + 1):
            aim, stop, left = target, None, target - robot.locate(object)[:2]
            shortest = float(kw.get("randomization", {}).get("push_distance", [MIN_PUSH_M])[0])
            if watched and 1e-6 < float(np.linalg.norm(left)) < shortest:
                aim, stop = target + left / np.linalg.norm(left) * (shortest - np.linalg.norm(left)), target
            if hasattr(robot, "slow_motion"):  # a real arm: the trained step, in slow motion, over a raised floor
                with robot.slow_motion(float(kw.get("max_joint_speed", TRAINED_SPEED)) * TRAINED_DT, SAG_FLOOR_M):
                    run_push_policy(*args, aim, *more, snug=SNUG_M * stalls, stop_at=stop)
            else:
                run_push_policy(*args, aim, *more, stop_at=stop)
            if not watched or robot.shim.stopped:
                break
            from rocky.skills.scripted import rest

            away = rest(robot)  # fold the arm off the mat so the camera sees the object whole
            if not away.success:
                return SkillResult(False, f"pushed {object} but could not fold the arm away to look: {away.message} "
                                          f"(skill {entry['name']})", dict(skill=entry["name"]))
            now = robot.locate(object)[:2].copy()
            stalls = stalls + 1 if float(np.linalg.norm(now - was)) < STALL_M else 0
            was = now
            if push_success(robot.locate(object), [target[0], target[1], 0.0], SUCCESS_THRESHOLD_M) or stalls >= 3:
                break
    except Abandoned as exc:
        return SkillResult(False, f"gave up pushing {object}: {exc} (skill {entry['name']})", dict(skill=entry["name"], abandoned=True))
    dist = float(np.linalg.norm(robot.locate(object)[:2] - target))
    ok = push_success(robot.locate(object), [target[0], target[1], 0.0], SUCCESS_THRESHOLD_M)
    looks = f", {bursts} push{'es' if bursts != 1 else ''} with a clear look after each" if watched else ""
    return SkillResult(ok, f"{object} is {dist * 100:.1f} cm from the target (skill {entry['name']}{looks})",
                       dict(final_dist_m=dist, skill=entry["name"], bursts=bursts))
