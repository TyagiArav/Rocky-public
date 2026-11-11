"""Scripted skills: reach, touch, push. Inverse kinematics on the MuJoCo model, motion through the shim."""

from __future__ import annotations

import numpy as np

from rocky.sim.rewards import SUCCESS_THRESHOLD_M, push_success
from rocky.skills.registry import SkillResult, skill

PITCH = 1.3  # preferred gripper tilt below horizontal, rad (nearly straight down)
SAFE_Z = 0.10  # travel height above the table, metres
TRAVEL_HEIGHTS = (SAFE_Z, 0.08, 0.06)  # tried in order; lower ones only near the base
WAYPOINT_M = 0.005
TIP_RADIUS = 0.012  # rough half-width of the closed jaw tip


class MotionError(ValueError):
    pass


def _xyz(v, n=3) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError(f"expected {n} finite numbers, got {v!r}")
    return a


def _solve(robot, xyz, seed):
    """IK with the preferred tilt, falling back to position only at the edge of reach."""
    for pitch in (PITCH, 0.9, None):
        q, err = robot.kin.solve(xyz, seed, pitch=pitch)
        if err < 2e-3:
            return q
    raise MotionError(f"cannot reach {np.round(xyz, 3).tolist()} (inverse kinematics error {err * 100:.1f} cm)")


def move_to(robot, xyz, settle_tol: float = 0.004) -> None:
    """Move the gripper tip in a straight line to xyz."""
    xyz = robot.shim.check_ee_target(xyz)
    start = robot.ee_pos()
    n = max(1, int(np.ceil(np.linalg.norm(xyz - start) / WAYPOINT_M)))
    q = robot.joints()
    grip = q[5]
    for i in range(1, n + 1):
        q_arm = _solve(robot, start + (xyz - start) * i / n, q[:5])
        q = np.append(q_arm, grip)
        for _ in range(40):  # the shim ramps the command at the speed cap
            cmd = robot.command(q)
            if robot.shim.stopped:
                raise MotionError("stopped")
            if robot.shim.last_report.rejected:
                raise MotionError(f"safety shim refused the motion: {robot.shim.last_report.rejected}")
            if np.allclose(cmd, q, atol=1e-6):
                break
    for _ in range(40):  # let the arm catch up with the last command
        if np.linalg.norm(robot.ee_pos() - xyz) < settle_tol:
            break
        robot.command(q)


def _reachable(robot, xyz) -> bool:
    try:
        _solve(robot, np.asarray(xyz, dtype=float), robot.joints()[:5])
        return True
    except MotionError:
        return False


def _travel_to(robot, xyz) -> None:
    """Lift, cross at travel height, descend. Avoids sweeping objects on the way.

    Close to the base the arm cannot reach the full travel height, so the highest
    reachable one is used.
    """
    here = robot.ee_pos()
    if np.linalg.norm(here[:2] - xyz[:2]) > 0.01:
        for z in TRAVEL_HEIGHTS:
            z = max(z, xyz[2])
            if _reachable(robot, [here[0], here[1], max(z, here[2])]) and _reachable(robot, [xyz[0], xyz[1], z]):
                break
        else:
            raise MotionError(f"cannot reach above {np.round(xyz[:2], 3).tolist()} at a safe height")
        if here[2] < z - 0.01:
            move_to(robot, [here[0], here[1], z])
        move_to(robot, [xyz[0], xyz[1], z])
    move_to(robot, xyz)


def _extent_along(spec, yaw: float, direction) -> float:
    """How far the object's surface is from its centre along a table direction."""
    if spec.shape == "box":
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([c * direction[0] + s * direction[1], -s * direction[0] + c * direction[1]])
        return float(abs(local[0]) * spec.size[0] + abs(local[1]) * spec.size[1])
    return float(spec.size[0])


def _yaw(robot, name: str) -> float:
    w, x, y, z = robot.data.body(name).xquat
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


@skill("reach", "Move the gripper tip to a point above the table.", {"xyz": "target [x, y, z] in metres, table frame"})
def reach(robot, xyz) -> SkillResult:
    xyz = robot.shim.check_ee_target(_xyz(xyz))
    try:
        _travel_to(robot, xyz)
    except MotionError as exc:
        return SkillResult(False, str(exc))
    err = float(np.linalg.norm(robot.ee_pos() - xyz))
    return SkillResult(err < 0.01, f"tip is {err * 100:.1f} cm from the target", dict(error_m=err))


@skill("touch", "Touch the top of a named object with the gripper tip.", {"object": "object name"})
def touch(robot, object) -> SkillResult:
    pos, spec = robot.locate(object), robot.object_spec(object)
    top = np.array([pos[0], pos[1], pos[2] + spec.half_height + 0.004])
    try:
        _travel_to(robot, top)
    except MotionError as exc:
        return SkillResult(False, str(exc))
    gap = float(np.linalg.norm(robot.ee_pos() - top))
    moved = float(np.linalg.norm(robot.locate(object)[:2] - pos[:2]))
    ok = gap < 0.01 and moved < 0.01
    return SkillResult(ok, f"tip is {gap * 100:.1f} cm from the top of {object}; it moved {moved * 100:.1f} cm",
                       dict(error_m=gap, object_moved_m=moved))


@skill("push", "Push a named object across the table to a target point.",
       {"object": "object name", "to?": "target [x, y] in metres; defaults to the scene's target marker",
        "passes?": "maximum push attempts (default 3)"})
def push(robot, object, to=None, passes: int = 3) -> SkillResult:
    spec = robot.object_spec(object)
    target = robot.locate("target")[:2] if to is None else _xyz(to, 2)
    robot.shim.check_ee_target([target[0], target[1], SAFE_Z])
    z = float(np.clip(spec.half_height, 0.012, 0.03))
    dist = float("inf")
    for attempt in range(1, int(passes) + 1):
        pos = robot.locate(object)
        delta = target - pos[:2]
        dist = float(np.linalg.norm(delta))
        if dist <= SUCCESS_THRESHOLD_M / 2:
            break
        u = delta / dist
        reach_back = _extent_along(spec, _yaw(robot, object), u) + TIP_RADIUS
        behind = pos[:2] - u * (reach_back + 0.02)
        end = target - u * reach_back
        try:
            _travel_to(robot, [behind[0], behind[1], z])
            move_to(robot, [end[0], end[1], z])
            back = end - u * 0.02  # back off so lifting does not drag the object
            move_to(robot, [back[0], back[1], z])
            lift = next((h for h in TRAVEL_HEIGHTS if _reachable(robot, [back[0], back[1], h])), z)
            move_to(robot, [back[0], back[1], lift])
        except MotionError as exc:
            return SkillResult(False, f"pass {attempt}: {exc}", dict(final_dist_m=dist))
        dist = float(np.linalg.norm(robot.locate(object)[:2] - target))
    ok = push_success(robot.locate(object), [target[0], target[1], 0.0])
    return SkillResult(ok, f"{object} is {dist * 100:.1f} cm from the target", dict(final_dist_m=dist))
