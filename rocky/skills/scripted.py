"""Scripted skills: reach, touch, push. Inverse kinematics on the MuJoCo model, motion through the shim."""

from __future__ import annotations

import numpy as np

from rocky.sim.rewards import SUCCESS_THRESHOLD_M, push_success
from rocky.skills.registry import SkillResult, skill

PITCH = 1.3  # preferred gripper tilt below horizontal, rad (nearly straight down)
PITCHES = (PITCH, 0.9, None)  # tilts tried in order; None is position only, for the edge of reach
SAFE_Z = 0.10  # travel height above the table, metres
TRAVEL_HEIGHTS = (SAFE_Z, 0.08, 0.06)  # tried in order; lower ones only near the base
WAYPOINT_M = 0.005
REST_XY, REST_ABOVE_M = (0.12, 0.0), 0.015  # where the tip is left when the arm is put down, and how far above the table
REST_SEED = (0.0, -1.44, 1.58, 1.05, 0.0)  # arm joints of the folded rest pose, where the search for it starts
WRIST_ROLL = 4  # index of the wrist roll among the arm joints
TIP_RADIUS = 0.012  # rough half-width of the closed jaw tip
CORRECTION_GAIN, CORRECTION_MAX_M = 0.6, 0.03  # how fast and how far `move_to` leans against a sagging arm
PROBE_FROM_M = (0.205, 0.19)  # heights above the table a height probe may start from: over the tallest object the sim lab allows
PROBE_STEP_M, PROBE_SETTLE = 0.003, 4  # the probe comes down this far at a time, then holds for this many commands
PROBE_PRESS_M = 0.006  # the tip held this far above where it is sent (more than it was a moment ago) is resting on something
PROBE_FLOOR_M = 0.04  # the probe gives up this far above the table


class MotionError(ValueError):
    pass


def _table_z(robot) -> float:
    """Height of the table in the robot base frame: heights "above the table" are measured from here."""
    return float(getattr(robot, "table_z", 0.0))


def _xyz(v, n=3) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError(f"expected {n} finite numbers, got {v!r}")
    return a


def _solve(robot, xyz, seed, pitches=PITCHES):
    """IK with the preferred tilt, falling back to position only at the edge of reach."""
    for pitch in pitches:
        # The wrist roll is not needed to place the tip, and left free it wanders (it once turned the jaws
        # 150 degrees mid-push on the real arm), so it stays where the seed has it.
        q, err = robot.kin.solve(xyz, seed, pitch=pitch, locked=(WRIST_ROLL,))
        if err < 2e-3:
            return q
    raise MotionError(f"cannot reach {np.round(xyz, 3).tolist()} (inverse kinematics error {err * 100:.1f} cm)")


def move_to(robot, xyz, settle_tol: float = 0.004, pitches=PITCHES) -> None:
    """Move the gripper tip in a straight line to xyz. The gripper keeps its last command, so a held object stays held.

    A real arm hangs a little below where its joints are told to go (about 1 cm stretched out, from its own
    weight on soft servo gains). So once the commands have arrived, what is still missing between the
    measured tip and xyz is added to the aim, a part at a time, and that correction (`robot.ee_correction`,
    at most CORRECTION_MAX_M) is carried into the next move, where the arm hangs about as much.
    In sim the tip arrives where it is sent and the correction stays near zero.
    """
    xyz = robot.shim.check_ee_target(xyz)
    corr = np.asarray(getattr(robot, "ee_correction", np.zeros(3)), dtype=float)
    if np.any(corr) and not _reachable(robot, xyz + corr):
        corr = np.zeros(3)  # the lean learned elsewhere does not fit here (e.g. at the top of the reach)
    start = robot.ee_pos() + corr  # the aim the arm is at now
    goal = xyz + corr
    n = max(1, int(np.ceil(np.linalg.norm(goal - start) / WAYPOINT_M)))
    q = robot.joints()
    grip = q[5] if robot.shim.last_command is None else float(robot.shim.last_command[5])

    def send(q):
        for _ in range(40):  # the shim ramps the command at the speed cap
            cmd = robot.command(q)
            if robot.shim.stopped:
                raise MotionError("stopped")
            if robot.shim.last_report.rejected:
                raise MotionError(f"safety shim refused the motion: {robot.shim.last_report.rejected}")
            if np.allclose(cmd, q, atol=1e-6):
                break

    for i in range(1, n + 1):
        q = np.append(_solve(robot, start + (goal - start) * i / n, q[:5], pitches), grip)
        send(q)
    for i in range(40):  # let the arm catch up with the last command, then close what is left
        err = xyz - robot.ee_pos()
        if np.linalg.norm(err) < settle_tol:
            break
        if i >= 8 and i % 4 == 0:  # it has had time to arrive; the rest is sag
            # Sag is downward, so the aim only ever moves up, and sideways error is the arm still arriving.
            corr = np.array([0.0, 0.0, float(np.clip(corr[2] + CORRECTION_GAIN * err[2], 0.0, CORRECTION_MAX_M))])
            try:
                q = np.append(_solve(robot, xyz + corr, q[:5], pitches), grip)
            except MotionError:
                break
        robot.command(q)
    try:
        robot.ee_correction = corr
    except AttributeError:
        pass


def _reachable(robot, xyz, pitches=PITCHES) -> bool:
    try:
        _solve(robot, np.asarray(xyz, dtype=float), robot.joints()[:5], pitches)
        return True
    except MotionError:
        return False


def _travel_to(robot, xyz, pitches=PITCHES, above: float = 0.0) -> None:
    """Lift, cross at travel height, descend. Avoids sweeping objects on the way.
    `above` raises the crossing to at least that far over the table, for getting past something tall.

    Close to the base the arm cannot reach the full travel height, so the highest
    reachable one is used.
    """
    here = robot.ee_pos()
    if np.linalg.norm(here[:2] - xyz[:2]) > 0.01:
        for z in TRAVEL_HEIGHTS:
            z = max(_table_z(robot) + max(z, above), xyz[2])
            if _reachable(robot, [here[0], here[1], max(z, here[2])], pitches) and _reachable(robot, [xyz[0], xyz[1], z], pitches):
                break
        else:
            raise MotionError(f"cannot reach above {np.round(xyz[:2], 3).tolist()} at a safe height")
        if here[2] < z - 0.01:
            move_to(robot, [here[0], here[1], z], pitches=pitches)
        move_to(robot, [xyz[0], xyz[1], z], pitches=pitches)
    move_to(robot, xyz, pitches=pitches)


def _clear_view(robot, above: float = 0.0) -> None:
    """On the real arm, swing back above the rest spot so the overhead camera sees the table.
    In sim object positions are exact whatever the arm covers, so nothing moves."""
    if getattr(robot, "camera_sees_objects", False):
        tz = _table_z(robot)
        high = next((tz + max(h, above) for h in TRAVEL_HEIGHTS if _reachable(robot, [REST_XY[0], REST_XY[1], tz + max(h, above)])), None)
        if high is not None:
            _travel_to(robot, [REST_XY[0], REST_XY[1], high], above=above)


def _extent_along(spec, yaw: float, direction) -> float:
    """How far the object's surface is from its centre along a table direction."""
    if spec.shape == "box":
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([c * direction[0] + s * direction[1], -s * direction[0] + c * direction[1]])
        return float(abs(local[0]) * spec.size[0] + abs(local[1]) * spec.size[1])
    return float(spec.size[0])


def _yaw(robot, name: str) -> float:
    w, x, y, z = robot.object_quat(name)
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




def _swing(robot, goal) -> None:
    """A joint-space move to `goal`; the shim ramps it at the speed cap."""
    for _ in range(600):
        cmd = robot.command(goal)
        if robot.shim.stopped:
            raise MotionError("stopped")
        if robot.shim.last_report.rejected:
            raise MotionError(f"safety shim refused the motion: {robot.shim.last_report.rejected}")
        if np.allclose(cmd, goal, atol=1e-6) and np.allclose(robot.joints()[:5], goal[:5], atol=0.05):
            return


@skill("ready", "Raise the arm from rest to where plans start: tip forward and above everything on the table.",
       {"above?": "also rise above this height over the table, metres (for an object whose height is still a guess)"})
def ready(robot, above: float = 0.0) -> SkillResult:
    """The way out of rest. Plans are practised from this pose; from the folded rest pose the tip cannot rise
    straight up past a tall object, so a plan started there fails where its practice did not."""
    from rocky.io.backends import HOME
    from rocky.sim.task_env import start_pose

    tz = _table_z(robot)
    tallest = max([2 * robot.object_spec(n).half_height for n in robot.object_names()] + [float(above)])
    try:
        goal = np.append(start_pose(robot.kin, tz, tallest), HOME[5])
        here = robot.ee_pos()
        up = next((tz + h for h in TRAVEL_HEIGHTS if _reachable(robot, [here[0], here[1], max(tz + h, here[2])])), here[2])
        if here[2] < up - 0.01:
            move_to(robot, [here[0], here[1], up])  # straight up first, as rest came down
        _swing(robot, goal)
    except (MotionError, ValueError) as exc:
        return SkillResult(False, f"could not raise the arm: {exc}")
    return SkillResult(True, f"tip is {(robot.ee_pos()[2] - tz) * 100:.1f} cm above the table, ready")


@skill("rest", "Put the arm down near its base: lift, fold back, lower the tip to just above the table. Run before torque is cut.", {})
def rest(robot) -> SkillResult:
    """A limp arm falls from wherever it is, onto whatever is under it. From here it has 1.5 cm to fall."""
    tz = _table_z(robot)
    try:
        here = robot.ee_pos()
        up = next((tz + h for h in TRAVEL_HEIGHTS if _reachable(robot, [here[0], here[1], max(tz + h, here[2])])), here[2])
        if here[2] < up - 0.01:
            move_to(robot, [here[0], here[1], up])
        high = next(tz + h for h in TRAVEL_HEIGHTS if _reachable(robot, [REST_XY[0], REST_XY[1], tz + h]))
        q = robot.joints()
        # Seeded from the folded pose, not from where the arm is: from a pose a learned skill left it in,
        # the same tip position was once reached with the upper arm upright, which is no rest.
        # Jaws shut: an open jaw sticks out over the mat, where it hides objects from the overhead camera.
        goal = np.append(_solve(robot, [REST_XY[0], REST_XY[1], high], REST_SEED), robot.shim.limits.joint_low[5])
        goal[4] = 0.0  # wrist roll back to neutral, whatever the last skill left it at
        _swing(robot, goal)
        move_to(robot, [REST_XY[0], REST_XY[1], tz + REST_ABOVE_M])
    except (MotionError, StopIteration) as exc:
        return SkillResult(False, f"could not put the arm down: {exc}")
    gap = float(robot.ee_pos()[2] - tz)
    folded = bool(robot.joints()[1] < REST_SEED[1] + 0.5)
    return SkillResult(gap < 0.04 and folded, f"tip is {gap * 100:.1f} cm above the table near the base" + ("" if folded else ", but the arm is not folded"),
                       dict(tip_above_table_m=gap, folded=folded))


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


@skill("measure_height", "Lower the closed jaws onto the top of a named object and read its height from the arm's joints.",
       {"object": "object name"})
def measure_height(robot, object) -> SkillResult:
    """A camera looking down cannot tell how tall something is, and a guess that is centimetres out puts the jaws
    into the top of a can. So the height is felt for: the closed jaws come down the line the camera sees the
    object's top along (wherever on that line the top is, the tip meets it), and stop when the tip no longer
    follows its commands down. The arm's joints then say how high the top is."""
    tz = _table_z(robot)
    sight = getattr(robot, "top_sight", None)
    if sight is not None:
        eye, foot = (np.asarray(v, dtype=float) for v in sight(object))
    else:  # no camera geometry: straight down over where the object is
        pos = robot.locate(object)
        eye, foot = np.array([pos[0], pos[1], tz + 1.0]), np.array([pos[0], pos[1], tz])

    def on_line(z):
        return eye + (foot - eye) * (eye[2] - z) / (eye[2] - foot[2])

    closed = float(robot.shim.limits.joint_low[5])
    top = next((tz + h for h in PROBE_FROM_M if _reachable(robot, on_line(tz + h))), None)
    if top is None:
        return SkillResult(False, f"cannot reach high enough above {object} to come down on it")
    try:
        _travel_to(robot, on_line(top), above=top - tz)
        corr = np.asarray(getattr(robot, "ee_correction", np.zeros(3)), dtype=float)
        q, z, gaps, height = robot.joints(), top, [], None
        while z - PROBE_STEP_M > tz + PROBE_FLOOR_M:
            z -= PROBE_STEP_M
            q = np.append(_solve(robot, on_line(z) + corr, q[:5]), closed)
            for i in range(40 + PROBE_SETTLE):
                cmd = robot.command(q)
                if robot.shim.stopped:
                    raise MotionError("stopped")
                if robot.shim.last_report.rejected:
                    raise MotionError(f"safety shim refused the motion: {robot.shim.last_report.rejected}")
                if i >= PROBE_SETTLE and np.allclose(cmd, q, atol=1e-6):
                    break
            tip = robot.ee_pos()
            gap = float(tip[2] - z)
            before = gaps[-8:-2]  # how far the tip trailed its commands a moment ago, in free air
            if len(before) >= 4 and gap - float(np.median(before)) > PROBE_PRESS_M:
                height = robot.kin.jaws_bottom(robot.joints()) - tz  # what rests on the top is the jaws' lowest point
                break
            gaps.append(gap)
        move_to(robot, on_line(top))
    except MotionError as exc:
        return SkillResult(False, f"could not measure {object}: {exc}")
    if height is None:
        return SkillResult(False, f"came down to {PROBE_FLOOR_M * 100:.0f} cm above the table without touching {object}")
    was = 2 * robot.object_spec(object).half_height
    if hasattr(robot, "set_height"):
        robot.set_height(object, height)
    return SkillResult(True, f"{object} is {height * 100:.1f} cm tall by touch (it was taken to be {was * 100:.1f} cm)",
                       dict(height_m=height, was_m=float(was), touched_at=[float(v) for v in tip]))


@skill("push", "Push a named object across the table to a target point.",
       {"object": "object name", "to?": "target [x, y] in metres; defaults to the scene's target marker",
        "passes?": "maximum push attempts (default 3)"})
def push(robot, object, to=None, passes: int = 3) -> SkillResult:
    spec = robot.object_spec(object)
    target = robot.locate("target")[:2] if to is None else _xyz(to, 2)
    robot.shim.check_ee_target([target[0], target[1], SAFE_Z])
    tz = _table_z(robot)
    z = float(tz + np.clip(spec.half_height, 0.012, 0.03))  # push at mid-height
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
            lift = next((tz + h for h in TRAVEL_HEIGHTS if _reachable(robot, [back[0], back[1], tz + h])), z)
            move_to(robot, [back[0], back[1], lift])
            _clear_view(robot)
        except MotionError as exc:
            return SkillResult(False, f"pass {attempt}: {exc}", dict(final_dist_m=dist))
        dist = float(np.linalg.norm(robot.locate(object)[:2] - target))
    ok = push_success(robot.locate(object), [target[0], target[1], 0.0])
    return SkillResult(ok, f"{object} is {dist * 100:.1f} cm from the target", dict(final_dist_m=dist))
