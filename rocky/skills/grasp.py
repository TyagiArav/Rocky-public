"""Pick and place: one routine, and the few numbers the sim lab tunes for each kind of object.

The routine is fixed code. It opens the jaws, comes down over the object from above with the fixed jaw
beside it, closes until the jaws stall, lifts, carries the object over the target, lowers it, lets go and
backs away. Every joint target goes out through `robot.command`, so it passes the safety shim like any
other skill. What is learned is `GraspParams`: how far down the object to hold it, how much room to leave
beside it, how wide to open, the tilt of the gripper, how high to carry and where to let go. The sim lab
searches those numbers on randomized copies of the object (rocky.learn.grasp_search) and a set that passes
the fixed success check on held-out setups is stored in the skill library with the sizes it covers.

Nothing here reads the object's position after the jaws close: on the real arm the object is then hidden
from the overhead camera. Where the object is in the gripper is worked out from how it was picked up.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np

from rocky.sim.rewards import SUCCESS_THRESHOLD_M, pick_place_success
from rocky.skills import scripted as S
from rocky.skills.library import SkillLibrary
from rocky.skills.registry import SkillResult, skill

LIBRARY = SkillLibrary()  # tests point this at a temporary folder
INTERACTION = "pick_place"
JAW_GAP0_M = 0.022  # gap between the jaws when they are parallel (gripper joint at 0)
JAW_LENGTH_M = 0.08  # hinge to tip
MAX_WIDTH_M = 0.075  # widest thing the jaws are asked to go around
TIP_FLOOR_M = 0.008  # the tip stays this far above the table (the shim's floor is 5 mm)
HOVER_M = 0.04  # the jaws line up this far above the object before coming down
CLOSE_LEAD_RAD = 0.15  # how far the gripper command runs ahead of the jaw while closing and holding
STALL_RAD, STALL_STEPS = 0.004, 4  # jaws that move less than this over this many commands have stopped,
STALL_LEAD_RAD = 0.08  # if the command is by then this far ahead of them
EMPTY_RAD = 0.05  # jaws that stop within this of fully closed hold nothing
ROLL_STEPS = 61  # wrist-roll angles tried when lining the jaws up with a box


@dataclass
class GraspParams:
    pitch: float = 1.3  # gripper tilt below horizontal, rad (pi/2 is straight down)
    open_extra: float = 0.3  # rad the jaws open beyond the angle that just fits around the object
    depth: float = 0.02  # how far below the object's top the jaw tips go, metres
    clear: float = 0.012  # gap left between the fixed jaw and the object on the way down, metres
    lift: float = 0.06  # how high above the table the object's underside is carried, metres
    release: float = 0.004  # how high above the table the object's underside is when the jaws open, metres

    def to_dict(self) -> dict:
        return {k: round(float(v), 5) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "GraspParams":
        return cls(**{f.name: float(d[f.name]) for f in fields(cls) if f.name in d})


# What the search may try. Wide enough to matter, narrow enough that every value is a sane motion.
PARAM_RANGES = dict(pitch=(1.0, 1.55), open_extra=(0.1, 0.7), depth=(0.008, 0.05), clear=(0.004, 0.03),
                    lift=(0.04, 0.09), release=(0.0, 0.015))


def grasp_width(spec, yaw: float) -> tuple[float, float | None]:
    """(width the jaws must span, table direction they should close along or None when any will do)."""
    if spec.shape != "box":
        return 2.0 * float(spec.size[0]), None
    sx, sy = float(spec.size[0]), float(spec.size[1])
    return (2.0 * sx, yaw) if sx <= sy else (2.0 * sy, yaw + np.pi / 2)


def _arm_command(robot) -> np.ndarray:
    return np.array(robot.joints() if robot.shim.last_command is None else robot.shim.last_command, dtype=float)


def _send(robot, q) -> np.ndarray:
    cmd = robot.command(q)
    if robot.shim.stopped:
        raise S.MotionError("stopped")
    if robot.shim.last_report.rejected:
        raise S.MotionError(f"safety shim refused the motion: {robot.shim.last_report.rejected}")
    return cmd


def _steps_for(robot, joint: int, change: float, extra: int = 30) -> int:
    """Commands needed to move one joint by `change` at the shim's speed cap, with some to spare."""
    return int(np.ceil(abs(change) / float(robot.shim.max_step()[joint]))) + extra


def set_gripper(robot, angle: float) -> float:
    """Drive the gripper joint to `angle` with the arm held still; returns where the jaw ended up."""
    q = _arm_command(robot)
    steps = _steps_for(robot, 5, angle - q[5])
    q[5] = angle
    for _ in range(steps):
        _send(robot, q)
        if abs(robot.joints()[5] - angle) < 0.03:
            break
    return float(robot.joints()[5])


def close_until_stalled(robot) -> float | None:
    """Close the jaws until they stop on something. Returns the jaw angle they stopped at, with the gripper
    left pressing, or None if they closed all the way (nothing between them).

    Stopped means the jaw has not moved over the last few commands although the command has run well ahead
    of it; a jaw that is merely slow to start has no such gap yet."""
    low = float(robot.shim.limits.joint_low[5])
    q = _arm_command(robot)
    seen = [float(robot.joints()[5])]
    for _ in range(_steps_for(robot, 5, seen[0] - low, extra=60)):
        q[5] = max(low, seen[-1] - CLOSE_LEAD_RAD)
        sent = float(_send(robot, q)[5])
        seen.append(float(robot.joints()[5]))
        if seen[-1] <= low + EMPTY_RAD:
            return None
        if len(seen) > STALL_STEPS and abs(seen[-1 - STALL_STEPS] - seen[-1]) < STALL_RAD and seen[-1] - sent > STALL_LEAD_RAD:
            return seen[-1]
    return seen[-1]


def align_roll(robot, direction: float) -> None:
    """Turn the wrist so the jaws close along a table direction (an angle from the x axis, rad)."""
    q = _arm_command(robot)
    low, high = robot.kin.low[S.WRIST_ROLL], robot.kin.high[S.WRIST_ROLL]
    want = np.array([np.cos(direction), np.sin(direction)])
    best, best_cost = q[S.WRIST_ROLL], np.inf
    for roll in np.linspace(max(low, -np.pi / 2), min(high, np.pi / 2), ROLL_STEPS):
        trial = q[:5].copy()
        trial[S.WRIST_ROLL] = roll
        o = robot.kin.jaw_axes(trial)[1][:2]
        n = np.linalg.norm(o)
        if n < 0.3:
            continue
        cost = abs(o[0] * want[1] - o[1] * want[0]) / n + 0.02 * abs(roll - q[S.WRIST_ROLL])  # off-line, then least turning
        if cost < best_cost:
            best, best_cost = roll, cost
    steps = _steps_for(robot, S.WRIST_ROLL, best - q[S.WRIST_ROLL])
    q[S.WRIST_ROLL] = best
    for _ in range(steps):
        _send(robot, q)
        if abs(robot.joints()[S.WRIST_ROLL] - best) < 0.03:
            break


def tip_target(robot, top_centre, depth: float, side: float, pitches) -> np.ndarray:
    """Where the tip goes so that the centre of the object's top is `depth` back along the jaws from the tips and
    `side` out from the fixed jaw. The jaws' directions depend on the pose, so the pose is solved a few times.
    A tip that would come closer to the table than TIP_FLOOR_M holds the object less deeply instead."""
    top_centre = np.asarray(top_centre, dtype=float)
    floor = S._table_z(robot) + TIP_FLOOR_M
    q = _arm_command(robot)[:5]
    tip = top_centre
    for _ in range(5):
        approach, opening = robot.kin.jaw_axes(q)
        tip = top_centre + approach * depth - opening * side
        if tip[2] < floor and approach[2] < -0.3:
            depth = max(0.0, depth - (floor - tip[2]) / -approach[2])
            tip = top_centre + approach * depth - opening * side
        q = S._solve(robot, tip, q, pitches)
    return tip


def pick_place(robot, object: str, target_xy, params: GraspParams) -> SkillResult:
    """Pick the object up and stand it on the table at `target_xy`. `data["stage"]` says how far it got."""
    p, tz = params, S._table_z(robot)
    spec, pos = robot.object_spec(object), np.asarray(robot.locate(object), dtype=float)
    target = np.asarray(target_xy, dtype=float)
    hh = float(spec.half_height)
    width, direction = grasp_width(spec, S._yaw(robot, object))
    low, high = (float(v[5]) for v in (robot.shim.limits.joint_low, robot.shim.limits.joint_high))
    pitches = (p.pitch, p.pitch - 0.2, p.pitch - 0.4)
    depth = min(p.depth, 2 * hh - TIP_FLOOR_M)
    stage, held = "approach", None

    def fail(message: str) -> SkillResult:
        return SkillResult(False, f"{stage}: {message}", dict(stage=stage, held_at=held))

    if width > MAX_WIDTH_M:
        return fail(f"{object} is {width * 100:.1f} cm across, too wide for the jaws")
    if depth < 0.004:
        return fail(f"{object} is {2 * hh * 100:.1f} cm tall, too flat to take from above")
    fit = np.arcsin(np.clip((width + 2 * p.clear - JAW_GAP0_M) / (JAW_LENGTH_M - depth), np.sin(low), 1.0))
    open_to = float(np.clip(fit + p.open_extra, low, high))
    top = np.array([pos[0], pos[1], tz + 2 * hh])
    side = width / 2
    over = 2 * hh + HOVER_M  # the arm crosses the table at least this high, so it clears the object it came for
    try:
        robot.shim.check_ee_target([target[0], target[1], tz + p.lift + 2 * hh])
        set_gripper(robot, open_to)
        S._travel_to(robot, top + [0.0, 0.0, HOVER_M], pitches, above=over)
        if direction is not None:
            align_roll(robot, direction)
        S.move_to(robot, tip_target(robot, top + [0.0, 0.0, HOVER_M], depth, side + p.clear, pitches), pitches=pitches)
        grasp_tip = tip_target(robot, top, depth, side + p.clear, pitches)
        S.move_to(robot, grasp_tip, pitches=pitches)
        stage = "grasp"
        held = close_until_stalled(robot)
        if held is None:
            set_gripper(robot, open_to)
            S.move_to(robot, grasp_tip + [0.0, 0.0, HOVER_M + depth], pitches=pitches)
            return fail(f"the jaws closed on nothing where {object} should be")
        stage = "lift"
        S.move_to(robot, grasp_tip + [0.0, 0.0, p.lift], pitches=pitches)
        if robot.joints()[5] <= low + EMPTY_RAD:
            return fail(f"{object} slipped out of the jaws while being lifted")
        stage = "carry"
        carry_top = np.array([target[0], target[1], tz + p.lift + 2 * hh])
        S.move_to(robot, tip_target(robot, carry_top, depth, side, pitches), pitches=pitches)
        if robot.joints()[5] <= low + EMPTY_RAD:
            return fail(f"{object} slipped out of the jaws while being carried")
        stage = "place"
        place_tip = tip_target(robot, [target[0], target[1], tz + p.release + 2 * hh], depth, side, pitches)
        S.move_to(robot, place_tip, pitches=pitches)
        set_gripper(robot, open_to)
        S.move_to(robot, place_tip + [0.0, 0.0, depth + HOVER_M], pitches=pitches)
        S._clear_view(robot, above=over)
        for _ in range(10):  # let the object settle before it is judged
            _send(robot, _arm_command(robot))
    except (S.MotionError, ValueError) as exc:
        return fail(str(exc.args[0] if exc.args else exc))
    now = np.asarray(robot.locate(object), dtype=float)
    dist = float(np.linalg.norm(now[:2] - target))
    ok = pick_place_success(now, robot.object_quat(object), target, hh, tz, SUCCESS_THRESHOLD_M)
    stage = "done" if ok else "placed"
    return SkillResult(ok, f"{object} is {dist * 100:.1f} cm from the target" + ("" if ok else ", or not standing on the table"),
                       dict(stage=stage, final_dist_m=dist, held_at=held))


def rehearse(robot, object: str, target_xy, params: GraspParams) -> dict:
    """The same pick-and-place in sim, on a copy of what the robot sees and from the pose its arm is in now.

    A real arm runs the routine only after this passes: the object ends on the target, the shim refused no
    command, and the arm never touched the table. It takes a fraction of a second."""
    from rocky.sim.pick_env import OBJECT, PickPlaceSim

    spec, pos = robot.object_spec(object), np.asarray(robot.locate(object), dtype=float)
    sim = PickPlaceSim(spec.shape, S._table_z(robot), max_joint_speed=float(np.max(robot.shim.limits.max_joint_speed)),
                       control_dt=float(getattr(robot, "control_dt", 0.05)))
    sim.reset(dict(object_xy=pos[:2].tolist(), target_xy=[float(v) for v in target_xy], yaw=S._yaw(robot, object),
                   half_size=[float(v) for v in spec.aabb], mass=0.05, friction=0.6, grip_torque=1.5,
                   start_joints=[float(v) for v in robot.joints()]))
    result = pick_place(sim, OBJECT, target_xy, params)
    out = sim.outcome()
    out.update(message=result.message, ok=bool(out["success"] and not out["shim_rejections"] and not out["arm_table_contacts"]))
    return out


@skill(INTERACTION, "Pick up a named object and put it down at a target point, with a grasp the sim lab learned for that kind of object.",
       {"object": "object name", "to?": "target [x, y] in metres; defaults to the scene's target marker"})
def pick_place_learned(robot, object, to=None) -> SkillResult:
    spec = robot.object_spec(object)
    table_z = S._table_z(robot)
    entry = LIBRARY.find(spec.shape, spec.aabb, interaction=INTERACTION, table_z=table_z)
    if entry is None:
        return SkillResult(False, f"no learned pick-and-place skill covers {object} ({spec.shape}, half-extents "
                                  f"{np.round(spec.aabb, 3).tolist()} m, table at z = {table_z:+.3f} m); it has to be learned first")
    target = robot.locate("target")[:2] if to is None else S._xyz(to, 2)
    params = GraspParams.from_dict(entry["params"])
    rehearsal = None
    if getattr(robot, "camera_sees_objects", False):  # a real arm: sim first, every time
        rehearsal = rehearse(robot, object, target, params)
        if not rehearsal["ok"]:
            return SkillResult(False, f"not run: the rehearsal in sim did not pass ({rehearsal['message']}; "
                                      f"{rehearsal['shim_rejections']} refused commands, {rehearsal['arm_table_contacts']} arm-table contacts) "
                                      f"(skill {entry['name']})", dict(skill=entry["name"], rehearsal=rehearsal, stage="rehearsal"))
    result = pick_place(robot, object, target, params)
    result.message += f" (skill {entry['name']})"
    result.data["skill"] = entry["name"]
    if rehearsal is not None:
        result.data["rehearsal"] = {k: rehearsal[k] for k in ("success", "final_dist_m", "shim_rejections", "arm_table_contacts")}
    return result
