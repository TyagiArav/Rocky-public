"""Plans: a skill written as a list of steps from a small fixed vocabulary, and the code that runs one.

A plan is data, not code. Gemini writes it (rocky.brain.author), the sim lab tries it on randomized copies
of the scene, and the steps are carried out here by tested routines that send every command through the
safety shim. Nothing in a plan can reach the motors any other way.

    {"steps": [
      {"do": "posture", "tilt_deg": 90, "jaws": "narrow", "object": "pen"},
      {"do": "open", "around": "pen", "extra_cm": 2},
      {"do": "move", "to": {"at": "pen", "part": "top", "up_cm": 4}, "path": "over"},
      {"do": "move", "to": {"at": "pen", "part": "centre"}},
      {"do": "close"},
      {"do": "move", "to": {"at": "pen", "part": "centre", "up_cm": 5}},
      {"do": "release"}]}

Points are named, not numbered: an anchor (an object as it was last seen, the scene's "marker", or the
robot's "base"), a part of it (centre, top, bottom) and offsets in centimetres forward (away from the
robot), left and up. A move takes the grip point there: the spot between the jaws, `inset_cm` back from
their tips, where the middle of a held object sits. LANGUAGE describes every step for a prompt.
"""

from __future__ import annotations

import numpy as np

from rocky.skills import grasp as G
from rocky.skills import scripted as S
from rocky.skills.registry import SkillResult, run_skill

MAX_STEPS = 80  # primitive steps one plan may run, repeats included
TILT_DEG = 75.0
TIP_FLOOR_M = 0.012  # the jaw tips reach 1 cm past the point the arm is aimed with, so this keeps them just off the table
JAW_MODES = ("radial", "sideways", "narrow", "wide")
PARTS = ("centre", "top", "bottom")
TUNABLE = dict(forward_cm=1.5, left_cm=1.5, up_cm=1.5, extra_cm=1.0, inset_cm=1.0, tilt_deg=12.0)  # how far the numeric search may move each number
LIMITS = dict(forward_cm=(-40, 45), left_cm=(-30, 30), up_cm=(-2, 30), extra_cm=(0.3, 5), inset_cm=(0.3, 5), tilt_deg=(0, 90),
              seconds=(0, 5), times=(1, 10), cm=(0.5, 9))
FIELDS = dict(
    posture=({"tilt_deg", "jaws", "object", "inset_cm"}, set()),
    open=({"around", "extra_cm", "cm"}, set()),
    move=({"to", "path"}, {"to"}),
    close=(set(), set()), release=(set(), set()), look=(set(), set()),
    squeeze=({"seconds"}, set()), wait=({"seconds"}, set()),
    repeat=({"times", "steps"}, {"times", "steps"}),
    push=({"object", "to"}, {"object", "to"}),
)

LANGUAGE = """\
A plan is JSON: {"steps": [step, step, ...]}. Steps run in order. Each step is an object with "do" and its fields.

Points. A point is {"at": <anchor>, "part": "centre" | "top" | "bottom", "forward_cm": f, "left_cm": l, "up_cm": u}.
<anchor> is an object's name (where the camera saw it when the plan started, or at the last "look"), "marker" (the
goal marker, if the scene has one) or "base" (the foot of the robot, on the table). "part" picks the object's
centre, the middle of its top face or the table under it (default centre; "marker" and "base" are on the table).
The offsets are in centimetres: forward is away from the robot, left is the robot's left, up is up. Right is negative left.

The grip point. Moves are aimed with the grip point: the spot midway between the two jaws, "inset_cm" back from their
tips (default 1.5). When the jaws are set around an object and closed on it, the object's centre line is at the grip point.
So to hold an object by its middle, move to {"at": name, "part": "centre"} and close; to carry it 5 cm to the right, move
to the same point with "left_cm": -5.

Steps:
- {"do": "posture", "tilt_deg": t, "jaws": mode, "object": name, "inset_cm": i}
    How the gripper is held in the moves that follow. tilt_deg: 90 points the jaws straight down, 0 holds them level
    (reaching forward). The arm takes the nearest tilt it can reach. jaws: which way the two jaws close:
    "narrow" / "wide" = across the narrow / long side of "object" seen from above (for tilts above about 60);
    "sideways" = jaws level with each other, closing left-right (for holding something from the side with a low tilt);
    "radial" = the wrist is not turned (jaws close along the line from the robot when pointing down, up-down when level).
    Defaults: tilt 75, jaws "radial". The wrist turns at the start of the next move, where the gripper then is.
- {"do": "open", "around": name, "extra_cm": e}   Open the jaws to the object's width (across the way the jaws close) plus e
    centimetres (default 1.5), and aim later moves so the object is between them (use this to grip a known object).
    Or {"do": "open", "cm": g}: a plain gap of g centimetres, centred on the grip point.
- {"do": "move", "to": point, "path": "line" | "over"}   Take the grip point to the point. "line" (default) goes straight
    there. "over" rises above everything on the table, crosses, and comes straight down: use it to get to an object without
    sweeping others, never while the jaws are around something tall.
- {"do": "close"}   Close the jaws until they stop on something, and keep holding it.
- {"do": "squeeze", "seconds": s}   Press with the gripper's full strength for s seconds, then go back to holding.
- {"do": "release"}   Open the jaws again to the last opening.
- {"do": "wait", "seconds": s}
- {"do": "look"}   Look again: later points use where the objects are now. Only works with nothing in the jaws.
- {"do": "repeat", "times": n, "steps": [...]}
- {"do": "push", "object": name, "to": point}   A skill the robot already has: slide the object across the table to the
    point with the closed jaw tip (within about 1 cm; best for things too wide or too flat to hold).

Limits of the body (a plan that ignores them fails in the simulator):
- The arm's base is at "base". It reaches from about 12 to 38 cm forward of it and 25 cm to either side.
- Jaws pointing down (tilt 60 to 90) work anywhere in that range, up to about 12 cm above the table.
- Jaws level (tilt 0 to 30) only work when the grip point is 24 to 34 cm from the base; closer than that the arm cannot
  fold up enough, and the tilt it takes instead is steeper. It cannot reach a level pose by moving in from the base side
  at low height: come down from above with the jaws already open around the object, or come in from above at a slant.
- The jaws are 8 cm long, hinged at the back like scissors, each about 1.5 cm wide. They hold things up to about 7 cm
  wide. Because they close like scissors, a wide or round thing held only by the tips is squeezed out forwards as they
  close: put it as deep between the jaws as the task allows (inset 2 to 3 cm for something 5 cm or wider).
- From above, an object can be gripped at most about its own height deep, and the tips never go lower than 0.8 cm above
  the table. Something taller than about 9 cm and wider than 5 cm cannot be gripped from above at all, because the jaw
  tips land on its rim: hold it from the side.
- A camera in a bracket is mounted on the gripper body. In the "sideways" posture it rides on top: its underside is
  1.5 cm above the grip point's level and it reaches forward to 4 cm behind the jaw tips. So held from the side, an object
  taller than the grip point by more than 1.5 cm cannot sit deeper than 4 cm from the tips, and a wide one that must sit
  deep has to be held within 1.5 cm of its top, where the camera passes over it.
- The gripper is weak: it squeezes with roughly 15 to 45 newtons at the tips and carries up to about 300 grams.
- A long thin thing held across the jaws lies level while the jaws point down. With a low tilt and the "sideways"
  posture the same grip stands it on end.
"""


class PlanError(ValueError):
    pass


def _num(step, key, default=None):
    v = step.get(key, default)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        raise PlanError(f"{key} must be a number, got {v!r}")
    lo, hi = LIMITS[key]
    return float(np.clip(v, lo, hi))


def validate(plan, object_names, marker: bool = False) -> list[str]:
    """Problems with a plan's form, as sentences; empty when it can be run."""
    problems: list[str] = []
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list) or not plan["steps"]:
        return ['a plan must be {"steps": [...]} with at least one step']
    count = [0]

    def point(p, where):
        if not isinstance(p, dict):
            problems.append(f"{where}: a point must be an object with \"at\"")
            return
        if p.get("at") not in list(object_names) + ["base"] + (["marker"] if marker else []):
            problems.append(f"{where}: \"at\" must be one of {sorted(object_names) + ['base'] + (['marker'] if marker else [])}, got {p.get('at')!r}")
        if p.get("part", "centre") not in PARTS:
            problems.append(f"{where}: \"part\" must be one of {list(PARTS)}")
        for k, v in p.items():
            if k in ("forward_cm", "left_cm", "up_cm"):
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    problems.append(f"{where}: {k} must be a number")
            elif k not in ("at", "part"):
                problems.append(f"{where}: unknown field {k!r} in a point")

    def walk(steps, prefix):
        for i, s in enumerate(steps):
            where = f"step {prefix}{i + 1}"
            count[0] += 1
            if not isinstance(s, dict) or s.get("do") not in FIELDS:
                problems.append(f"{where}: \"do\" must be one of {sorted(FIELDS)}")
                continue
            allowed, needed = FIELDS[s["do"]]
            where += f" ({s['do']})"
            if set(s) - allowed - {"do", "why"}:
                problems.append(f"{where}: unknown fields {sorted(set(s) - allowed - {'do', 'why'})}")
            if needed - set(s):
                problems.append(f"{where}: missing {sorted(needed - set(s))}")
            for k in ("tilt_deg", "inset_cm", "extra_cm", "cm", "seconds", "times"):
                if k in s and (isinstance(s[k], bool) or not isinstance(s[k], (int, float))):
                    problems.append(f"{where}: {k} must be a number")
            if s["do"] == "posture":
                if s.get("jaws", "radial") not in JAW_MODES:
                    problems.append(f"{where}: \"jaws\" must be one of {list(JAW_MODES)}")
                if s.get("jaws") in ("narrow", "wide") and s.get("object") not in object_names:
                    problems.append(f"{where}: jaws \"{s.get('jaws')}\" needs \"object\", one of {sorted(object_names)}")
            if s["do"] == "open" and "around" in s and s["around"] not in object_names:
                problems.append(f"{where}: \"around\" must be one of {sorted(object_names)}")
            if s["do"] == "push" and s.get("object") not in object_names:
                problems.append(f"{where}: \"object\" must be one of {sorted(object_names)}")
            if s["do"] in ("move", "push") and "to" in s:
                point(s["to"], where)
            if s["do"] == "move" and s.get("path", "line") not in ("line", "over"):
                problems.append(f"{where}: \"path\" must be \"line\" or \"over\"")
            if s["do"] == "repeat" and isinstance(s.get("steps"), list):
                if isinstance(s.get("times"), (int, float)):
                    count[0] += (int(np.clip(s["times"], 1, 10)) - 1) * len(s["steps"])
                walk(s["steps"], f"{prefix}{i + 1}.")

    walk(plan["steps"], "")
    if count[0] > MAX_STEPS:
        problems.append(f"the plan runs {count[0]} steps; the most allowed is {MAX_STEPS}")
    return problems


class _Runner:
    def __init__(self, robot):
        self.robot = robot
        self.tz = S._table_z(robot)
        self.tilt = np.radians(TILT_DEG)
        self.jaws, self.jaws_object = "radial", None
        self.inset = 0.015
        self.around, self.span, self.clear = None, 0.0, 0.0
        self.open_angle = None
        self.held = None
        self.count = 0
        self.log: list[dict] = []
        self.seen: dict = {}
        self.look()

    # ---- what the plan knows about the table -----------------------------------------
    def look(self):
        r = self.robot
        self.seen = {n: dict(pos=np.asarray(r.locate(n), dtype=float), spec=r.object_spec(n), yaw=S._yaw(r, n)) for n in r.object_names()}

    def point(self, p) -> np.ndarray:
        at, part = p["at"], p.get("part", "centre")
        if at == "base":
            xyz = np.array([0.0, 0.0, self.tz])
        elif at == "marker":
            m = self.robot.locate("target")
            xyz = np.array([m[0], m[1], self.tz])
        else:
            o = self.seen[at]
            hh = o["spec"].half_height
            xyz = np.array([o["pos"][0], o["pos"][1], self.tz + {"centre": hh, "top": 2 * hh, "bottom": 0.0}[part]])
        return xyz + np.array([_num(p, "forward_cm", 0.0), _num(p, "left_cm", 0.0), _num(p, "up_cm", 0.0)]) / 100.0

    def pitches(self):
        t = self.tilt
        steps = (0.0, -0.2, -0.4, -0.6) if t > 0.9 else (0.0, 0.15, 0.3, 0.45, 0.6, 0.8)
        return tuple(float(np.clip(t + d, 0.0, 1.55)) for d in steps)

    def width_of(self, name) -> float:
        """The object's size across the way the jaws will close on it."""
        o = self.seen[name]
        spec, yaw, pos = o["spec"], o["yaw"], o["pos"]
        if spec.shape != "box":
            return 2.0 * float(spec.size[0]) if (self.jaws != "radial" or self.tilt > 0.8) else 2.0 * spec.half_height
        if self.jaws in ("narrow", "wide") and self.jaws_object == name:
            pick = min if self.jaws == "narrow" else max
            return 2.0 * float(pick(spec.size[0], spec.size[1]))
        radial = pos[:2] / max(np.linalg.norm(pos[:2]), 1e-6)
        if self.jaws == "sideways":
            return 2.0 * S._extent_along(spec, yaw, np.array([-radial[1], radial[0]]))
        return 2.0 * S._extent_along(spec, yaw, radial) if self.tilt > 0.8 else 2.0 * spec.half_height

    # ---- poses -----------------------------------------------------------------------
    def _roll_for(self, q) -> float:
        kin = self.robot.kin
        if self.jaws == "radial":
            return 0.0
        if self.jaws == "sideways":
            return float(np.clip(SIDEWAYS_ROLL, kin.low[S.WRIST_ROLL], kin.high[S.WRIST_ROLL]))
        o = self.seen[self.jaws_object]
        _, direction = G.grasp_width(o["spec"], o["yaw"])
        if direction is None:
            return float(q[S.WRIST_ROLL])
        if self.jaws == "wide":
            direction += np.pi / 2
        want = np.array([np.cos(direction), np.sin(direction)])
        best, cost_best = float(q[S.WRIST_ROLL]), np.inf
        for roll in np.linspace(max(kin.low[S.WRIST_ROLL], -np.pi / 2), min(kin.high[S.WRIST_ROLL], np.pi / 2), G.ROLL_STEPS):
            trial = np.array(q[:5], dtype=float)
            trial[S.WRIST_ROLL] = roll
            o_xy = kin.jaw_axes(trial)[1][:2]
            n = np.linalg.norm(o_xy)
            if n < 0.3:
                continue
            cost = abs(o_xy[0] * want[1] - o_xy[1] * want[0]) / n + 0.02 * abs(roll - q[S.WRIST_ROLL])
            if cost < cost_best:
                best, cost_best = float(roll), cost
        return best

    def pose(self, grip_point):
        """(arm joints, tip position) that put the grip point at a table point in the current posture."""
        r, kin = self.robot, self.robot.kin
        floor = self.tz + TIP_FLOOR_M
        q = G._arm_command(r)[:5].copy()
        inset, pitches, tip = self.inset, self.pitches(), None
        for i in range(6):
            if i in (0, 2):
                q[S.WRIST_ROLL] = self._roll_for(q)
            a, o = kin.jaw_axes(q)
            side = self.span / 2 + self.clear
            tip = grip_point + a * inset - o * side
            if tip[2] < floor:
                if a[2] < -0.3:
                    inset = max(0.0, inset - (floor - tip[2]) / -a[2])
                    tip = grip_point + a * inset - o * side
                tip[2] = max(tip[2], floor)
            for pitch in pitches:
                q_new, err = kin.solve(tip, q, pitch=pitch, locked=(S.WRIST_ROLL,))
                if err < 2e-3:
                    break
            else:
                d = float(np.linalg.norm(grip_point[:2]))
                raise PlanError(f"cannot reach the point {d * 100:.0f} cm from the base, {(grip_point[2] - self.tz) * 100:.0f} cm above the table "
                                f"with the jaws tilted {np.degrees(self.tilt):.0f} degrees")
            q = q_new
        return q, tip

    def turn_wrist(self, roll: float):
        r = self.robot
        q = G._arm_command(r)
        if abs(q[S.WRIST_ROLL] - roll) < 0.02:
            return
        steps = G._steps_for(r, S.WRIST_ROLL, roll - q[S.WRIST_ROLL])
        q[S.WRIST_ROLL] = roll
        for _ in range(steps):
            G._send(r, q)
            if abs(r.joints()[S.WRIST_ROLL] - roll) < 0.03:
                break

    # ---- steps -----------------------------------------------------------------------
    def do_posture(self, s):
        if "tilt_deg" in s:
            self.tilt = np.radians(_num(s, "tilt_deg"))
        if "jaws" in s:
            self.jaws, self.jaws_object = s["jaws"], s.get("object")
        if "inset_cm" in s:
            self.inset = _num(s, "inset_cm") / 100.0
        return f"tilt {np.degrees(self.tilt):.0f}, jaws {self.jaws}"

    def do_open(self, s):
        r = self.robot
        low, high = (float(v[5]) for v in (r.shim.limits.joint_low, r.shim.limits.joint_high))
        if "around" in s:
            extra = _num(s, "extra_cm", 1.5) / 100.0
            width = self.width_of(s["around"])
            if width > G.MAX_WIDTH_M:
                raise PlanError(f"{s['around']} is {width * 100:.1f} cm across the way the jaws close, too wide for them (7.5 cm at most)")
            self.around, self.span, self.clear = s["around"], width, extra / 2
            gap = width + extra
        else:
            gap = _num(s, "cm", 4.0) / 100.0
            self.around, self.span, self.clear = None, gap, 0.0  # a plain gap is centred on the grip point
        fit = np.arcsin(np.clip((gap - G.JAW_GAP0_M) / max(G.JAW_LENGTH_M - self.inset, 0.02), np.sin(low), 1.0))
        self.open_angle = float(np.clip(fit + 0.05, low, high))
        self.held = None
        G.set_gripper(r, self.open_angle)
        return f"jaws open {gap * 100:.1f} cm"

    def do_move(self, s):
        r = self.robot
        target = self.point(s["to"])
        q, tip = self.pose(target)
        self.turn_wrist(float(q[S.WRIST_ROLL]))
        pitches = self.pitches()
        tip = r.shim.check_ee_target(tip)
        if s.get("path", "line") == "over":
            tallest = max((2 * o["spec"].half_height for o in self.seen.values()), default=0.0)
            S._travel_to(r, tip, pitches, above=tallest + G.HOVER_M)
        else:
            S.move_to(r, tip, pitches=pitches)
        a = r.kin.approach(r.joints()[:5])
        short = float(np.linalg.norm(r.ee_pos() - tip))
        blocked = f"; BLOCKED: the gripper stopped {short * 100:.1f} cm short of this, pressing on something" if short > 0.012 else ""
        return f"grip point at {np.round((target - [0, 0, self.tz]) * 100, 1).tolist()} cm (forward, left, up from the base), jaws tilted {np.degrees(np.arcsin(-a[2])):.0f} degrees" + blocked

    def do_close(self, s):
        at = G.close_until_stalled(self.robot)
        self.clear = 0.0
        self.held = self.around if at is not None else None
        if at is not None and self.around is None:
            self.span = float(self._gap(at))  # whatever it is, its middle is now this far from the fixed jaw
        return "the jaws closed on nothing" if at is None else f"the jaws stopped on something {self._gap(at) * 100:.1f} cm wide"

    def _gap(self, angle):
        return G.JAW_GAP0_M + (G.JAW_LENGTH_M - self.inset) * np.sin(angle)

    def do_squeeze(self, s):
        r = self.robot
        q = G._arm_command(r)
        q[5] = float(r.shim.limits.joint_low[5])
        for _ in range(max(1, int(_num(s, "seconds", 1.0) / self._dt()))):
            G._send(r, q)
        q[5] = max(q[5], float(r.joints()[5]) - G.CLOSE_LEAD_RAD)
        for _ in range(5):
            G._send(r, q)
        return "squeezed"

    def do_release(self, s):
        r = self.robot
        angle = self.open_angle if self.open_angle is not None else float(r.shim.limits.joint_high[5]) * 0.5
        G.set_gripper(r, angle)
        self.held = None
        if self.around is not None:
            self.clear = max(self.clear, 0.005)
        return "jaws open"

    def _dt(self):
        return float(getattr(self.robot, "control_dt", 0.05))

    def do_wait(self, s):
        q = G._arm_command(self.robot)
        for _ in range(max(1, int(_num(s, "seconds", 0.5) / self._dt()))):
            G._send(self.robot, q)
        return "waited"

    def do_look(self, s):
        if self.held is not None:
            raise PlanError("cannot look with something in the jaws")
        S._clear_view(self.robot, above=max((2 * o["spec"].half_height for o in self.seen.values()), default=0.0) + G.HOVER_M)
        self.look()
        return "looked: " + ", ".join(f"{n} at {np.round(o['pos'][:2] * 100, 1).tolist()} cm" for n, o in self.seen.items())

    def do_push(self, s):
        to = self.point(s["to"])
        result = run_skill(self.robot, "push", {"object": s["object"], "to": [float(to[0]), float(to[1])]})
        if not result.success:
            raise PlanError(f"push: {result.message}")
        return result.message

    def run(self, steps, prefix=""):
        for i, s in enumerate(steps):
            label = f"{prefix}{i + 1}"
            if s["do"] == "repeat":
                for _ in range(int(np.clip(s["times"], 1, 10))):
                    self.run(s["steps"], f"{label}.")
                continue
            self.count += 1
            if hasattr(self.robot, "plan_step"):
                self.robot.plan_step = label  # the simulator files what the arm touches under the step
            if self.count > MAX_STEPS:
                raise PlanError(f"more than {MAX_STEPS} steps")
            try:
                note = getattr(self, f"do_{s['do']}")(s)
            except (S.MotionError, ValueError, KeyError) as exc:
                message = str(exc.args[0] if exc.args else exc)
                self.log.append(dict(step=label, do=s["do"], error=message))
                raise PlanError(f"step {label} ({s['do']}): {message}") from None
            self.log.append(dict(step=label, do=s["do"], note=note))


SIDEWAYS_ROLL = -np.pi / 2  # wrist roll that puts the jaws level with each other and the wrist camera on top


def run_plan(robot, plan: dict) -> SkillResult:
    """Carry a plan out on a robot backend. ok means every step ran; whether the task was done is judged elsewhere."""
    problems = validate(plan, robot.object_names(), marker=getattr(robot.scene, "target", None) is not None if hasattr(robot, "scene") else False)
    if problems:
        return SkillResult(False, "; ".join(problems[:3]), dict(log=[], problems=problems))
    runner = _Runner(robot)
    try:
        runner.run(plan["steps"])
    except PlanError as exc:
        return SkillResult(False, str(exc), dict(log=runner.log, steps_run=runner.count))
    return SkillResult(True, f"ran {runner.count} steps", dict(log=runner.log, steps_run=runner.count))
