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

Check and retry (`run_plan(robot, plan, check=True)`, off by default). A plan as written only reacts to the table
where it has a "look" step. With checks on, the same steps are run while the executor keeps comparing what it expects
with what the arm can sense: where the overhead camera sees each object (only objects the arm is not covering), and
the gripper's own reading. Four things are checked, none of them specific to a command:

  moved     an object the plan has not handled yet is seen somewhere else while the gripper is well away from it
            (so something else moved it): the plan re-aims, and the task carries on from the object's new place;
  empty     the jaws closed around an object and stopped on nothing;
  dropped   the jaws were holding an object and have since closed further (it slipped out);
  misplaced an object the plan let go of, or pushed, is seen away from where the plan was putting it.

On any of these the arm opens its jaws, gets out of the camera's way, looks again and redoes the steps from the first
one that set up for that object (its "open" step and the posture before it), at most MAX_RETRIES times in one plan; then
it stops and says why. Places the plan names relative to an object it has already picked up stay where they were, so a
dropped object is still taken to the place the plan meant.
"""

from __future__ import annotations

import numpy as np

from rocky.skills import grasp as G
from rocky.skills import scripted as S
from rocky.skills.registry import SkillResult, run_skill

MAX_STEPS = 80  # primitive steps one plan may run, repeats included
MAX_RETRIES = 3  # times one plan may go back and redo steps when a check fails
STALE_M = 0.007  # an object seen this far from where the plan has it has been moved
FAR_M = 0.10  # the gripper tip is clear of an object when it is this far from its edge, or CLEAR_ABOVE_M over its top
CLEAR_ABOVE_M = 0.03
PLACED_TOL_M = 0.025  # an object let go of should be seen within this of where the plan was putting it
SLIP_RAD = 0.006  # jaws holding something are stopped short of their command; within this of it they have lost it
SLIP_STEPS = 4  # for this many commands in a row
UNCOVER_RAD = 0.5  # the arm is swung at least this far (at the shoulder) from the bearing of anything it must not hide
RETRY_REACH_M = (0.13, 0.36)  # an object is only gone back for while it lies this far from the base
GLANCE_EVERY = 2  # commands between glances at the camera's view while the arm moves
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


class _Redo(Exception):
    """A check failed: steps have to be done again. Not a ValueError, so it passes through the skills untouched."""

    def __init__(self, kind: str, name: str, detail: str = ""):
        super().__init__(f"{name} {kind}" + (f" ({detail})" if detail else ""))
        self.kind, self.name = kind, name


class _Watched:
    """A robot whose every command is followed by a check. The command itself is the backend's own, so it goes
    through the safety shim exactly as before; everything else is passed straight on."""

    def __init__(self, robot, after):
        object.__setattr__(self, "_robot", robot)
        object.__setattr__(self, "_after", after)

    def __getattr__(self, key):
        return getattr(self._robot, key)

    def __setattr__(self, key, value):
        setattr(self._robot, key, value)

    def command(self, target):
        cmd = self._robot.command(target)
        self._after()
        return cmd


def flatten(steps, prefix="") -> list[tuple[str, dict]]:
    """The primitive steps in the order they run, repeats written out, each with its label."""
    out = []
    for i, s in enumerate(steps):
        label = f"{prefix}{i + 1}"
        if s["do"] == "repeat":
            for _ in range(int(np.clip(s["times"], 1, 10))):
                out += flatten(s["steps"], f"{label}.")
        else:
            out.append((label, s))
    return out


def first_object(plan: dict, names) -> str | None:
    """The first object a plan sets out to handle."""
    for _, s in flatten(plan["steps"]):
        for v in (s.get("around"), s.get("object") if s["do"] == "push" else None, (s.get("to") or {}).get("at") if isinstance(s.get("to"), dict) else None):
            if v in names:
                return v
    return None


class _Runner:
    def __init__(self, robot, check: bool = False):
        self.base = robot
        self.check = bool(check)
        self.robot = _Watched(robot, self._monitor) if check else robot
        robot = self.robot
        self.retries, self.events = 0, []
        self.home: dict = {}  # where each object was at the plan's last look: what the plan's places are measured from
        self.taken: dict = {}  # objects the plan has had in its jaws or pushed -> the step that took them
        self.ever_taken: dict = {}  # the same, not forgotten when steps are redone
        self.where: dict = {}  # where each object is believed to be now
        self.near: dict = {}  # the gripper has been close to it since it was last seen in place
        self.glimpse: dict = {}  # the last sighting of an object that looked out of place
        self.pending: dict = {}  # objects let go of -> where they should be seen
        self.segment: dict = {}  # object -> the step to go back to when it has to be handled again
        self.grip_at, self.closed_at, self.last_target = None, None, None
        self.watching, self.tick, self.slipping, self.loose = False, 0, 0, False
        self.swung = None  # the shoulder angle the arm was swung aside from
        self.snapshots: dict = {}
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
        self.index = 0
        self.look()

    # ---- what the plan knows about the table -----------------------------------------
    def look(self, at_step: int = -1, only_visible: bool = False):
        r = self.robot
        for n in r.object_names():
            if only_visible and n in self.seen and not self._visible(n):
                continue
            self.seen[n] = dict(pos=np.asarray(r.locate(n), dtype=float), spec=r.object_spec(n), yaw=S._yaw(r, n))
            self.where[n], self.near[n] = self.seen[n]["pos"].copy(), False
            if not (only_visible or self.ever_taken.get(n, -1) > at_step):
                # a place named relative to an object the plan picks up later than this look stays put when steps are redone
                self.home[n] = self.seen[n]["pos"].copy()

    def _spot(self, name) -> np.ndarray:
        """Where a point anchored on an object is measured from: where the object is now, until the plan has had it in
        its jaws (or pushed it); from then on, where it was, so "5 cm to the right" still means 5 cm from its old place."""
        return self.home[name] if name in self.taken else self.seen[name]["pos"]

    # ---- check and retry ---------------------------------------------------------------
    def _visible(self, name) -> bool:
        see = getattr(self.base, "can_see", None)
        if see is not None:
            return bool(see(name))
        return not getattr(self.base, "camera_sees_objects", False)  # a real camera: only trusted after the arm has cleared its view

    def _reach(self, name) -> float:
        spec = self.seen[name]["spec"]
        return float(np.hypot(spec.size[0], spec.size[1])) if spec.shape == "box" else float(spec.size[0])

    def _clear_of(self, name, tip, pos) -> bool:
        top = self.tz + 2 * self.seen[name]["spec"].half_height
        return bool(np.linalg.norm(tip[:2] - pos[:2]) > FAR_M + self._reach(name) or tip[2] - max(top, pos[2]) > CLEAR_ABOVE_M)

    def _monitor(self) -> None:
        """After every command: has the grip been lost, and is everything the camera can see where the plan has it?"""
        if not self.watching:
            return
        r = self.base
        if self.held is not None and not self.loose and r.shim.last_command is not None:
            # a jaw pressing on something is held short of its command; one that has reached it is pressing on nothing
            floor = max(float(r.shim.last_command[5]), float(r.shim.limits.joint_low[5]))
            self.slipping = self.slipping + 1 if float(r.joints()[5]) < floor + SLIP_RAD else 0
            if self.slipping >= SLIP_STEPS:
                raise _Redo("dropped", self.held, "the jaws closed further on their own")
        self.tick += 1
        if self.tick % GLANCE_EVERY:
            return
        tip = r.ee_pos()
        for n in self.seen:
            if n == self.held:
                continue
            if not self._clear_of(n, tip, self.where[n]):
                self.near[n] = True
                continue
            if not self._visible(n):
                continue
            pos = np.asarray(r.locate(n), dtype=float)
            if not self._clear_of(n, tip, pos):
                continue
            if n in self.pending:
                self._verify(n, pos)
            elif np.linalg.norm(pos[:2] - self.where[n][:2]) > STALE_M:
                last, self.glimpse[n] = self.glimpse.get(n), pos
                if last is None or np.linalg.norm(pos - last) > 0.003:
                    continue  # still moving (or rocking): wait until it is seen at rest
                if self.near[n]:  # the arm may have done that itself; take it as it is
                    self.where[n], self.near[n] = pos, False
                else:
                    raise _Redo("moved", n, f"{np.linalg.norm(pos[:2] - self.where[n][:2]) * 100:.1f} cm, with the gripper away from it")
            else:
                self.near[n] = False
                self.glimpse.pop(n, None)

    def _verify(self, name, pos) -> None:
        want = self.pending.pop(name)
        self.where[name], self.near[name] = pos, False
        off = float(np.linalg.norm(pos[:2] - want[:2]))
        if off > PLACED_TOL_M:
            raise _Redo("misplaced", name, f"seen {off * 100:.1f} cm from where it was being put")

    def _uncover(self, names) -> None:
        """Get the arm out of the overhead camera's line to these objects."""
        r = self.robot
        if all(self._visible(n) for n in names):
            return
        above = max((2 * o["spec"].half_height for o in self.seen.values()), default=0.0) + G.HOVER_M
        if getattr(self.base, "camera_sees_objects", False):
            S._clear_view(r, above=above)
            return
        # Straight up in the posture the gripper is in, then the whole arm swings aside at the shoulder. Nothing else
        # bends, so nothing dips towards the table on the way.
        tip = r.ee_pos()
        for z in (self.tz + max(above, S.SAFE_Z), self.tz + above, tip[2] + 0.03):
            if z <= tip[2] + 0.005:
                break
            try:
                S.move_to(r, [tip[0], tip[1], z], pitches=self.pitches() + (None,))
                break
            except S.MotionError:
                continue
        q, kin = G._arm_command(r), r.kin
        low, high = float(r.shim.limits.joint_low[0]), float(r.shim.limits.joint_high[0])
        bearing = lambda p: float(np.arctan2(p[1], p[0]))  # noqa: E731
        here = bearing(kin.fk(q[:5]))
        turned = q.copy()
        turned[0] += 0.1
        sign = 1.0 if bearing(kin.fk(turned[:5])) > here else -1.0
        taken = [bearing(self.where[n]) for n in self.seen]
        for d in sorted(np.linspace(-1.3, 1.3, 27), key=abs):
            turned = q.copy()
            turned[0] = q[0] + sign * d
            end = kin.fk(turned[:5])
            if all(abs(here + d - b) > UNCOVER_RAD for b in taken) and low <= turned[0] <= high and end[0] > 0.06 and abs(end[1]) < 0.26:
                self.swung = float(q[0])
                for _ in range(G._steps_for(r, 0, d)):
                    G._send(r, turned)
                    if abs(float(r.joints()[0]) - turned[0]) < 0.02:
                        break
                break
        if all(self._visible(n) for n in names):
            return
        spot = next((self.tz + max(h, above) for h in S.TRAVEL_HEIGHTS if S._reachable(r, [S.REST_XY[0], S.REST_XY[1], self.tz + max(h, above)])), None)
        if spot is not None:  # still in the way: fold back over the rest spot, as the real arm does
            S._travel_to(r, [S.REST_XY[0], S.REST_XY[1], spot], above=above)

    def _swing_back(self) -> None:
        r = self.robot
        if self.swung is None:
            return
        q = G._arm_command(r)
        steps = G._steps_for(r, 0, self.swung - q[0])
        q[0], self.swung = self.swung, None
        for _ in range(steps):
            G._send(r, q)
            if abs(float(r.joints()[0]) - q[0]) < 0.02:
                break

    def _still_held(self, name) -> bool:
        """After the jaws have closed further on their own: get out of the camera's way and see whether the object has
        landed on the table. If it is nowhere to be seen away from the gripper, it is still in the jaws, loosely (a can
        hanging by its rim reads the same as an empty gripper)."""
        self.swung = None
        self._uncover([name])
        see = getattr(self.base, "can_see", None)
        down = (bool(see(name)) if see is not None else True) and \
            float(np.linalg.norm(np.asarray(self.base.locate(name), dtype=float)[:2] - self.base.ee_pos()[:2])) > 0.05
        if not down:
            self._swing_back()
        return not down

    def _final_check(self) -> None:
        """At the end, look at whatever was put down and not seen since."""
        names = [n for n in self.pending if n != self.held]
        if not names:
            return
        self._uncover(names)
        for n in names:
            if n in self.pending and (self._visible(n) or getattr(self.base, "camera_sees_objects", False)):
                self._verify(n, np.asarray(self.base.locate(n), dtype=float))

    def _state(self) -> dict:
        return dict(tilt=self.tilt, jaws=self.jaws, jaws_object=self.jaws_object, inset=self.inset, around=self.around, span=self.span,
                    clear=self.clear, open_angle=self.open_angle, held=self.held, taken=dict(self.taken), grip_at=self.grip_at,
                    closed_at=self.closed_at, last_target=self.last_target)

    def _restart(self, flat, i: int) -> int:
        """The first step that set up for what step i is doing: the last "open" and the postures and looks just before it."""
        j = i
        while j > 0 and flat[j][1]["do"] != "open":
            j -= 1
        if flat[j][1]["do"] != "open":
            return i if flat[i][1]["do"] == "push" else 0
        while j > 0 and flat[j - 1][1]["do"] in ("posture", "look"):
            j -= 1
        return j

    def _recover(self, flat, i: int, redo: _Redo) -> int:
        """Act on a failed check; returns the step to carry on from."""
        self.slipping = 0
        if redo.kind == "dropped":
            try:
                if self._still_held(redo.name):
                    self.loose = True  # the gripper's reading says nothing more about this hold
                    self.events.append(dict(step=flat[i][0], kind="loose", object=redo.name, detail=f"{redo.name} is held loosely"))
                    self.log.append(dict(step=flat[i][0], do="check", note=f"{redo}, but it has not landed on the table: still held, carrying on"))
                    return i
            except (S.MotionError, ValueError) as exc:
                raise PlanError(f"could not get clear to look again after {redo}: {exc}") from None
        self.events.append(dict(step=flat[i][0], kind=redo.kind, object=redo.name, detail=str(redo)))
        self.log.append(dict(step=flat[i][0], do="check", note=f"{redo}: " + ("going back" if self.retries < MAX_RETRIES else "giving up")))
        if self.retries >= MAX_RETRIES:
            raise PlanError(f"gave up after {MAX_RETRIES} retries; the last problem, at step {flat[i][0]}: {redo}")
        self.retries += 1
        r, name = self.robot, redo.name
        self.slipping = 0
        if redo.kind == "moved" and self.held is not None:  # something else moved while this was being carried: aim again
            self.look(only_visible=True)
            self.home[name] = self.seen[name]["pos"].copy()
            return i
        try:
            if hasattr(r, "plan_step"):
                r.plan_step = f"{flat[i][0]} (opening after a failed check)"
            if self.held is not None or redo.kind in ("dropped", "empty"):
                G.set_gripper(r, self.open_angle if self.open_angle is not None else float(r.shim.limits.joint_high[5]) * 0.5)
            self.held = None
            if hasattr(r, "plan_step"):
                r.plan_step = f"{flat[i][0]} (getting clear to look)"
            self._uncover(list(self.seen))
        except (S.MotionError, ValueError) as exc:
            raise PlanError(f"could not get clear to look again after {redo}: {exc}") from None
        self.look(only_visible=True)
        self.glimpse.clear()
        self.pending.pop(name, None)
        far = float(np.linalg.norm(self.seen[name]["pos"][:2]))
        if not RETRY_REACH_M[0] <= far <= RETRY_REACH_M[1]:
            raise PlanError(f"stopped after {redo}: {name} is now {far * 100:.0f} cm from the base, out of the arm's reach")
        if redo.kind == "moved" or name not in self.ever_taken:  # moved by something else, or before the plan had hold of it: the task goes with it
            self.home[name] = self.seen[name]["pos"].copy()
        j = self.segment.get(name, self._restart(flat, i)) if name in self.ever_taken else self._restart(flat, i)
        j = min(j, i)
        for key, value in self.snapshots[j].items():
            setattr(self, key, dict(value) if key == "taken" else value)
        return j

    def point(self, p) -> np.ndarray:
        at, part = p["at"], p.get("part", "centre")
        if at == "base":
            xyz = np.array([0.0, 0.0, self.tz])
        elif at == "marker":
            m = self.robot.locate("target")
            xyz = np.array([m[0], m[1], self.tz])
        else:
            o, pos = self.seen[at], self._spot(at)
            hh = o["spec"].half_height
            xyz = np.array([pos[0], pos[1], self.tz + {"centre": hh, "top": 2 * hh, "bottom": 0.0}[part]])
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
        if self.held is not None:
            self.closed_at = None  # turning a held object moves its middle off the grip point: no telling where it will be put down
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
        self._let_go()
        G.set_gripper(r, self.open_angle)
        return f"jaws open {gap * 100:.1f} cm"

    def do_move(self, s):
        r = self.robot
        target = self.point(s["to"])
        self.last_target = target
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
        if self.held is not None:
            self.taken[self.held] = self.ever_taken[self.held] = self.index
            self.grip_at, self.closed_at, self.slipping, self.loose = float(at), self.last_target, 0, False
        elif self.check and self.around is not None:
            raise _Redo("empty", self.around, "the jaws closed on nothing")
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
        if self.held is not None:
            self.grip_at = float(r.joints()[5])
        return "squeezed"

    def do_release(self, s):
        r = self.robot
        angle = self.open_angle if self.open_angle is not None else float(r.shim.limits.joint_high[5]) * 0.5
        self._let_go()
        G.set_gripper(r, angle)
        if self.around is not None:
            self.clear = max(self.clear, 0.005)
        return "jaws open"

    def _let_go(self):
        """The jaws are about to open: whatever they held should stay where the plan has carried it."""
        if self.held is not None and self.closed_at is not None and self.last_target is not None:
            self.pending[self.held] = self.seen[self.held]["pos"] + (self.last_target - self.closed_at)
        self.held = None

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
        self.look(at_step=self.index)
        self.pending.clear()
        return "looked: " + ", ".join(f"{n} at {np.round(o['pos'][:2] * 100, 1).tolist()} cm" for n, o in self.seen.items())

    def do_push(self, s):
        name = s["object"]
        self.taken.setdefault(name, self.index)  # the place it is pushed to is measured from where it was, however often this is tried
        self.ever_taken.setdefault(name, self.index)
        self.segment.setdefault(name, self.index)
        to = self.point(s["to"])
        result = run_skill(self.robot, "push", {"object": name, "to": [float(to[0]), float(to[1])]})
        if self.check:
            self.pending[name] = np.array([to[0], to[1], 0.0])
            if not result.success:
                self.pending.pop(name)
                raise _Redo("misplaced", name, f"push: {result.message}")
        elif not result.success:
            raise PlanError(f"push: {result.message}")
        return result.message

    def run(self, steps):
        flat = flatten(steps)
        i = 0
        while True:
            if i >= len(flat):
                if not self.check:
                    return
                try:
                    self._final_check()
                    return
                except _Redo as redo:
                    i = self._recover(flat, len(flat) - 1, redo)
                    continue
                except (S.MotionError, ValueError) as exc:
                    raise PlanError(f"the last look: {exc}") from None
            label, s = flat[i]
            self.count += 1
            self.index = i
            if hasattr(self.robot, "plan_step"):
                self.robot.plan_step = label  # the simulator files what the arm touches under the step
            if self.count > MAX_STEPS:
                raise PlanError(f"more than {MAX_STEPS} steps")
            if self.check:
                self.snapshots[i] = self._state()
                if s["do"] == "open" and "around" in s:
                    self.segment[s["around"]] = self._restart(flat, i)
            try:
                self.watching = self.check
                note = getattr(self, f"do_{s['do']}")(s)
            except _Redo as redo:
                self.watching = False
                i = self._recover(flat, i, redo)
                continue
            except (S.MotionError, ValueError, KeyError) as exc:
                message = str(exc.args[0] if exc.args else exc)
                self.log.append(dict(step=label, do=s["do"], error=message))
                raise PlanError(f"step {label} ({s['do']}): {message}") from None
            finally:
                self.watching = False
            self.log.append(dict(step=label, do=s["do"], note=note))
            i += 1


SIDEWAYS_ROLL = -np.pi / 2  # wrist roll that puts the jaws level with each other and the wrist camera on top


def run_plan(robot, plan: dict, check: bool = False) -> SkillResult:
    """Carry a plan out on a robot backend. ok means every step ran; whether the task was done is judged elsewhere.
    `check` turns on check-and-retry (see the top of this file); `data["retries"]` says how often it went back."""
    problems = validate(plan, robot.object_names(), marker=getattr(robot.scene, "target", None) is not None if hasattr(robot, "scene") else False)
    if problems:
        return SkillResult(False, "; ".join(problems[:3]), dict(log=[], problems=problems))
    runner = _Runner(robot, check=check)
    extra = lambda: dict(log=runner.log, steps_run=runner.count, retries=runner.retries, events=runner.events)  # noqa: E731
    try:
        runner.run(plan["steps"])
    except PlanError as exc:
        return SkillResult(False, str(exc), extra())
    return SkillResult(True, f"ran {runner.count} steps" + (f", went back {runner.retries} time(s)" if runner.retries else ""), extra())
