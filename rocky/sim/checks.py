"""Fixed goal checks: what "done" means for a task, decided on the simulator's own record of an episode.

A task's goal is a list of checks from this file, each a small dict:

    [{"check": "moved", "object": "can", "forward_cm": 0, "left_cm": -5}, {"check": "squeezed", "object": "can", "newtons": 15}]

Gemini picks the checks and their arguments when it reads a command, before any plan exists. It never
writes the code that judges, and the tolerances are set here, not by the goal. Every check returns
`ok`, the number it measured (`value`, with `unit`), and `grade` in 0..1 that only steers the numeric
search (1 when ok). An episode succeeds when every check passes and the arm never touched the table.

The trace a check reads is recorded by rocky.sim.task_env.TaskSim: per control step, each object's true
position and tilt, the force each jaw puts on it, and what it is touching.
"""

from __future__ import annotations

import numpy as np

MOVE_TOL_CM = (0.8, 2.0)  # a move must end within 40% of its length of the asked spot, but never tighter or looser than this
MARKER_TOL_CM = 2.0
STILL_CM = 1.0  # an object that was to be left alone moved less than this
UPRIGHT_COS = 0.94  # about 20 degrees
REST_HEIGHT_CM = 0.8
HELD_FORCE_N = 0.2  # both jaws press at least this hard on an object that is held
TAP_CLEAR_CM = 0.3  # between taps the object leaves the table by at least this


def _obj(trace, name):
    if name not in trace["objects"]:
        raise ValueError(f"no object named {name!r}; the scene has {sorted(trace['objects'])}")
    return trace["objects"][name]


def _start(o):
    """Where the object was when the task began: its first position, or where an outside nudge left it (a nudge that
    comes before the arm touches the object moves the task with it; see TaskSim's disturbances)."""
    return o.get("start", o["pos"][0])


def _grade(err, tol, span):
    return float(np.clip(1.0 - max(0.0, err - tol) / span, 0.0, 1.0))


def _held(o):
    f = np.asarray(o["jaw_force"], dtype=float)
    return np.minimum(f[:, 0], f[:, 1]) >= HELD_FORCE_N


def _resting(o, trace) -> bool:
    """At the end: not in the jaws and not moving."""
    pos = np.asarray(o["pos"], dtype=float)
    return bool(not np.any(np.asarray(o["arm_touch"])[-3:]) and np.linalg.norm(pos[-1] - pos[-4]) < 0.002)


def moved(trace, object, forward_cm=0.0, left_cm=0.0):
    """The object ends at its start plus this offset on the table, resting."""
    o = _obj(trace, object)
    want = np.asarray(_start(o)[:2]) + np.array([forward_cm, left_cm]) / 100.0
    err = float(np.linalg.norm(np.asarray(o["pos"][-1][:2]) - want)) * 100
    tol = float(np.clip(0.4 * np.hypot(forward_cm, left_cm), *MOVE_TOL_CM))
    ok = err <= tol and _resting(o, trace)
    return dict(ok=ok, value=round(err, 2), unit="cm from the asked spot", limit=round(tol, 2), grade=_grade(err, tol, 8.0) * (1.0 if _resting(o, trace) else 0.7))


def at_marker(trace, object):
    """The object ends on the scene's marker, resting."""
    o = _obj(trace, object)
    if trace.get("marker") is None:
        raise ValueError("the scene has no marker")
    err = float(np.linalg.norm(np.asarray(o["pos"][-1][:2]) - np.asarray(trace["marker"]))) * 100
    ok = err <= MARKER_TOL_CM and _resting(o, trace)
    return dict(ok=ok, value=round(err, 2), unit="cm from the marker", limit=MARKER_TOL_CM, grade=_grade(err, MARKER_TOL_CM, 10.0))


def lifted(trace, object, cm=2.0):
    """At some moment the object was at least this far above where it started, off the table and in the jaws."""
    o = _obj(trace, object)
    cm = max(1.0, float(cm))
    z = np.asarray(o["pos"], dtype=float)[:, 2]
    rise = (z - z[0]) * 100
    good = _held(o) & ~np.asarray(o["on_table"])
    best = float(rise[good].max()) if good.any() else 0.0
    return dict(ok=best >= cm, value=round(best, 2), unit="cm lifted", limit=cm, grade=float(np.clip(best / cm, 0.0, 1.0)))


def resting(trace, object, upright=True):
    """The object ends lying still on the table (or on another object), out of the jaws; `upright` also asks
    that it is the same way up as it started."""
    o = _obj(trace, object)
    up = float(o["up"][-1])
    still = _resting(o, trace)
    supported = bool(o["on_table"][-1] or o["on_object"][-1])
    ok = still and supported and (up >= UPRIGHT_COS or not upright)
    return dict(ok=ok, value=round(up, 3), unit="cosine of its tilt from the start", limit=UPRIGHT_COS,
                grade=(0.4 if still else 0.0) + (0.2 if supported else 0.0) + 0.4 * float(np.clip((up - 0.5) / (UPRIGHT_COS - 0.5), 0, 1) if upright else 1.0))


def held(trace, object, cm=2.0):
    """The object ends in the jaws at least this far above where it started."""
    o = _obj(trace, object)
    cm = max(1.0, float(cm))
    rise = float(o["pos"][-1][2] - _start(o)[2]) * 100
    in_jaws = bool(_held(o)[-3:].all())
    return dict(ok=in_jaws and rise >= cm, value=round(rise, 2), unit="cm above its start at the end", limit=cm,
                grade=float(np.clip(rise / cm, 0, 1)) * (1.0 if in_jaws else 0.3))


def tapped(trace, object, times=1, on="table"):
    """While held in the jaws the object was brought down onto the table (or another object) this many
    separate times, leaving it in between."""
    o = _obj(trace, object)
    times = int(np.clip(times, 1, 10))
    touching = np.asarray(o["on_table"]) if on == "table" else np.array([on in s for s in o["on_object"]])
    if on != "table":
        _obj(trace, on)
    z = np.asarray(o["pos"], dtype=float)[:, 2]
    in_jaws = _held(o)
    count, armed, low = 0, False, z[0]
    for i in range(len(z)):
        if not in_jaws[i]:
            armed = False
            continue
        if not touching[i]:
            if not armed and (on != "table" or z[i] - z[0] >= TAP_CLEAR_CM / 100):
                armed = True
        elif armed:
            count, armed = count + 1, False
    return dict(ok=count >= times, value=count, unit="taps", limit=times, grade=float(np.clip(count / times, 0, 1)))


def squeezed(trace, object, newtons=5.0):
    """Both jaws pressed on the object at least this hard for a quarter of a second."""
    o = _obj(trace, object)
    newtons = max(1.0, float(newtons))
    f = np.min(np.asarray(o["jaw_force"], dtype=float), axis=1)
    n = max(1, int(round(0.25 / trace["dt"])))
    best = float(max((f[i:i + n].min() for i in range(0, max(1, len(f) - n + 1))), default=0.0))
    return dict(ok=best >= newtons, value=round(best, 1), unit="N held for 0.25 s", limit=newtons, grade=float(np.clip(best / newtons, 0, 1)))


def undisturbed(trace, object):
    """The object ends where it started, the same way up."""
    o = _obj(trace, object)
    err = float(np.linalg.norm(np.asarray(o["pos"][-1]) - np.asarray(_start(o)))) * 100
    ok = err <= STILL_CM and o["up"][-1] >= UPRIGHT_COS
    return dict(ok=ok, value=round(err, 2), unit="cm moved", limit=STILL_CM, grade=_grade(err, STILL_CM, 5.0))


def touched(trace, object):
    """The gripper touched the object and that touch left it where it was. The distance is measured from where the
    object was when the last touch began, so "move it, then touch it" can pass: the move is not held against the touch."""
    o = _obj(trace, object)
    touch = np.asarray(o["arm_touch"], dtype=bool)
    hit = bool(np.any(touch))
    began = 0
    if hit:
        last = int(np.flatnonzero(touch)[-1])
        gaps = np.flatnonzero(~touch[:last])
        began = int(gaps[-1]) + 1 if len(gaps) else 0
    began = min(began, len(o["pos"]) - 1)
    # with no earlier touch to measure from, the start is where the task began (after any outside nudge)
    err = float(np.linalg.norm(np.asarray(o["pos"][-1]) - np.asarray(o["pos"][began] if began else _start(o)))) * 100
    ok = hit and err <= 1.5 and o["up"][-1] >= UPRIGHT_COS
    return dict(ok=ok, value=round(err, 2), unit="cm moved (touched: %s)" % ("yes" if hit else "no"), limit=1.5,
                grade=(0.5 if hit else 0.0) + 0.5 * _grade(err, 1.5, 5.0))


def on_top(trace, object, of):
    """The object ends resting on top of the other one, out of the jaws."""
    a, b = _obj(trace, object), _obj(trace, of)
    pa, pb = np.asarray(a["pos"][-1]), np.asarray(b["pos"][-1])
    off = float(np.linalg.norm(pa[:2] - pb[:2])) * 100
    gap = float((pa[2] - a["half_height"]) - (pb[2] + b["half_height"])) * 100
    ok = _resting(a, trace) and of in a["on_object"][-1] and not a["on_table"][-1] and abs(gap) <= REST_HEIGHT_CM
    return dict(ok=ok, value=round(off, 2), unit="cm off-centre on it", limit=None,
                grade=1.0 if ok else 0.6 * _grade(off, 1.0, 10.0) * (1.0 if pa[2] > pb[2] else 0.5))


def toppled(trace, object):
    """The object ends lying on its side."""
    o = _obj(trace, object)
    up = float(o["up"][-1])
    return dict(ok=up < 0.5 and _resting(o, trace), value=round(up, 3), unit="cosine of its tilt from the start", limit=0.5,
                grade=float(np.clip((1.0 - up) / 0.5, 0, 1)))


def near(trace, object, of, cm=3.0):
    """The object ends with its centre within this distance of the other's edge, both the right way up, and
    the other one not moved."""
    a, b = _obj(trace, object), _obj(trace, of)
    cm = float(np.clip(cm, 1.0, 10.0))
    gap = (float(np.linalg.norm(np.asarray(a["pos"][-1][:2]) - np.asarray(b["pos"][-1][:2]))) - a["radius"] - b["radius"]) * 100
    b_moved = float(np.linalg.norm(np.asarray(b["pos"][-1]) - np.asarray(_start(b)))) * 100
    ok = gap <= cm and _resting(a, trace) and a["up"][-1] >= UPRIGHT_COS and b_moved <= STILL_CM
    return dict(ok=ok, value=round(gap, 2), unit="cm gap between them", limit=cm, grade=_grade(gap, cm, 10.0) * (1.0 if b_moved <= STILL_CM else 0.5))


CHECKS = dict(moved=moved, at_marker=at_marker, lifted=lifted, resting=resting, held=held, tapped=tapped, squeezed=squeezed,
              undisturbed=undisturbed, touched=touched, on_top=on_top, toppled=toppled, near=near)


def describe() -> str:
    """The checks as text for a prompt: name, arguments and what each means."""
    import inspect

    lines = []
    for name, fn in CHECKS.items():
        args = [p for p in inspect.signature(fn).parameters if p != "trace"]
        lines.append(f'- "{name}" ({", ".join(args)}): {" ".join(fn.__doc__.split())}')
    return "\n".join(lines)


def validate(goal, object_names, marker: bool = False) -> list[str]:
    """Problems with a goal, as sentences; empty when it can be judged."""
    import inspect

    problems = []
    if not isinstance(goal, list) or not goal:
        return ["the goal must be a non-empty list of checks"]
    for i, item in enumerate(goal):
        if not isinstance(item, dict) or item.get("check") not in CHECKS:
            problems.append(f"goal item {i}: \"check\" must be one of {sorted(CHECKS)}")
            continue
        params = inspect.signature(CHECKS[item["check"]]).parameters
        extra = set(item) - set(params) - {"check"}
        if extra:
            problems.append(f"goal item {i} ({item['check']}): unknown fields {sorted(extra)}")
        for key in ("object", "of"):
            if key in params and params[key].default is inspect.Parameter.empty and item.get(key) not in object_names:
                problems.append(f"goal item {i} ({item['check']}): \"{key}\" must be one of {sorted(object_names)}")
        if item["check"] == "at_marker" and not marker:
            problems.append(f"goal item {i}: the scene has no marker")
        for key, value in item.items():
            if key in ("forward_cm", "left_cm", "cm", "newtons", "times") and not isinstance(value, (int, float)):
                problems.append(f"goal item {i} ({item['check']}): {key} must be a number")
    return problems


def judge(trace, goal, extra=()) -> dict:
    """Every check on one episode. success = all of `goal` pass and the arm never touched the table.
    `extra` checks are measured and reported (required=False) but do not decide success."""
    results = []
    for required, items in ((True, goal), (False, extra)):
        for item in items:
            args = {k: v for k, v in item.items() if k != "check"}
            results.append(dict(CHECKS[item["check"]](trace, **args), check=item["check"], object=item.get("object"), required=required))
    clean = trace["arm_table_contacts"] == 0
    needed = [r for r in results if r["required"]]
    grade = float(np.mean([r["grade"] for r in needed] + [0.5 + 0.5 * r["grade"] for r in results if not r["required"]])) * (1.0 if clean else 0.5)
    return dict(success=bool(all(r["ok"] for r in needed) and clean), checks=results, grade=grade,
                arm_table_contacts=int(trace["arm_table_contacts"]), shim_rejections=int(trace["shim_rejections"]))
