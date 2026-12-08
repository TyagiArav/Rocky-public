"""Gemini writes the skill: a command becomes a goal, a plan of steps, and a practised library entry.

    report = author("crush the soda can and move it right 5 cm", objects, table_z, client, image_png)

Told to do something it has no skill for, the robot works it out in sim before it moves:

  1. Task. Gemini reads the command and the scene and writes the goal as a list of fixed checks
     (rocky.sim.checks), adds any object the command asks it to imagine, and estimates what the camera
     cannot measure (weight, slipperiness). The goal is fixed from here on; nothing later can loosen it.
  2. Plan. Gemini writes the method as a plan of steps (rocky.skills.plan). The prompt gives it the step
     vocabulary and the limits of the arm's body, not a method.
  3. Practice. The plan runs on randomized copies of the scene, in parallel.
  4. Revise. Gemini is shown what happened: how many runs passed, each check's numbers, where the arm was
     blocked or what it touched in each step, one failed run step by step, and frames from it. It rewrites
     the plan. This repeats up to `max_revisions` times; the best plan so far is kept.
  5. Tune. The plan's numbers (offsets, tilt, jaw opening) are nudged by a cross-entropy search to make
     the same method more reliable. The steps themselves are Gemini's.
  6. Score. The fixed checks on held-out setups no earlier stage saw decide the result, and the plan joins
     the plan library only if it reaches `min_success`.

A plan is data. The code that carries it out is tested and sends every command through the safety shim,
so nothing Gemini writes runs as code, in sim or on the arm.
"""

from __future__ import annotations

import copy
import gc
import io
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rocky.io.backends import START_SPEED_CAP
from rocky.sim import checks
from rocky.sim.scene import TABLE_X, TABLE_Y
from rocky.skills import plan as P

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "experiments" / "results" / "on_request"
PLAN_LIBRARY = REPO / "data" / "skills" / "plans.json"
MIN_SUCCESS, HELDOUT_N, PRACTICE_N = 0.6, 200, 24
PRACTICE_SEED, TUNE_SEED, HELDOUT_SEED = 50_000, 60_000, 70_000
IMAGINED_SIZE_M = (0.004, 0.08)  # half-extents an imagined object may have
GOOD_ENOUGH = 0.9  # practice success at which revising stops
CLOSE = 0.05  # two plans whose practice scores are this close count as tied, and the shorter one is kept
REAL_HEIGHT_ERROR_M = 0.005  # practice for a real arm: its tip hangs low and the table's height is a measurement
_ENVS: dict = {}

TASK_PROMPT = """\
You are the planner of a small desktop robot arm (an SO-101: five joints and a two-jaw gripper, with a camera above
its table). Its user typed this command:

"{command}"

The picture is the camera's view of the table. These objects are on it (sizes are width x depth x height in cm,
positions are cm forward of the robot's base and cm to its left; the robot faces forward, its right is negative left):
{scene}

Write down what "done" means for this command, as a list of checks that a physics simulator will apply to practice
runs. You only choose checks and their arguments; the tolerances are fixed by the checks. Available checks:
{checks}

The arm's body: it reaches 12 to 38 cm forward of its base and 25 cm to either side; its jaws hold things up to about
7 cm wide; it squeezes with roughly 15 to 45 newtons and carries up to about 300 grams; it has one arm and no tools.

Rules:
- Use only what the command asks for. Do not add checks it does not imply, and do not leave out a part of it.
- Directions are from the robot's point of view: "right" is negative left_cm, "away" or "forward" is positive forward_cm.
- If the command asks you to imagine an object that is not on the table, add it under "imagine" with a realistic size
  and a free spot on the table (12 to 30 cm forward, within 15 cm left or right, not on another object).
  Shapes are "box" (size_cm = [length, width, height]), "cylinder" (size_cm = [diameter, height], standing upright) or
  "sphere" (size_cm = [diameter]). Something long and thin lying down is a box. yaw_deg turns a box on the table.
- For every object the task handles, estimate what the camera cannot see: its weight in grams and its sliding friction
  against smooth plastic (0.2 polished metal or glass, 0.5 cardboard or matte plastic, 1.0 rubber), as [low, high] ranges.
- For a check that needs a force (squeezed), estimate the force in newtons that the real thing would need.
- Be honest about the body. If a part of the command needs more than the body has (more force, more reach, a wider
  grip), still write its check with the true number, but put it under "beyond_body" instead of "goal", with the reason.
  Those checks are measured and reported to the user, and the robot does the rest of the command. Everything the body
  can do stays in "goal".

Reply with JSON only:
{{"understanding": "<one sentence: what the user wants>",
 "imagine": [{{"name": "<short_name>", "shape": "box", "size_cm": [14, 1, 1], "forward_cm": 20, "left_cm": 5, "yaw_deg": 30}}],
 "properties": {{"<object name>": {{"mass_g": [low, high], "friction": [low, high]}}}},
 "goal": [{{"check": "<name>", "object": "<object name>", "...": "..."}}],
 "beyond_body": [{{"check": "<name>", "object": "<object name>", "...": "...", "why": "<what the body lacks>"}}],
 "caveats": "<anything about the command the robot probably cannot really do, or empty>"}}
"""

PLAN_PROMPT = """\
You are the planner of a small desktop robot arm (an SO-101: five joints and a two-jaw gripper). You will write the
method for a task as a plan of steps. The plan is practised in a physics simulator on randomized copies of the scene
before the real arm runs it, so it must work when objects are a centimetre or two from where they are listed.

The command: "{command}"

The scene (sizes are width x depth x height in cm; positions are cm forward of the robot's base and cm to its left):
{scene}

The plan succeeds when all of these checks pass and no part of the arm ever touches the table:
{goal}
{beyond}
The plan language:
{language}
{experience}Give two plans that use clearly different methods (a different grip, direction of approach, or use of a skill the robot
already has). Both are practised and the better one is kept. A search fine-tunes the numbers of the kept plan afterwards
(within about 1.5 cm and 12 degrees), so what matters most is that the method is right.
Reply with JSON only:
{{"plans": [{{"idea": "<two sentences: the method and why it suits this object and this arm>", "steps": [...]}},
           {{"idea": "<the other method>", "steps": [...]}}]}}
"""

REVISE_PROMPT = """\
{base}
You have tried {n_tried} plan(s) so far. Results on {n} practice runs each:
{history}

The better plan of the latest round ({label}):
{plan}

What happened with it:
{feedback}

The pictures are frames from one failed practice run of that plan, in order.
Work out why it fails from the evidence, then write two new plans. The first improves the best plan so far, fixing what
the evidence shows. The second tries a clearly different method, in case the first method cannot be made reliable.
A search fine-tunes the numbers of the final plan afterwards (within about 1.5 cm and 12 degrees), so spend this revision
on the method, the order of steps and the grip, not on centimetres. Reply with JSON only:
{{"diagnosis": "<what went wrong, from the evidence>",
 "plans": [{{"idea": "<the improved method>", "steps": [...]}}, {{"idea": "<the different method>", "steps": [...]}}]}}
"""


def _json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    raw = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    out = json.loads(raw)
    if not isinstance(out, dict):
        raise ValueError("the reply is not a JSON object")
    return out


def _dims_cm(o: dict) -> list[float]:
    s = [float(v) * 200 for v in o["size"]]
    if o["shape"] == "box":
        return s
    return [s[0], s[0], s[1]] if o["shape"] == "cylinder" else [s[0]] * 3


def describe_scene(objects: list[dict], marker=None) -> str:
    lines = []
    for o in objects:
        w, d, h = _dims_cm(o)
        extra = f", turned {np.degrees(o.get('yaw', 0.0)):.0f} degrees" if o["shape"] == "box" else ""
        lines.append(f"- \"{o['name']}\": {o.get('label', o['name'])}; a {o['shape']} {w:.1f} x {d:.1f} x {h:.1f} cm, centred {o['pos'][0] * 100:.1f} cm "
                     f"forward and {o['pos'][1] * 100:.1f} cm left{extra}" + (" (imagined)" if o.get("imagined") else ""))
    if marker is not None:
        lines.append(f"- \"marker\": a flat goal marker on the table, {marker[0] * 100:.1f} cm forward and {marker[1] * 100:.1f} cm left")
    return "\n".join(lines) if lines else "- (nothing)"


def _range(v, lo, hi, scale=1.0):
    if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(isinstance(c, (int, float)) for c in v):
        raise ValueError(f"expected [low, high], got {v!r}")
    a, b = sorted(float(np.clip(c * scale, lo, hi)) for c in v)
    return [a, b]


def _reach(shape, size) -> float:
    """Radius of the circle on the table an object can cover, whichever way it is turned."""
    return float(np.hypot(size[0], size[1])) if shape == "box" else float(size[0])


def _free_spot(pos, size, shape, scene, margin: float = 0.03) -> list[float]:
    """The nearest spot to `pos` where a new object is clear of everything already in the scene."""
    def clear(p):
        return all(np.linalg.norm(np.subtract(p, o["pos"])) >= _reach(shape, size) + _reach(o["shape"], o["size"]) + margin for o in scene)

    if clear(pos):
        return [float(pos[0]), float(pos[1])]
    grid = [(x, y) for x in np.arange(0.16, 0.31, 0.01) for y in np.arange(-0.16, 0.161, 0.01)]
    free = [g for g in grid if clear(g)]
    if not free:
        raise ValueError("there is no free spot on the table for the imagined object")
    best = min(free, key=lambda g: np.linalg.norm(np.subtract(g, pos)))
    return [float(best[0]), float(best[1])]


def read_task(client, command: str, objects: list[dict], image_png: bytes | None, marker=None, log=print) -> dict:
    """Step 1: the command as a goal (fixed checks), any imagined objects, and physical estimates."""
    prompt = TASK_PROMPT.format(command=command, scene=describe_scene(objects, marker), checks=checks.describe())
    problems, calls = [], []
    for attempt in range(3):
        ask = prompt if not problems else prompt + "\nYour last reply could not be used:\n" + "\n".join(f"- {p}" for p in problems) + "\nReply again with corrected JSON."
        reply = client.call("plan", ask, images=[image_png] if image_png else [], tag="task", temperature=0.2)
        calls.append(dict(stage="task", key=reply.key, log_dir=reply.log_dir, cost_usd=reply.cost_usd, replayed=reply.replayed))
        try:
            raw = _json(reply.text)
            scene = [dict(o) for o in objects]
            for im in raw.get("imagine") or []:
                size = [float(v) / 200.0 for v in im["size_cm"]]
                shape = im["shape"]
                size = {"box": size[:3], "cylinder": size[:2], "sphere": size[:1]}[shape]
                size = [float(np.clip(v, *IMAGINED_SIZE_M)) for v in size]
                pos = [float(np.clip(im["forward_cm"] / 100.0, TABLE_X[0] + 0.04, TABLE_X[1] - 0.06)), float(np.clip(im["left_cm"] / 100.0, TABLE_Y[0] + 0.06, TABLE_Y[1] - 0.06))]
                name = re.sub(r"[^a-z0-9_]", "_", str(im["name"]).lower()) or "thing"
                if name in [o["name"] for o in scene]:
                    raise ValueError(f"imagined object {name!r} has the name of an object already on the table")
                pos = _free_spot(pos, size, shape, scene)
                scene.append(dict(name=name, label=str(im.get("label", im["name"])), shape=shape, size=size, pos=pos,
                                  yaw=float(np.radians(im.get("yaw_deg", 0.0))), imagined=True))
            for name, props in (raw.get("properties") or {}).items():
                for o in scene:
                    if o["name"] == name:
                        o["mass"] = _range(props["mass_g"], 0.002, 0.5, 0.001)
                        o["friction"] = _range(props["friction"], 0.2, 1.2)
            names = [o["name"] for o in scene]
            problems = checks.validate(raw.get("goal"), names, marker is not None)
            beyond = raw.get("beyond_body") or []
            reasons = [str(b.pop("why", "")) if isinstance(b, dict) else "" for b in beyond]
            if beyond:
                problems += checks.validate(beyond, names, marker is not None)
            if not problems:
                return dict(command=command, understanding=str(raw.get("understanding", "")), caveats=str(raw.get("caveats", "")),
                            goal=raw["goal"], beyond=beyond, beyond_why=reasons, objects=scene, calls=calls)
        except (ValueError, KeyError, TypeError) as exc:
            problems = [f"{type(exc).__name__}: {exc}"]
        log(f"task reply unusable ({problems[0]}); asking again")
    raise ValueError(f"Gemini's task reply could not be used after 3 tries: {problems}")


# ---- practice --------------------------------------------------------------------------------
def _env(env_kwargs: dict):
    from rocky.sim.task_env import TaskSim

    key = json.dumps(env_kwargs, sort_keys=True)
    if key not in _ENVS:
        _ENVS[key] = TaskSim(**env_kwargs)
    return _ENVS[key]


def make_configs(n: int, seed: int, env_kwargs: dict) -> list[dict]:
    env, rng = _env(env_kwargs), np.random.default_rng(seed)
    return [env.sample_config(rng) for _ in range(n)]


def run_episode(plan: dict, goal, config: dict, env_kwargs: dict, detail: bool = True, check: bool = False) -> dict:
    """One run of a plan on one setup. `check` runs it with check-and-retry (rocky.skills.plan); a setup's "disturb"
    entry, if it has one, disturbs the run (rocky.sim.task_env)."""
    goal, extra = goal if isinstance(goal, tuple) else (goal, ())
    env = _env(env_kwargs)
    env.reset(config)
    retries, events = 0, []
    try:
        result = P.run_plan(env, plan, check=check)
        message, log_ = result.message, result.data.get("log", [])
        ran, retries, events = result.success, result.data.get("retries", 0), result.data.get("events", [])
    except Exception as exc:  # a physics blow-up or a bug: the run failed, the search goes on
        message, log_, ran = f"{type(exc).__name__}: {exc}", [], False
    try:
        env.settle(0.6)
    except Exception:
        pass
    out = env.judge(goal, extra)
    out.update(ran=ran, message=message, retries=retries, events=events, seconds=round(len(env.trace["gripper"]) * env.trace["dt"], 2),
               disturbance=env.trace.get("disturbance"), timing=_timing(env.trace))
    if detail:
        out.update(log=log_, touches={k: sorted(v) for k, v in env.trace["touches"].items()}, steps=env.trace["steps"])
    return out


def _timing(trace: dict) -> dict:
    """Per object: the control step at which the arm first touched it (None if never) and how many steps it was carried
    (held by both jaws, off the table). A disturbance is timed from these numbers of the undisturbed run."""
    out = {}
    for name, o in trace["objects"].items():
        pos = np.asarray(o["pos"], dtype=float)
        touch = np.flatnonzero(np.asarray(o["arm_touch"], dtype=bool) | (np.linalg.norm(pos - pos[0], axis=1) > 0.002))  # a light object can be knocked away between two samples
        carried = (np.min(np.asarray(o["jaw_force"], dtype=float), axis=1) >= checks.HELD_FORCE_N) & ~np.asarray(o["on_table"], dtype=bool)
        out[name] = dict(first_touch=int(touch[0]) if len(touch) else None, carried=int(carried.sum()))
    return out


def _batch(job):
    plan, goal, configs, env_kwargs, detail, *rest = job
    return [run_episode(plan, goal, c, env_kwargs, detail, *rest) for c in configs]


def _sweep() -> None:
    """Free unreachable objects now, in the main thread. A MuJoCo renderer that the garbage collector frees from one of the
    pool's helper threads blocks that thread for good (its drawing context belongs to the main thread), and with it every
    result the pool would hand back; so nothing may be left for the collector to find while the pool is busy."""
    gc.collect()


def practise(plan: dict, goal: list, configs: list[dict], env_kwargs: dict, pool=None, detail: bool = True, check: bool = False) -> list[dict]:
    if pool is None:
        return _batch((plan, goal, configs, env_kwargs, detail, check))
    n = max(1, getattr(pool, "_max_workers", 4))
    chunks = [configs[i::n] for i in range(n) if configs[i::n]]
    _sweep()
    parts = list(pool.map(_batch, [(plan, goal, c, env_kwargs, detail, check) for c in chunks]))
    out = [None] * len(configs)
    for i, part in enumerate(parts):
        out[i::n] = part
    return out


def summarize(episodes: list[dict]) -> dict:
    n = len(episodes)
    per_check = []
    for i, c in enumerate(episodes[0]["checks"]):
        vals = [e["checks"][i]["value"] for e in episodes]
        per_check.append(dict(check=c["check"], object=c.get("object"), required=c.get("required", True), passed=sum(e["checks"][i]["ok"] for e in episodes), of=n,
                              median=float(np.median(vals)), unit=c["unit"], limit=c["limit"]))
    return dict(success=sum(e["success"] for e in episodes) / n, n=n, grade=float(np.mean([e["grade"] for e in episodes])), checks=per_check,
                clean=sum(e["arm_table_contacts"] == 0 for e in episodes), completed=sum(e["ran"] for e in episodes))


def feedback(episodes: list[dict], plan: dict) -> str:
    """What happened in practice, as text for the model that wrote the plan."""
    s, n = summarize(episodes), len(episodes)
    lines = [f"{round(s['success'] * n)} of {n} practice runs passed every check."]
    for c in s["checks"]:
        limit = "" if c["limit"] is None else f"; needed: {c['limit']}"
        lines.append(f"- check {c['check']}({c['object']}){'' if c['required'] else ' [beyond the body, not required]'}: passed in {c['passed']} of {n} runs; median measured {c['median']:.2f} {c['unit']}{limit}")
    lines.append(f"- arm never touched the table: {s['clean']} of {n} runs")
    stops = Counter(re.sub(r"-?\d+\.\d+", "#", e["message"]) for e in episodes if not e["ran"])
    if stops:
        lines.append("Runs that stopped before the last step:")
        example = {re.sub(r"-?\d+\.\d+", "#", e["message"]): e["message"] for e in episodes if not e["ran"]}
        lines += [f"- {k} runs: {example[m]}" for m, k in stops.most_common(4)]
    touches, blocked = Counter(), Counter()
    for e in episodes:
        for step, what in e.get("touches", {}).items():
            for w in what:
                touches[(step, w)] += 1
        for entry in e.get("log", []):
            if "BLOCKED" in entry.get("note", ""):
                blocked[entry["step"]] += 1
    if touches:
        by_step: dict = {}
        for (step, w), k in touches.items():
            by_step.setdefault(step, []).append(f"{w} ({k} runs)")
        lines.append("What touched what, by step (touching the object you are gripping is expected; anything on the table is a failure):")
        order = sorted(by_step, key=lambda t: [int(v) for v in t.split(".")] if t else [0])
        lines += [f"- step {step or 'start'}: {', '.join(sorted(by_step[step]))}" for step in order]
    if blocked:
        lines.append("Moves that were blocked (the gripper pressed on something and stopped short): " +
                     ", ".join(f"step {k} in {v} runs" for k, v in sorted(blocked.items())))
    failed = next((e for e in episodes if not e["success"] and e.get("log")), None)
    if failed is not None:
        lines.append("One failed run, step by step:")
        seen_steps = Counter()
        for e in failed["log"]:
            seen_steps[e["step"]] += 1
            moved = _moved(failed.get("steps", {}).get(e["step"], {})) if seen_steps[e["step"]] == 1 else ""
            lines.append(f"- step {e['step']} ({e['do']}): {e.get('note') or 'ERROR: ' + e.get('error', '')}{moved}")
        lines.append("  at the end: " + "; ".join(f"{c['check']}({c['object']}) {'passed' if c['ok'] else 'FAILED'} with {c['value']} {c['unit']}" for c in failed["checks"])
                     + f"; arm-table contacts {failed['arm_table_contacts']}")
    return "\n".join(lines)


def _moved(step: dict) -> str:
    """What the objects did during one step (the simulator's truth), when it is worth saying."""
    notes = []
    for name, (p0, p1, up) in step.items():
        d = (np.asarray(p1) - np.asarray(p0)) * 100
        if np.linalg.norm(d) >= 0.7:
            notes.append(f"{name} moved {np.linalg.norm(d):.1f} cm during this step ({d[0]:+.1f} forward, {d[1]:+.1f} left, {d[2]:+.1f} up)"
                         + (" and is lying on its side" if up < 0.5 else ""))
    return (" | " + "; ".join(notes)) if notes else ""


def film(plan: dict, config: dict, env_kwargs: dict, every: int = 2, size=(480, 360)) -> list[np.ndarray]:
    """Frames of one run of a plan."""
    env = _env(env_kwargs)
    frames: list = []
    count = [0]

    def grab():
        count[0] += 1
        if count[0] % every == 0:
            frames.append(env.frame(*size))

    env.reset(config)
    frames.append(env.frame(*size))
    env.on_frame = grab
    try:
        P.run_plan(env, plan)
        env.settle(0.6)
    except Exception:
        pass
    finally:
        env.on_frame = None
    return frames


def _png(frame: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return buf.getvalue()


def strip(frames: list, n: int = 6) -> list[bytes]:
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    return [_png(frames[i]) for i in idx]


def save_video(frames: list, path: Path, fps: int = 20) -> None:
    import imageio.v3 as iio

    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(frames), fps=fps, codec="libx264", macro_block_size=8)


# ---- tuning the numbers ----------------------------------------------------------------------
def _numbers(plan: dict) -> list[tuple[list, str]]:
    """Paths to the plan's tunable numbers."""
    found = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                if k in P.TUNABLE and isinstance(v, (int, float)) and not isinstance(v, bool):
                    found.append((path + [k], k))
                else:
                    walk(v, path + [k])
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, path + [i])

    walk(plan.get("steps", []), ["steps"])
    return found


def _with(plan: dict, paths, base: np.ndarray, x: np.ndarray) -> dict:
    out = copy.deepcopy(plan)
    for (path, key), b, dx in zip(paths, base, x):
        node = out
        for p in path[:-1]:
            node = node[p]
        lo, hi = P.LIMITS[key]
        node[path[-1]] = round(float(np.clip(b + dx * P.TUNABLE[key], lo, hi)), 2)
    return out


def explicit(plan: dict) -> dict:
    """The plan with its unstated numbers written out (grip depth, jaw clearance), so the search can move them too.
    It runs exactly as before."""
    out = copy.deepcopy(plan)
    first = [True]

    def walk(steps):
        for s in steps:
            if s.get("do") == "posture" and first[0]:
                s.setdefault("inset_cm", 1.5)
                s.setdefault("tilt_deg", P.TILT_DEG)
                first[0] = False
            if s.get("do") == "open" and "around" in s:
                s.setdefault("extra_cm", 1.5)
            if s.get("do") == "repeat":
                walk(s.get("steps", []))

    walk(out.get("steps", []))
    return out


def tune(plan: dict, goal, env_kwargs: dict, pool, rounds: int = 5, population: int = 24, elites: int = 6, setups: int = 16,
         seed: int = 0, log=print) -> list[dict]:
    """Cross-entropy search over the plan's numbers. Returns candidate plans (each round's best, and the final
    mean); the caller picks among them and the plan as written on setups the search did not see."""
    paths = _numbers(plan)
    if not paths:
        return []
    base = np.array([_get(plan, p) for p, _ in paths], dtype=float)
    rng = np.random.default_rng(seed)
    mean, std = np.zeros(len(paths)), np.full(len(paths), 0.6)
    candidates = []
    for r in range(rounds):
        configs = make_configs(setups, TUNE_SEED + 1000 * seed + r, env_kwargs)
        xs = [mean] + [np.clip(mean + rng.normal(0, 1, len(paths)) * std, -2.0, 2.0) for _ in range(population - 1)]
        plans = [_with(plan, paths, base, x) for x in xs]
        jobs = [(p, goal, configs, env_kwargs, False) for p in plans]
        _sweep()
        results = list(pool.map(_batch, jobs)) if pool is not None else [_batch(j) for j in jobs]
        scores = np.array([np.mean([1.0 if e["success"] else 0.6 * e["grade"] for e in eps]) for eps in results])
        order = np.argsort(-scores)
        top = np.array([xs[i] for i in order[:elites]])
        mean, std = top.mean(axis=0), np.maximum(top.std(axis=0), 0.1)
        candidates.append(plans[order[0]])
        log(f"tune round {r + 1}/{rounds}: best {scores[order[0]]:.2f}, centre {scores[0]:.2f}")
    candidates.append(_with(plan, paths, base, mean))
    return candidates


def _get(plan, path):
    node = plan
    for p in path:
        node = node[p]
    return node


# ---- the whole pass ----------------------------------------------------------------------------
def ask_plan(client, prompt: str, names, marker, images=(), tag="plan", log=print) -> tuple[list[dict], dict, list]:
    """Plans from one Gemini reply, asked again (twice at most) if none can be run.
    Returns ([{"steps", "idea"}, ...], raw reply, calls). The reply may hold one plan or {"plans": [...]}."""
    problems, calls, raw = [], [], {}
    for _ in range(3):
        ask = prompt if not problems else prompt + "\nYour last reply could not be used:\n" + "\n".join(f"- {p}" for p in problems[:8]) + "\nReply again with corrected JSON."
        reply = client.call("plan", ask, images=list(images), tag=tag, temperature=0.4)
        calls.append(dict(stage=tag, key=reply.key, log_dir=reply.log_dir, cost_usd=reply.cost_usd, replayed=reply.replayed))
        good, problems = [], []
        try:
            raw = _json(reply.text)
            given = raw["plans"] if isinstance(raw.get("plans"), list) else [raw]
            for i, g in enumerate(given[:3]):
                found = P.validate(g, names, marker)
                if found:
                    problems += [f"plan {i + 1}: {f}" for f in found]
                else:
                    good.append(dict(steps=g["steps"], idea=str(g.get("idea", ""))))
        except (ValueError, KeyError, TypeError) as exc:
            problems = [f"the reply was not valid JSON ({exc})"]
        if good:
            return good, raw, calls
        log(f"{tag} reply unusable ({problems[0] if problems else 'no plans'}); asking again")
    return [], raw, calls


def author(command: str, objects: list[dict], table_z: float, client, image_png: bytes | None = None, marker=None,
           out_dir: Path | None = None, name: str | None = None, workers: int | None = None, max_revisions: int = 4,
           practice_n: int = PRACTICE_N, heldout_n: int = HELDOUT_N, min_success: float = MIN_SUCCESS,
           max_joint_speed: float = START_SPEED_CAP, control_dt: float = 0.05, do_tune: bool = True, task: dict | None = None,
           seed_plans: list[dict] | None = None, experience: str = "", height_error_m: float = 0.0, log=print) -> dict:
    """Read the command, have Gemini write and revise a plan in sim, tune it, score it on held-out setups.

    `task` (a saved reading of the command) and `seed_plans` (plans Gemini wrote for it earlier, e.g. at another
    arm speed) continue earlier work: the seeds are practised first, and Gemini is only asked again if they fall short."""
    t0 = time.time()
    workers = workers or max(1, (os.cpu_count() or 4) - 2)
    task = task or read_task(client, command, objects, image_png, marker, log)
    required, beyond, scene = task["goal"], task.get("beyond") or [], task["objects"]
    goal = (required, tuple(beyond))  # what practice is judged on: the required checks decide, the others are measured
    names = [o["name"] for o in scene]
    log(f"goal: {json.dumps(required)}" + (f"; beyond the body: {json.dumps(beyond)} ({'; '.join(task.get('beyond_why') or [])})" if beyond else ""))
    env_kwargs = dict(objects=[{k: v for k, v in o.items() if k in ("name", "shape", "size", "pos", "yaw", "mass", "friction", "rgba")} for o in scene],
                      table_z=float(table_z), marker=list(marker) if marker is not None else None,
                      max_joint_speed=float(max_joint_speed), control_dt=float(control_dt))
    if height_error_m:  # practise with the table up to this much higher or lower than the robot is told (a real arm sags)
        env_kwargs["randomization"] = dict(height_error_m=float(height_error_m))
    base = PLAN_PROMPT.format(command=command, scene=describe_scene(scene, marker),
                              goal="\n".join(f"- {json.dumps(g)}" for g in required), language=P.LANGUAGE,
                              experience=experience,
                              beyond=("These parts of the command were judged beyond the arm's body. They are measured and reported but not required; "
                                      "get as close as the body allows without risking the checks above:\n"
                                      + "\n".join(f"- {json.dumps(g)}" for g in beyond) + "\n") if beyond else "")
    configs = make_configs(practice_n, PRACTICE_SEED, env_kwargs)
    calls, attempts = list(task.get("calls", [])), []
    report = dict(experience=experience, command=command, name=name, understanding=task.get("understanding"), caveats=task.get("caveats"), goal=required, beyond=beyond, beyond_why=task.get("beyond_why") or [], objects=scene,
                  table_z=float(table_z), marker=list(marker) if marker is not None else None, env_kwargs=env_kwargs,
                  seeded=bool(seed_plans))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if seed_plans:
            plans, raw = [dict(steps=p["steps"], idea=p.get("idea", "")) for p in seed_plans[:3] if not P.validate(p, names, marker is not None)], {}
        else:
            plans, raw, c = ask_plan(client, base, names, marker is not None, [image_png] if image_png else [], "plan", log)
            calls += c
        best = None
        for revision in range(max_revisions + 1):
            if not plans:
                attempts.append(dict(revision=revision, label=f"{revision + 1}", plan=None, idea=None, diagnosis=raw.get("diagnosis"), success=0.0,
                                     grade=0.0, note="no usable plan in the reply"))
                break
            round_best = None
            for v, cand in enumerate(plans):
                episodes = practise(cand, goal, configs, env_kwargs, pool)
                s = summarize(episodes)
                plan = dict(steps=cand["steps"])
                attempt = dict(revision=revision, label=f"{revision + 1}{'abc'[v] if len(plans) > 1 else ''}", plan=plan, idea=cand.get("idea"),
                               diagnosis=raw.get("diagnosis"), success=s["success"], grade=s["grade"], checks=s["checks"], feedback=feedback(episodes, plan))
                attempts.append(attempt)
                log(f"plan {attempt['label']}: {s['success']:.0%} of {practice_n} practice runs ({len(plan['steps'])} steps): {str(cand.get('idea'))[:140]}")
                if round_best is None or (s["success"], s["grade"]) > (round_best[0]["success"], round_best[0]["grade"]):
                    round_best = (attempt, episodes)
                if best is None or _beats(attempt, best):
                    best = attempt
            if best["success"] >= GOOD_ENOUGH or revision == max_revisions:
                break
            latest, episodes = round_best
            failed = next((i for i, e in enumerate(episodes) if not e["success"]), 0)
            images = strip(film(latest["plan"], configs[failed], env_kwargs, every=max(3, int(round(0.15 / control_dt)))))
            history = "\n".join(f"- plan {a['label']}: {a['success']:.0%} passed ("
                                + ", ".join(f"{c['check']} {c['passed']}/{c['of']}" for c in a.get("checks", [])) + f"). Idea: {a.get('idea')}" for a in attempts)
            if best is not latest:
                history += f"\nThe best so far is plan {best['label']}: {json.dumps(best['plan'])}"
            prompt = REVISE_PROMPT.format(base=base.rsplit("Give two plans that use clearly different methods", 1)[0], n_tried=len(attempts), n=practice_n,
                                          history=history, label=f"plan {latest['label']}", plan=json.dumps(latest["plan"]), feedback=latest["feedback"])
            plans, raw, c = ask_plan(client, prompt, names, marker is not None, images, f"revise{revision + 1}", log)
            calls += c
        if best is not None:
            best["kept"] = True
        report.update(attempts=attempts, revisions=max(a["revision"] for a in attempts) if attempts else 0)
        if best is None:
            report.update(passed=False, reason="Gemini gave no plan that could be run", calls=calls, gemini_cost_usd=round(sum(c["cost_usd"] for c in calls), 4),
                          seconds=round(time.time() - t0, 1))
            return _finish(report, out_dir)
        chosen, practice_best = best["plan"], best["success"]
        report.update(gemini_plan=chosen, practice_success=practice_best, chosen_revision=best["revision"], chosen_label=best["label"])
        heldout = make_configs(heldout_n, HELDOUT_SEED, env_kwargs)
        untuned = summarize(practise(chosen, goal, heldout, env_kwargs, pool, detail=False))
        report["heldout_untuned"] = untuned
        log(f"held-out, Gemini's plan as written: {untuned['success']:.0%} of {heldout_n}")
        final, final_score = chosen, untuned
        if do_tune and untuned["success"] < 0.97 and best["grade"] > 0.15:
            candidates = tune(explicit(chosen), goal, env_kwargs, pool, log=log)
            val = make_configs(60, TUNE_SEED - 1, env_kwargs)
            a = summarize(practise(chosen, goal, val, env_kwargs, pool, detail=False))
            scored = [(summarize(practise(c, goal, val, env_kwargs, pool, detail=False)), c) for c in candidates]
            b, tuned = max(scored, key=lambda t: (t[0]["success"], t[0]["grade"])) if scored else (a, chosen)
            log(f"validation: as written {a['success']:.0%}, best tuned {b['success']:.0%}")
            if (b["success"], b["grade"]) > (a["success"], a["grade"]):
                final = tuned
                final_score = summarize(practise(tuned, goal, heldout, env_kwargs, pool, detail=False))
                log(f"held-out, tuned: {final_score['success']:.0%} of {heldout_n}")
            report["tuned"] = dict(validation_as_written=a["success"], validation_tuned=b["success"], kept=final is tuned)
        episodes = practise(final, goal, heldout[:48], env_kwargs, pool)
    report.update(plan=final, heldout=final_score, heldout_n=heldout_n, success=final_score["success"], passed=bool(final_score["success"] >= min_success),
                  min_success=min_success, final_feedback=feedback(episodes, final), calls=calls,
                  gemini_calls=len(calls), gemini_cost_usd=round(sum(c["cost_usd"] for c in calls), 4))
    if out_dir is not None:
        report.update(record(final, goal, heldout[:48], episodes, env_kwargs, Path(out_dir), control_dt))
    report["seconds"] = round(time.time() - t0, 1)
    log(f"{'PASSED' if report['passed'] else 'not good enough'}: {report['success']:.0%} on {heldout_n} held-out setups, "
        f"{report['gemini_calls']} Gemini calls (${report['gemini_cost_usd']:.3f}), {report['seconds']:.0f} s")
    return _finish(report, out_dir)


def record(plan: dict, goal, configs: list[dict], episodes: list[dict], env_kwargs: dict, out_dir: Path, control_dt: float = 0.05) -> dict:
    """A video (run.mp4) and a sheet of frames (frames.png) of one run: the first that passed, or the first."""
    from PIL import Image

    show = next((i for i, e in enumerate(episodes) if e["success"]), 0)
    frames = film(plan, configs[show], env_kwargs, every=1, size=(640, 480))
    save_video(frames, out_dir / "run.mp4", fps=int(round(1 / control_dt)))
    tiles = [frames[i] for i in np.linspace(0, len(frames) - 1, 8).astype(int)]
    sheet = Image.new("RGB", (640 * 4, 480 * 2))
    for i, f in enumerate(tiles):
        sheet.paste(Image.fromarray(f), (640 * (i % 4), 480 * (i // 4)))
    sheet.resize((1280, 480)).save(out_dir / "frames.png")
    return dict(video="run.mp4", frames="frames.png", video_shows="a held-out run that " + ("passed" if episodes[show]["success"] else "failed"))


def refilm(out_dir: Path) -> dict:
    """Record the video again from a saved report (no Gemini call)."""
    report = json.loads((Path(out_dir) / "report.json").read_text())
    kw = report["env_kwargs"]
    goal = (report["goal"], tuple(report.get("beyond") or []))
    configs = make_configs(report["heldout_n"], HELDOUT_SEED, kw)[:48]
    episodes = practise(report["plan"], goal, configs, kw)
    report.update(record(report["plan"], goal, configs, episodes, kw, Path(out_dir), kw.get("control_dt", 0.05)))
    return _finish(report, out_dir)


def _finish(report: dict, out_dir: Path | None) -> dict:
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def _beats(a: dict, b: dict) -> bool:
    """Whether practised plan `a` should replace `b`. Near a tie the plan with fewer steps wins: each extra step is
    one more thing the real arm can get wrong, and a push the robot already has beats a grasp written for the occasion."""
    if abs(a["success"] - b["success"]) > CLOSE:
        return a["success"] > b["success"]
    na, nb = len(a["plan"]["steps"]), len(b["plan"]["steps"])
    return na < nb if na != nb else (a["success"], a["grade"]) > (b["success"], b["grade"])


def seen_checks(goal: list[dict], before: dict, after: dict, unclear=()) -> list[dict]:
    """The goal's checks as the overhead camera can measure them after a run on the real arm: where things ended up
    on the table. `before` and `after` map object names to (x, y) in metres; `unclear` names objects the camera could
    not place cleanly afterwards. A check that needs more than positions (a lift, a tap, a squeeze, a tilt) comes back
    with ok None: not measured."""
    from rocky.sim import checks as C

    out = []
    for c in goal:
        name, row = c.get("object"), dict(check=c["check"], object=c.get("object"), ok=None, value=None, unit="not measured on the real arm")
        if name in before and name in after and name not in unclear:
            a, b = np.asarray(before[name], dtype=float)[:2], np.asarray(after[name], dtype=float)[:2]
            if c["check"] == "moved":
                asked = np.array([float(c.get("forward_cm", 0.0)), float(c.get("left_cm", 0.0))]) / 100
                err = float(np.linalg.norm(b - (a + asked))) * 100
                tol = float(np.clip(0.4 * np.linalg.norm(asked) * 100, *C.MOVE_TOL_CM))
                row.update(ok=bool(err <= tol), value=round(err, 2), unit="cm from the asked spot", limit=round(tol, 2))
            elif c["check"] == "undisturbed":
                err = float(np.linalg.norm(b - a)) * 100
                row.update(ok=bool(err <= C.STILL_CM), value=round(err, 2), unit="cm moved", limit=C.STILL_CM)
        elif name in unclear and c["check"] in ("moved", "undisturbed"):
            row.update(unit="the camera could not place it after the run")
        out.append(row)
    return out


# ---- the plan library --------------------------------------------------------------------------
def _key(command: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", command.lower()).strip()


def library_entries(path: Path = PLAN_LIBRARY) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def library_add(report: dict, path: Path = PLAN_LIBRARY) -> dict:
    entry = dict(command=report["command"], key=_key(report["command"]), goal=report["goal"], plan=report["plan"], table_z=report["table_z"],
                 beyond=report.get("beyond") or [], marker=report.get("marker"),
                 objects=[{k: o[k] for k in ("name", "shape", "size", "pos", "yaw", "mass", "friction") if k in o} | {"imagined": bool(o.get("imagined"))}
                          for o in report["objects"]],
                 heldout_success=report["success"], heldout_n=report["heldout_n"], added=time.strftime("%Y-%m-%d %H:%M"))
    entries = [e for e in library_entries(path) if e["key"] != entry["key"]] + [entry]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2))
    return entry


def experience(command: str, objects: list[dict], path: Path = PLAN_LIBRARY, most: int = 3) -> str:
    """What the robot already knows that may help with a new command: stored plans for other commands that handle an
    object of this scene, best first. Gemini is shown them as worked examples, not as the answer."""
    here = {o["name"] for o in objects}
    found = []
    for e in library_entries(path):
        used = {str(v) for step in e["plan"]["steps"] for v in ([step.get("object"), step.get("around")]
                + [t.get("at") for t in (step.get("to"),) if isinstance(t, dict)]) if v}
        if e["key"] != _key(command) and used & here:
            found.append((len(used & here), e["heldout_success"], e))
    found.sort(key=lambda t: (-t[0], -t[1]))
    if not found:
        return ""
    lines = ["Methods this robot has already learned for other commands with these objects (each passed its checks on the share of "
             "unseen setups shown). Borrow what fits, such as a grip that is known to hold; the task here is different:"]
    for _, _, e in found[:most]:
        lines.append(f'- "{e["command"]}" ({e["heldout_success"]:.0%}): {json.dumps(e["plan"])}')
    return "\n".join(lines) + "\n"


def library_find(command: str, objects: list[dict], table_z: float, path: Path = PLAN_LIBRARY, spread: float = 0.25) -> dict | None:
    """A stored plan for the same command, if the objects it names are here again at about the same size.

    A scan names objects afresh each time ("charger_adapter", then "charger_block"), so an object is matched by its
    name first and otherwise by shape and size; the entry comes back with its names changed to the ones here."""
    def alike(h, o):
        return h["shape"] == o["shape"] and len(h["size"]) == len(o["size"]) and all(abs(a - b) <= spread * b for a, b in zip(h["size"], o["size"]))

    for e in library_entries(path):
        if e["key"] != _key(command) or abs(e["table_z"] - table_z) > 0.01:
            continue
        here, names = {o["name"]: o for o in objects}, {}
        used = json.dumps({k: e.get(k) for k in ("goal", "plan", "beyond")})
        # an object the plan never names (a can standing by while the charger is pushed) need not be here again
        for o in (o for o in e["objects"] if not o.get("imagined") and json.dumps(o["name"]) in used):
            free = [h for n, h in here.items() if n not in names.values() and alike(h, o)]
            if not free:
                names = None
                break
            names[o["name"]] = min(free, key=lambda h: (h["name"] != o["name"], sum(abs(a - b) for a, b in zip(h["size"], o["size"]))))["name"]
        if names is None:
            continue
        if any(old != new for old, new in names.items()):
            text = json.dumps({k: e[k] for k in ("goal", "plan", "beyond", "objects")})
            for i, old in enumerate(names):  # two passes, so swapped names do not collide
                text = text.replace(json.dumps(old), f'"\x00{i}"')
            for i, new in enumerate(names.values()):
                text = text.replace(f'"\x00{i}"', json.dumps(new))
            e = dict(e, **json.loads(text))
        return e
    return None


def library_remove(command: str, path: Path = PLAN_LIBRARY) -> None:
    entries = [e for e in library_entries(path) if e["key"] != _key(command)]
    if path.exists():
        path.write_text(json.dumps(entries, indent=2))


# ---- a command, start to finish ------------------------------------------------------------------
def scene_of(robot) -> tuple[list[dict], float, list | None]:
    """The table as the robot sees it now: (objects, table height, marker)."""
    from rocky.skills import scripted as S

    objects = []
    for n in robot.object_names():
        spec, pos = robot.object_spec(n), robot.locate(n)
        objects.append(dict(name=n, shape=spec.shape, size=[float(v) for v in spec.size], pos=[float(pos[0]), float(pos[1])], yaw=S._yaw(robot, n)))
    scene = getattr(robot, "scene", None)
    marker = list(scene.target) if scene is not None and getattr(scene, "target", None) is not None else None
    return objects, S._table_z(robot), marker


def rehearse(entry: dict, objects: list[dict], table_z: float, marker=None, start_joints=None,
             max_joint_speed: float = START_SPEED_CAP, control_dt: float = 0.05) -> dict:
    """One run of a stored plan in sim on the scene exactly as it is now, from the pose the arm is in.
    A real arm runs the plan only after this passes with no refused command and no arm-table contact."""
    from rocky.sim.task_env import TaskSim

    props = {o["name"]: o for o in entry["objects"]}
    scene = [dict(o, **{k: props[o["name"]][k] for k in ("mass", "friction") if o["name"] in props and k in props[o["name"]]}) for o in objects]
    scene += [dict(o) for o in entry["objects"] if o.get("imagined")]
    env = TaskSim([{k: v for k, v in o.items() if k in ("name", "shape", "size", "pos", "yaw", "mass", "friction")} for o in scene],
                  table_z=table_z, marker=marker, max_joint_speed=max_joint_speed, control_dt=control_dt)
    config = env.nominal_config()
    if start_joints is not None:
        config["start_joints"] = [float(v) for v in start_joints]
    env.reset(config)
    result = _ready(env) if start_joints is not None else None  # a real arm starts at rest, and comes up from it first
    if result is None or result.success:
        result = P.run_plan(env, entry["plan"], check=start_joints is not None)  # as the real arm will run it
    env.settle(0.6)
    out = env.judge(entry["goal"], entry.get("beyond") or ())
    out.update(message=result.message, ok=bool(result.success and out["success"] and not out["shim_rejections"] and not out["arm_table_contacts"]))
    return out


def _ready(robot):
    from rocky.skills.registry import run_skill

    return run_skill(robot, "ready", {})


def measure_tall(robot, objects: list[dict], table_z: float, max_joint_speed: float, control_dt: float, rehearse_only: bool = False) -> dict | None:
    """Real arm: feel for the height of every tall object (the `measure_height` skill), after the same motion has
    passed in sim from the pose the arm is in. None when nothing on the table is tall. The arm is left raised."""
    from rocky.perception.tracker import TALL_M
    from rocky.sim.scene import HALF_HEIGHT_MAX_M
    from rocky.sim.task_env import TaskSim, _half
    from rocky.skills.registry import run_skill

    tall = [o["name"] for o in objects if o["shape"] != "sphere" and 2 * _half(o["shape"], o["size"])[2] >= TALL_M]
    if not tall:
        return None

    def go(r):
        result, heights = run_skill(r, "ready", {"above": 2 * HALF_HEIGHT_MAX_M}), {}  # the guess may be short: clear the tallest it could be
        for n in tall:
            if not result.success:
                break
            result = run_skill(r, "measure_height", {"object": n})
            heights[n] = result.data.get("height_m")
        return result, heights

    env = TaskSim([{k: v for k, v in o.items() if k in ("name", "shape", "size", "pos", "yaw")} for o in objects], table_z=table_z,
                  max_joint_speed=max_joint_speed, control_dt=control_dt)
    config = env.nominal_config()
    config["start_joints"] = [float(v) for v in robot.joints()]
    env.reset(config)
    result, _ = go(env)
    out = dict(objects=tall, rehearsal=dict(ok=bool(result.success), message=result.message, shim_rejections=int(env.shim.rejections),
                                            arm_table_contacts=int(env.trace["arm_table_contacts"])))
    if not result.success or env.shim.rejections or env.trace["arm_table_contacts"]:
        return dict(out, ok=False, message=f"heights not measured: the rehearsal in sim did not pass ({result.message})")
    if rehearse_only:
        return dict(out, ok=True, message="rehearsal passed; the arm did not move")
    result, heights = go(robot)
    return dict(out, ok=bool(result.success), message=result.message, heights_m=heights)


def do(command: str, robot, client, image_png: bytes | None = None, execute: bool = True, relearn: bool = False,
       library: Path = PLAN_LIBRARY, before_learning=None, after_run=None, recheck_n: int = PRACTICE_N, log=print, **author_kwargs) -> dict:
    """Carry out a typed command: reuse a stored plan for it, or have Gemini write one and practise it in sim first.

    On the sim backend the plan is run in the practice simulator and judged by the goal's checks. On the real
    arm it is rehearsed in sim from the arm's current pose and runs only if the rehearsal passes."""
    objects, table_z, marker = scene_of(robot)
    real = bool(getattr(robot, "camera_sees_objects", False))
    speed = float(np.max(robot.shim.limits.max_joint_speed))
    dt = float(getattr(robot, "control_dt", 0.05))
    measured = measure_tall(robot, objects, table_z, speed, dt) if real and execute else None
    if measured is not None:
        log(f"heights by touch: {measured['message']}")
        if not measured["ok"]:
            if after_run is not None:
                after_run()
            return dict(command=command, measured=measured, success=False, message=measured["message"])
        objects, table_z, marker = scene_of(robot)  # a new height also moves where the object stands
    entry = None if relearn else library_find(command, objects, table_z, library)
    if entry is not None and recheck_n:
        # the plan was practised with the objects somewhere else: a quick practice on this scene says whether it still holds
        props = {o["name"]: o for o in entry["objects"]}
        scene = [dict(o, **{k: props[o["name"]][k] for k in ("mass", "friction") if k in props.get(o["name"], {})}) for o in objects]
        scene += [dict(o) for o in entry["objects"] if o.get("imagined")]
        kw = dict(objects=[{k: v for k, v in o.items() if k in ("name", "shape", "size", "pos", "yaw", "mass", "friction")} for o in scene],
                  table_z=float(table_z), marker=marker, max_joint_speed=speed, control_dt=dt)
        if real:
            kw["randomization"] = dict(height_error_m=REAL_HEIGHT_ERROR_M)
        with ProcessPoolExecutor(max_workers=author_kwargs.get("workers") or max(1, (os.cpu_count() or 4) - 2)) as pool:
            now = summarize(practise(entry["plan"], (entry["goal"], tuple(entry.get("beyond") or [])), make_configs(recheck_n, PRACTICE_SEED, kw), kw, pool, detail=False))
        log(f"stored plan for this command: {now['success']:.0%} of {recheck_n} practice runs on the table as it is now")
        if now["success"] < MIN_SUCCESS:
            entry = None
    out = dict(command=command, learned=entry is None, **({"measured": measured} if measured else {}))
    if entry is None:
        if before_learning is not None:
            before_learning()
        report = author(command, objects, table_z, client, image_png, marker=marker, max_joint_speed=speed, control_dt=dt, log=log,
                        experience=experience(command, objects, library) if library else "",
                        **({"height_error_m": REAL_HEIGHT_ERROR_M} if real and "height_error_m" not in author_kwargs else {}),
                        out_dir=RESULTS / "do" / re.sub(r"[^a-z0-9]+", "_", command.lower()).strip("_")[:60], **author_kwargs)
        out.update(practice=dict(success=report.get("success"), heldout_n=report.get("heldout_n"), revisions=report.get("revisions"),
                                 gemini_cost_usd=report.get("gemini_cost_usd"), seconds=report.get("seconds")),
                   understanding=report.get("understanding"), caveats=report.get("caveats"), goal=report.get("goal"), beyond_body=report.get("beyond"))
        if not report.get("passed"):
            return dict(out, success=False, message=f"no reliable way found: the best plan passed {report.get('success', 0):.0%} of held-out practice runs "
                                                    f"(needs {report.get('min_success', MIN_SUCCESS):.0%}); the arm did not move")
        entry = library_add(report, library)
    out.update(goal=entry["goal"], beyond_body=entry.get("beyond") or [], plan=entry["plan"], practice_success=entry["heldout_success"])
    if not execute:
        return dict(out, success=True, message="plan ready; not run (dry run)")
    imagined = [o["name"] for o in entry["objects"] if o.get("imagined")]
    trial = rehearse(entry, objects, table_z, marker, start_joints=robot.joints() if real else None, max_joint_speed=speed, control_dt=dt)
    out["rehearsal"] = {k: trial[k] for k in ("ok", "success", "message", "shim_rejections", "arm_table_contacts")} | {
        "checks": [dict(check=c["check"], object=c["object"], ok=c["ok"], value=c["value"], unit=c["unit"], required=c["required"]) for c in trial["checks"]]}
    if not real:
        return dict(out, success=bool(trial["ok"]), message="ran in the practice simulator: " + ("every check passed" if trial["ok"] else "a check failed"))
    if imagined:
        return dict(out, success=False, message=f"the command involves imagined objects ({', '.join(imagined)}), so it was only run in sim; the arm did not move")
    if not trial["ok"]:
        return dict(out, success=False, message=f"not run: the rehearsal in sim did not pass ({trial['message']}; {trial['shim_rejections']} refused commands, "
                                                f"{trial['arm_table_contacts']} arm-table contacts)")
    result = _ready(robot)  # out of rest, to the pose the plan was practised from
    if result.success:
        # check-and-retry: a grasp that closes on nothing, a dropped object or one found elsewhere sends the plan back
        result = P.run_plan(robot, entry["plan"], check=True)
    out.update(log=result.data.get("log", []), retries=result.data.get("retries", 0), events=result.data.get("events", []))
    if after_run is not None:
        after_run()  # the arm folds out of the camera's way before the table is looked at
    # The plan having run is not the goal having been met: look at where things are now.
    names = [o["name"] for o in objects]
    after = {n: robot.locate(n)[:2] for n in names}
    clear = getattr(robot, "seen_clearly", lambda n: True)
    seen = seen_checks(entry["goal"], {o["name"]: o["pos"] for o in objects}, after, unclear=[n for n in names if not clear(n)])
    out["seen"] = seen
    failed = [c for c in seen if c["ok"] is False]
    unsure = [c for c in seen if c["ok"] is None and c["check"] in ("moved", "undisturbed")]
    if failed or unsure:
        if out["learned"] and failed:
            library_remove(command, library)  # a plan that fails its first real run is not kept for next time
        what = "; ".join(f"{c['check']} {c['object']}: " + (f"{c['value']} {c['unit']} (limit {c['limit']})" if c["ok"] is False else c["unit"]) for c in failed + unsure)
        return dict(out, success=False, message=f"{result.message}, but the camera does not confirm the goal: {what}")
    return dict(out, success=bool(result.success), message=result.message + ("; the camera confirms " + ", ".join(
        f"{c['check']} {c['object']} ({c['value']} {c['unit']})" for c in seen if c["ok"]) if any(c["ok"] for c in seen) else ""))
