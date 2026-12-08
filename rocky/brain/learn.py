"""Learning on request: a command needs a skill the library does not have, so the sim lab learns it now.

    report = learn_skill("pick_place", object_spec, table_z, library, client, image_png, label="blue can")

One pass, sim only:
  1. The object as the camera measured it (shape, size) defines the task: copies of it within +/- 25% in
     size, anywhere on the mat, with a target somewhere else.
  2. One Gemini call looks at the picture and estimates what the camera cannot measure: how heavy the
     object is and how slippery. Those ranges replace the defaults in the task's randomization. Without a
     client, or if the reply is unusable, the defaults stand.
  3. What is already known comes first: a library skill for the same interaction and shape is tried on the
     new task, and registered for it if it passes.
  4. Otherwise the grasp numbers are searched in sim (rocky.learn.grasp_search), starting from the nearest
     known skill when there is one.
  5. The result is scored by the fixed success check on held-out setups and joins the library only if it
     reaches `min_success`.
  6. If it fails, Gemini is shown where the failures happened and may narrow the search ranges; the search
     runs once more from the best numbers so far.

Only fixed, tested interactions can be learned (LEARNABLE). Each has its own routine and its own fixed
success check, so a model never grades its own work, and nothing a model writes runs on the arm: the
library entry is a handful of numbers for a routine that sends every command through the safety shim.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np

from rocky.io.backends import START_SPEED_CAP
from rocky.sim.pick_env import DEFAULT_RANDOMIZATION
from rocky.sim.scene import SIZE_RANGE_M
from rocky.skills.grasp import JAW_GAP0_M, MAX_WIDTH_M, PARAM_RANGES, GraspParams
from rocky.skills.library import SkillLibrary

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "experiments" / "results" / "on_request"
LEARNABLE = {"pick_place": "pick a named object up and put it down standing at another spot on the table"}
MIN_SUCCESS = 0.6  # held-out success a skill needs to join the library, as for learned pushes
HELDOUT_N = 200
SIZE_SPREAD = 0.25  # the skill is learned for sizes within this fraction of the measured one
MASS_LIMITS_KG, FRICTION_LIMITS = (0.002, 0.5), (0.2, 1.2)

PRIORS_PROMPT = (
    "A small robot arm is about to practise picking up one object in a physics simulator. Its gripper has two "
    "smooth printed-plastic jaws that open to about {open_cm:.0f} cm. The picture is the overhead camera view of its table.\n\n"
    "The object is \"{label}\". The camera measured it as a {shape}, about {w:.1f} x {d:.1f} cm across; its height, "
    "{h:.1f} cm, is a guess from the same view.\n\n"
    "Estimate what the camera cannot measure, as ranges wide enough to be safe. Reply with JSON only:\n"
    '{{"mass_g": [low, high], "friction": [low, high], "notes": "<one sentence on what the object probably is and why>"}}\n'
    "mass_g is the object's weight in grams. friction is the sliding friction coefficient between the object and smooth "
    "plastic (about 0.2 for polished metal or glass, 0.5 for cardboard or matte plastic, 1.0 for rubber)."
)

REVISE_PROMPT = (
    "A small robot arm is learning to pick up \"{label}\" ({shape}, about {w:.1f} x {d:.1f} cm across, {h:.1f} cm tall) "
    "in a physics simulator. Its routine comes straight down over the object with two jaws, closes them, lifts, carries "
    "the object to a target, lowers it and lets go. A search tuned the routine's numbers, but the best set passed only "
    "{rate:.0%} of {n} test setups; {need:.0%} is needed.\n\n"
    "The numbers, with the range the search may use and the value it chose:\n{params}\n\n"
    "Where the failed runs stopped (stage: count): {stages}\n"
    "Runs in which the object left the table at all: {lifted:.0%}\n"
    "Success rate split at the median of each property of the setup:\n{breakdown}\n\n"
    "Suggest narrower ranges for the next search, to steer it away from what is failing. Reply with JSON only:\n"
    '{{"ranges": {{"<name>": [low, high], ...}}, "reason": "<one or two sentences>"}}\n'
    "Give only the numbers you want to restrict; each range must lie inside the allowed range above."
)

PARAM_NOTES = dict(
    pitch="gripper tilt below horizontal in radians (1.57 is straight down)",
    open_extra="radians the jaws open beyond the angle that just fits around the object",
    depth="metres below the object's top that the jaw tips go",
    clear="metres of gap left between the fixed jaw and the object on the way down",
    lift="metres above the table the object's underside is carried at",
    release="metres above the table the object's underside is when the jaws open",
)


def size_ranges(half_extents, spread: float = SIZE_SPREAD) -> list[list[float]]:
    """A (low, high) half-extent range per axis around a measured size, kept inside the scene limits."""
    h = np.asarray(half_extents, dtype=float)
    lo, hi = np.clip(h * (1 - spread), *SIZE_RANGE_M), np.clip(h * (1 + spread), *SIZE_RANGE_M)
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(lo, hi)]


def _json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("reply contained no JSON object")
    out = json.loads(match.group(0))
    if not isinstance(out, dict):
        raise ValueError("reply was not a JSON object")
    return out


def _pair(v, limits, what: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(isinstance(c, (int, float)) and c == c for c in v):
        raise ValueError(f"{what} must be [low, high], got {v!r}")
    lo, hi = sorted(float(np.clip(c, *limits)) for c in v)
    if hi - lo < 1e-9:
        hi = min(limits[1], lo * 1.2 + 1e-6)
    return [round(lo, 5), round(hi, 5)]


def physical_priors(client, image_png: bytes | None, obj, label: str) -> dict:
    """Gemini's estimate of the object's mass and friction ranges, or the defaults with the reason they stand."""
    default = dict(mass=list(DEFAULT_RANDOMIZATION["mass"]), friction=list(DEFAULT_RANDOMIZATION["friction"]), source="defaults")
    if client is None or image_png is None:
        return dict(default, notes="no Gemini client or picture")
    w, d, h = (200 * v for v in obj.aabb)
    prompt = PRIORS_PROMPT.format(open_cm=MAX_WIDTH_M * 100, label=label, shape=obj.shape, w=w, d=d, h=h)
    try:
        reply = client.call("spatial", prompt, images=[image_png], tag=f"learn/{obj.name}/priors")
        raw = _json(reply.text)
        mass = _pair([c / 1000 for c in raw["mass_g"]], MASS_LIMITS_KG, "mass_g")
        friction = _pair(raw["friction"], FRICTION_LIMITS, "friction")
    except (ValueError, KeyError, TypeError) as exc:
        return dict(default, notes=f"Gemini's estimate could not be used: {exc}")
    return dict(mass=mass, friction=friction, source="gemini", notes=str(raw.get("notes", ""))[:300],
                cost_usd=0.0 if reply.replayed else reply.cost_usd)


def revise_ranges(client, obj, label: str, chosen: dict, ranges: dict, heldout: dict, min_success: float, revision: int = 1) -> dict:
    """Ask Gemini to narrow the search after a failed attempt. Returns {"ranges": {...}, "reason": ...}; ranges
    that are malformed or outside the allowed span are dropped."""
    from rocky.learn.grasp_search import breakdown

    w, d, h = (200 * v for v in obj.aabb)
    params = "\n".join(f"- {k}: {PARAM_NOTES[k]}; allowed {list(PARAM_RANGES[k])}, searched {list(ranges[k])}, chose {chosen[k]}"
                       for k in PARAM_RANGES)
    split = "\n".join(f"- {k}: {v['success_below']:.0%} at or below {v['split_at']}, {v['success_above']:.0%} above"
                      for k, v in breakdown(heldout).items())
    prompt = REVISE_PROMPT.format(label=label, shape=obj.shape, w=w, d=d, h=h, rate=heldout["success_rate"], n=heldout["n"],
                                  need=min_success, params=params, stages=json.dumps(heldout["stages"]),
                                  lifted=heldout["lifted_rate"], breakdown=split)
    out = dict(ranges={}, reason="", dropped=[])
    try:
        reply = client.call("reward", prompt, tag=f"learn/{obj.name}/revise{revision}")
        raw = _json(reply.text)
    except (ValueError, KeyError, TypeError) as exc:
        return dict(out, reason=f"Gemini's suggestion could not be used: {exc}")
    out.update(reason=str(raw.get("reason", ""))[:400], cost_usd=0.0 if reply.replayed else reply.cost_usd)
    for k, v in (raw.get("ranges") or {}).items():
        try:
            lo, hi = _pair(v, PARAM_RANGES[k], k)
            if hi - lo < 0.02 * (PARAM_RANGES[k][1] - PARAM_RANGES[k][0]):
                raise ValueError("range too narrow to search")
            out["ranges"][k] = [lo, hi]
        except (ValueError, KeyError) as exc:
            out["dropped"].append(f"{k}: {exc}")
    return out


def task_for(obj, table_z: float, priors: dict, max_joint_speed: float = START_SPEED_CAP) -> dict:
    """PickPlaceSim keyword arguments for a task built around one observed object."""
    return dict(object_shape=obj.shape, table_z=round(float(table_z), 4), max_joint_speed=float(max_joint_speed),
                randomization=dict(half_size=size_ranges(obj.aabb), mass=priors["mass"], friction=priors["friction"]))


def learn_skill(interaction: str, obj, table_z: float = 0.0, library: SkillLibrary | None = None, client=None,
                image_png: bytes | None = None, label: str | None = None, seed: int = 0, min_success: float = MIN_SUCCESS,
                heldout_n: int = HELDOUT_N, max_joint_speed: float = START_SPEED_CAP, rounds: int = 6, workers: int | None = None,
                max_revisions: int = 1, out_dir: Path | None = RESULTS, search_kwargs: dict | None = None, log=print) -> dict:
    """Get a skill for `interaction` on one object: reuse a library skill that already works on it, or learn one in sim.

    Returns a report; `report["registered"]` is the new library entry, or None when nothing passed.
    """
    from rocky.learn.grasp_search import evaluate, heldout_configs, search

    if interaction not in LEARNABLE:
        raise ValueError(f"cannot learn {interaction!r}; learnable interactions: {sorted(LEARNABLE)}")
    library = library or SkillLibrary()
    label = label or obj.name.replace("_", " ")
    t0 = time.time()
    report = dict(interaction=interaction, object=obj.name, label=label, shape=obj.shape,
                  half_extents=[round(float(v), 4) for v in obj.aabb], table_z=float(table_z), min_success=min_success,
                  tried=[], attempts=[], revisions=[], registered=None)
    hit = library.find(obj.shape, obj.aabb, interaction=interaction, table_z=table_z)
    if hit is not None:
        report.update(registered=hit, already_known=True, seconds=0.0)
        return report
    width = 2 * min(obj.aabb[0], obj.aabb[1])
    if width > MAX_WIDTH_M:
        report["reason"] = f"{label} is {width * 100:.1f} cm across and the jaws take at most {MAX_WIDTH_M * 100:.1f} cm"
        log(f"  not attempted: {report['reason']}")
        return _finish(report, t0, out_dir)

    priors = physical_priors(client, image_png, obj, label)
    log(f"  {label}: mass {priors['mass'][0] * 1000:.0f}-{priors['mass'][1] * 1000:.0f} g, friction {priors['friction'][0]:.2f}-"
        f"{priors['friction'][1]:.2f} ({priors['source']}{': ' + priors['notes'] if priors.get('notes') else ''})")
    env_kwargs = task_for(obj, table_z, priors, max_joint_speed)
    ranges = env_kwargs["randomization"]["half_size"]
    cover = dict(shape=obj.shape, half_size_low=[r[0] for r in ranges], half_size_high=[r[1] for r in ranges])
    configs = heldout_configs(heldout_n, env_kwargs)
    name = library.unique_name(f"{interaction}_{obj.name}")
    report.update(priors=priors, env_kwargs=env_kwargs, size_ranges=ranges)
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))

    def summary(score: dict) -> dict:
        return {k: score[k] for k in ("success_rate", "lifted_rate", "n", "stages", "shim_rejections", "touched_table")}

    def register(params: dict, score: dict, **info) -> dict:
        return library.add(name, None, env_kwargs=env_kwargs, heldout_success=score["success_rate"], interaction=interaction,
                           params=params, object=obj.name, label=label, **cover, **info)

    # What is already known comes first: a grasp learned for the same shape may work on this size as it is.
    known = sorted((e for e in library.entries() if e["interaction"] == interaction and e["shape"] == obj.shape),
                   key=lambda e: float(np.linalg.norm(np.add(e["half_size_low"], e["half_size_high"]) / 2 - np.asarray(obj.aabb))))
    for e in known[:3]:
        s = evaluate(e["params"], configs, env_kwargs)
        report["tried"].append(dict(skill=e["name"], **summary(s)))
        log(f"  existing skill {e['name']} on {label}: {s['success_rate']:.0%}")
        if s["success_rate"] >= min_success:
            report["registered"] = register(e["params"], s, learned_by="transfer", source_skill=e["name"])
            return _finish(report, t0, out_dir)

    start = GraspParams.from_dict(known[0]["params"]) if known else None
    search_ranges, best = None, None
    for attempt in range(max_revisions + 1):
        log(f"  searching the grasp for {label} in sim" + (f", starting from {known[0]['name']}" if start is not None and known and attempt == 0 else ""))
        found = search(env_kwargs, start=start, ranges=search_ranges, rounds=rounds, seed=seed + attempt, workers=workers, log=log,
                       **(search_kwargs or {}))
        score = evaluate(found["params"], configs, env_kwargs)
        log(f"  held-out success on {label}: {score['success_rate']:.0%} of {score['n']} setups (needs {min_success:.0%})")
        report["attempts"].append(dict(params=found["params"], ranges=found["ranges"], rounds=found["rounds"],
                                       episodes=found["episodes"], validation_success=found["validation"]["success_rate"],
                                       heldout=summary(score)))
        if best is None or score["success_rate"] > best[1]["success_rate"]:
            best = (found, score)
        if score["success_rate"] >= min_success or client is None or attempt == max_revisions:
            break
        rev = revise_ranges(client, obj, label, found["params"], found["ranges"], score, min_success, attempt + 1)
        report["revisions"].append(rev)
        log(f"  Gemini on the failures: {rev['reason'] or 'no usable suggestion'}")
        if not rev["ranges"]:
            break
        search_ranges = rev["ranges"]
        start = GraspParams.from_dict({k: float(np.clip(v, *search_ranges.get(k, PARAM_RANGES[k]))) for k, v in best[0]["params"].items()})
    found, score = best
    report["heldout"] = summary(score)
    if score["success_rate"] >= min_success:
        report["registered"] = register(found["params"], score, learned_by="search", seed=seed,
                                        episodes=sum(a["episodes"] for a in report["attempts"]), priors=priors)
    else:
        report["reason"] = (f"the best grasp found passed {score['success_rate']:.0%} of {score['n']} held-out setups "
                            f"(needs {min_success:.0%}); most failures stopped at: {max(score['stages'], key=score['stages'].get)}")
    return _finish(report, t0, out_dir)


def _finish(report: dict, t0: float, out_dir: Path | None) -> dict:
    report["seconds"] = round(time.time() - t0, 1)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{report['interaction']}_{report['object']}.json").write_text(json.dumps(report, indent=1))
    return report
