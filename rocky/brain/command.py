"""Command loop: typed text plus one camera frame goes to Gemini, which answers with skill calls.

    result = run_command("push the red block to the target", rocky, client)

The exchange is multi-turn: after each batch of skill calls runs, the results go back to
Gemini, which may call more skills or finish. Robotics-ER issues one call at a time this way.

Gemini can only name skills from the registry with JSON arguments; each call goes
through the tool layer, which checks arguments and sends motion through the safety shim.

With a `learner`, Gemini is also offered `learn_skill`: when the request needs something no offered skill
does (picking an object up, say), it asks for that skill to be learned for that object. The learner runs
the sim lab (rocky.brain.learn), and if a skill passes, the skill is offered from the next turn on and
Gemini goes on to call it. Without a learner nothing about the exchange changes.
"""

from __future__ import annotations

import numpy as np

from rocky.perception.pointing import png_bytes
from rocky.skills import SKILLS

MAX_CALLS = 6
PICK = "pick_place"
LEARN = "learn_skill"
SYSTEM_LEARN = (
    " If the request needs an ability that none of the functions gives but learn_skill lists, call learn_skill for "
    "that ability and object first: the robot then practises it in a simulator, which takes a few minutes. If it "
    "reports success, the new function is available and you should call it to carry out the request. Call "
    "learn_skill once per object, and never for something an offered function already does."
)

SYSTEM = (
    "You control a small robot arm on a table by calling functions. Call the functions needed to carry out the "
    "user's request, in order. After each result, call the next function, or reply with a short sentence when "
    "the whole request is done. Use only the object names listed. If the request cannot be done with these "
    "functions or objects, call nothing and say why in one sentence."
)


def declarations(object_names: list[str], learned: bool = False, pick: bool = False, learn: dict | None = None) -> list[dict]:
    """Function declarations for the scripted skills, with object names pinned to what is on the table.

    `push_learned` is offered only when `learned` is set (a library skill covers something on the table),
    so the request, and with it the replay key of logged calls, is unchanged while the library is empty.
    The same goes for `pick_place` (`pick`) and for `learn_skill` (`learn`: interaction -> what it does).
    """
    obj = {"type": "string", "enum": list(object_names), "description": "name of an object on the table"}
    xyz = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
           "description": "[x, y, z] in metres in the robot base frame; x forward, y left, z up from the table"}
    xy = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
          "description": "[x, y] on the table in metres"}
    decl = {
        "reach": dict(type="object", properties={"xyz": xyz}, required=["xyz"]),
        "touch": dict(type="object", properties={"object": obj}, required=["object"]),
        "push": dict(type="object", properties={"object": obj, "to": xy}, required=["object"]),
        "push_learned": dict(type="object", properties={"object": obj, "to": xy}, required=["object"]),
    }
    out = [dict(name=n, description=SKILLS[n].description + (" Omit `to` to use the green target marker." if n.startswith("push") else ""),
                parameters=decl[n]) for n in decl if n in SKILLS and (learned or n != "push_learned")]
    if pick and PICK in SKILLS:
        out.append(dict(name=PICK, description=SKILLS[PICK].description + " Omit `to` to use the green target marker.",
                        parameters=dict(type="object", properties={"object": obj, "to": xy}, required=["object"])))
    if learn:
        out.append(dict(name=LEARN, description="Have the robot learn an ability it lacks for one object, by practising in a simulator. "
                        "Abilities: " + "; ".join(f"{k} = {v}" for k, v in learn.items()) + ".",
                        parameters=dict(type="object", required=["interaction", "object"], properties={
                            "interaction": {"type": "string", "enum": list(learn), "description": "the ability to learn"}, "object": obj})))
    return out


def scene_text(rocky) -> str:
    robot = rocky.robot
    lines = []
    for name in robot.object_names():
        p = rocky.locate(name)
        lines.append(f"- {name}: x={p['x']:.3f}, y={p['y']:.3f}")
    try:
        t = rocky.locate("target")
        lines.append(f"- target (green marker, not an object): x={t['x']:.3f}, y={t['y']:.3f}")
    except KeyError:
        pass
    return "\n".join(lines)


def run_command(text: str, rocky, client, camera: str = "overhead", execute: bool = True, learner=None) -> dict:
    """Send the command and a frame, run the skill calls Gemini returns, report each result back, and repeat
    until it stops calling. Ends at the first failed skill or after MAX_CALLS calls.

    `learner(interaction, object_name, image_png) -> dict` (with `success` and `message`) is called when Gemini
    asks for a skill to be learned; see `learner_for`."""
    from rocky.skills import grasp, learned as learned_skills

    names = rocky.robot.object_names()
    specs = [rocky.robot.object_spec(n) for n in names]
    table_z = float(getattr(rocky.robot, "table_z", 0.0))
    covered = [n for n, s in zip(names, specs) if learned_skills.LIBRARY.find(s.shape, s.aabb, table_z=table_z)]
    has_learned = bool(covered)

    def pickable() -> list[str]:
        return [n for n, s in zip(names, specs) if grasp.LIBRARY.find(s.shape, s.aabb, interaction=PICK, table_z=table_z)]

    learn = None
    if learner is not None:
        from rocky.brain.learn import LEARNABLE

        learn = dict(LEARNABLE)
    # Said only when there is such a skill, so requests made while the library is empty replay unchanged.
    note = (f"A push skill learned for this kind of object covers: {', '.join(covered)}. Push these with push_learned; "
            f"use push for any other object.\n\n") if covered else ""
    if pickable():
        note += f"A pick-and-place skill learned for this kind of object covers: {', '.join(pickable())}.\n\n"
    prompt = (f"Objects on the table (metres, robot base frame; the robot is at the origin facing +x):\n{scene_text(rocky)}\n\n{note}"
              f"The image is the overhead camera view.\n\nUser request: {text}")
    image = png_bytes(rocky.look(camera))
    turns, calls, results, say, cost, model, failed = [], [], [], "", 0.0, "", False
    learned_now = []
    replayed = True
    while True:
        reply = client.call("dispatch", prompt, images=[image], system=SYSTEM + (SYSTEM_LEARN if learn else ""),
                            tools=declarations(names, has_learned, bool(pickable()), learn),
                            tag="command", turns=turns or None)
        model, say = reply.model, reply.text.strip() or say
        cost += 0.0 if reply.replayed else reply.cost_usd
        replayed = replayed and reply.replayed
        new = reply.function_calls
        if not new:
            break
        responses = []
        for call in new:
            calls.append(call)
            if not execute or failed or len(results) >= MAX_CALLS:
                continue
            if call["name"] == LEARN and learner is not None:
                args = call.get("args") or {}
                result = learner(args.get("interaction"), args.get("object"), image)
                learned_now.append(dict(interaction=args.get("interaction"), object=args.get("object"),
                                        **{k: result.get(k) for k in ("success", "skill", "heldout_success", "seconds")}))
            else:
                result = rocky.run_skill(call["name"], call.get("args") or {})
            results.append(dict(call=call, result=result))
            failed = not result["success"]
            responses.append(dict(name=call["name"], response=dict(result, objects_now=scene_text(rocky))))
        if not execute or failed or len(results) >= MAX_CALLS or reply.model_content is None:
            break
        turns = turns + [dict(model_content=reply.model_content, responses=responses)]
    finished = not failed and len(results) == len(calls) and len(results) < MAX_CALLS
    out = dict(command=text, model=model, calls=calls, results=results, say=say,
               success=bool(results) and finished, turns=len(turns) + 1, cost_usd=cost, replayed=replayed)
    if learned_now:
        out["learned"] = learned_now
    return out


def learner_for(rocky, client, log=print, before=None, **learn_kwargs):
    """The `learner` for `run_command`: learns in sim for the object as the robot sees it, at the robot's table
    height and speed cap. `before()` runs first (on a real arm: put the arm down for the wait)."""
    def learner(interaction, name, image_png) -> dict:
        from rocky.brain.learn import LEARNABLE, learn_skill
        from rocky.skills import grasp

        robot = rocky.robot
        if interaction not in LEARNABLE:
            return dict(success=False, message=f"cannot learn {interaction!r}; learnable: {sorted(LEARNABLE)}")
        if name not in robot.object_names():
            return dict(success=False, message=f"no object named {name!r}; the table has {robot.object_names()}")
        if before is not None:
            before()
        spec = robot.object_spec(name)
        label = getattr(robot._object(name), "label", None) if hasattr(robot, "_object") else None
        log(f"learning {interaction} for {name} in sim")
        report = learn_skill(interaction, spec, float(getattr(robot, "table_z", 0.0)), grasp.LIBRARY, client, image_png,
                             label=label or name.replace("_", " "),
                             max_joint_speed=float(np.max(robot.shim.limits.max_joint_speed)), log=log, **learn_kwargs)
        entry = report["registered"]
        if entry is None:
            return dict(success=False, message=f"could not learn {interaction} for {name}: {report.get('reason', 'nothing passed')}",
                        seconds=report["seconds"])
        return dict(success=True, skill=entry["name"], heldout_success=entry["heldout_success"], seconds=report["seconds"],
                    message=f"learned: {interaction} now covers {name} (passed {entry['heldout_success']:.0%} of the simulated tests)")
    return learner
