"""Command loop: typed text plus one camera frame goes to Gemini, which answers with skill calls.

    result = run_command("push the red block to the target", rocky, client)

The exchange is multi-turn: after each batch of skill calls runs, the results go back to
Gemini, which may call more skills or finish. Robotics-ER issues one call at a time this way.

Gemini can only name skills from the registry with JSON arguments; each call goes
through the tool layer, which checks arguments and sends motion through the safety shim.
"""

from __future__ import annotations

from rocky.perception.pointing import png_bytes
from rocky.skills import SKILLS

MAX_CALLS = 6

SYSTEM = (
    "You control a small robot arm on a table by calling functions. Call the functions needed to carry out the "
    "user's request, in order. After each result, call the next function, or reply with a short sentence when "
    "the whole request is done. Use only the object names listed. If the request cannot be done with these "
    "functions or objects, call nothing and say why in one sentence."
)


def declarations(object_names: list[str], learned: bool = False) -> list[dict]:
    """Function declarations for the scripted skills, with object names pinned to what is on the table.

    `push_learned` is offered only when `learned` is set (a library skill covers something on the table),
    so the request, and with it the replay key of logged calls, is unchanged while the library is empty.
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
    return [dict(name=n, description=SKILLS[n].description + (" Omit `to` to use the green target marker." if n.startswith("push") else ""),
                 parameters=decl[n]) for n in decl if n in SKILLS and (learned or n != "push_learned")]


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


def run_command(text: str, rocky, client, camera: str = "overhead", execute: bool = True) -> dict:
    """Send the command and a frame, run the skill calls Gemini returns, report each result back, and repeat
    until it stops calling. Ends at the first failed skill or after MAX_CALLS calls."""
    from rocky.skills import learned as learned_skills

    names = rocky.robot.object_names()
    specs = [rocky.robot.object_spec(n) for n in names]
    table_z = float(getattr(rocky.robot, "table_z", 0.0))
    covered = [n for n, s in zip(names, specs) if learned_skills.LIBRARY.find(s.shape, s.aabb, table_z=table_z)]
    has_learned = bool(covered)
    # Said only when there is such a skill, so requests made while the library is empty replay unchanged.
    note = (f"A push skill learned for this kind of object covers: {', '.join(covered)}. Push these with push_learned; "
            f"use push for any other object.\n\n") if covered else ""
    prompt = (f"Objects on the table (metres, robot base frame; the robot is at the origin facing +x):\n{scene_text(rocky)}\n\n{note}"
              f"The image is the overhead camera view.\n\nUser request: {text}")
    image = png_bytes(rocky.look(camera))
    turns, calls, results, say, cost, model, failed = [], [], [], "", 0.0, "", False
    replayed = True
    while True:
        reply = client.call("dispatch", prompt, images=[image], system=SYSTEM, tools=declarations(names, has_learned),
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
            result = rocky.run_skill(call["name"], call.get("args") or {})
            results.append(dict(call=call, result=result))
            failed = not result["success"]
            responses.append(dict(name=call["name"], response=dict(result, objects_now=scene_text(rocky))))
        if not execute or failed or len(results) >= MAX_CALLS or reply.model_content is None:
            break
        turns = turns + [dict(model_content=reply.model_content, responses=responses)]
    finished = not failed and len(results) == len(calls) and len(results) < MAX_CALLS
    return dict(command=text, model=model, calls=calls, results=results, say=say,
                success=bool(results) and finished, turns=len(turns) + 1, cost_usd=cost, replayed=replayed)
