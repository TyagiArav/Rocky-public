"""Command loop: typed text plus one camera frame goes to Gemini, which answers with skill calls.

    result = run_command("push the red block to the target", rocky, client)

Gemini can only name skills from the registry with JSON arguments; each call goes
through the tool layer, which checks arguments and sends motion through the safety shim.
"""

from __future__ import annotations

from rocky.perception.pointing import png_bytes
from rocky.skills import SKILLS

MAX_CALLS = 6

SYSTEM = (
    "You control a small robot arm on a table by calling functions. Call the functions needed to carry out the "
    "user's request, in order. Use only the object names listed. If the request cannot be done with these "
    "functions or objects, call nothing and say why in one sentence."
)


def declarations(object_names: list[str]) -> list[dict]:
    """Function declarations for the scripted skills, with object names pinned to what is on the table."""
    obj = {"type": "string", "enum": list(object_names), "description": "name of an object on the table"}
    xyz = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
           "description": "[x, y, z] in metres in the robot base frame; x forward, y left, z up from the table"}
    xy = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
          "description": "[x, y] on the table in metres"}
    decl = {
        "reach": dict(type="object", properties={"xyz": xyz}, required=["xyz"]),
        "touch": dict(type="object", properties={"object": obj}, required=["object"]),
        "push": dict(type="object", properties={"object": obj, "to": xy}, required=["object"]),
    }
    return [dict(name=n, description=SKILLS[n].description + (" Omit `to` to use the green target marker." if n == "push" else ""),
                 parameters=decl[n]) for n in decl if n in SKILLS]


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
    """One turn: send the command and a frame, run the returned skill calls in order, stop at the first failure."""
    names = rocky.robot.object_names()
    prompt = (f"Objects on the table (metres, robot base frame; the robot is at the origin facing +x):\n{scene_text(rocky)}\n\n"
              f"The image is the overhead camera view.\n\nUser request: {text}")
    reply = client.call("dispatch", prompt, images=[png_bytes(rocky.look(camera))], system=SYSTEM,
                        tools=declarations(names), tag="command")
    calls, results = reply.function_calls[:MAX_CALLS], []
    for call in calls if execute else []:
        result = rocky.run_skill(call["name"], call.get("args") or {})
        results.append(dict(call=call, result=result))
        if not result["success"]:
            break
    return dict(command=text, model=reply.model, calls=calls, results=results, say=reply.text.strip(),
                success=bool(results) and all(r["result"]["success"] for r in results) and len(results) == len(calls),
                cost_usd=reply.cost_usd, replayed=reply.replayed)
