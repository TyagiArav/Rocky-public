"""Feel for the height of the tall objects on the real table. argv: rehearse | run  [max_speed]
`rehearse` scans (plain boxes are not enough: Gemini names the shapes) and runs the motion in sim only, from the arm's joints.
`run` uses that scan, rehearses again, then moves the arm: up, onto each tall object's top, and back to rest."""
import json, sys
from rocky.brain import author
from rocky.io.real import RealBackend
from rocky.skills.registry import run_skill

mode, speed = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.4
robot = RealBackend(max_joint_speed=speed)
try:
    if mode == "rehearse":
        from rocky.brain.gemini import GeminiClient

        robot.scan(GeminiClient.from_config(mode="auto"))
    objects, table_z, _ = author.scene_of(robot)
    print(json.dumps(objects))
    if mode == "run":
        robot.arm()
    out = author.measure_tall(robot, objects, table_z, speed, robot.control_dt, rehearse_only=mode != "run")
    if mode == "run":
        rest = run_skill(robot, "rest", {})
        out["rest"] = rest.message
        out["after"] = author.scene_of(robot)[0]
    print(json.dumps(out, indent=1))
finally:
    robot.close()
