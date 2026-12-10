"""Rehearse a push in sim with the real scene. argv: skill start_joints_json to_json [speed] [mass] [friction] [control_dt]
FLOOR=<m> in the environment raises the shim floor for a scripted skill; a learned push raises it itself, as on the real arm, and
ends with the arm folded away for a clear look (several pushes if the first look does not pass); its object is hidden while under the arm, as from the overhead camera (SEE_ALL=1 turns that off). Read rejected and arm_table (both must be 0) before the real run."""
import json, sys
import mujoco, numpy as np
from PIL import Image
from rocky.io.backends import SimBackend
from rocky.sim.scene import SceneSpec, ObjectSpec
from rocky.skills.registry import run_skill
from pathlib import Path
skill, start, to = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
speed = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
mass = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
fr = float(sys.argv[6]) if len(sys.argv) > 6 else 0.6
import os
o = json.loads(Path(os.environ.get("SCENE", "runs/real_scene.json")).read_text())["objects"][0]  # SCENE=<file>: another scene, and no pictures saved
obj = ObjectSpec(name=o["name"], shape=o["shape"], size=tuple(o["size"]), pos=tuple(o["pos"]), mass=mass, friction=fr)
dt = float(sys.argv[7]) if len(sys.argv) > 7 else (0.05 if skill == "push_learned" else 1 / 30)
robot = SimBackend(SceneSpec(objects=[obj], target=None, table_z=-0.042), control_dt=dt, max_joint_speed=speed)
robot.data.qpos[robot.qadr] = start; robot.data.ctrl[:6] = start
mujoco.mj_forward(robot.model, robot.data); robot.shim.reset(measured=robot.joints())
import os, contextlib
if skill != "push_learned": robot.shim.limits.workspace_low[2] += float(os.environ.get('FLOOR', 0))
@contextlib.contextmanager
def slow_motion(step_rad, raise_floor_m=0.0):  # as on the real arm: a learned push raises the floor itself, only while its policy runs
    z = float(robot.shim.limits.workspace_low[2]); robot.shim.limits.workspace_low[2] = z + raise_floor_m
    try: yield
    finally: robot.shim.limits.workspace_low[2] = z
robot.slow_motion = slow_motion
lead = [0.0]
robot.camera_sees_objects = True  # so a learned push runs its real-arm guards here too
log = dict(steps=0, rejected=0, min_tip_z=9.0, arm_table=0, off_mat=False)
frames = []
table = robot.model.geom("table").id
def on_step():
    log["steps"] += 1
    lead[0] = max(lead[0], float(np.abs(robot.shim.last_command - robot.joints())[:5].max()))
    log["rejected"] += robot.shim.last_report.rejected is not None
    log["min_tip_z"] = min(log["min_tip_z"], float(robot.ee_pos()[2]))
    for c in robot.data.contact[:robot.data.ncon]:
        b = {robot.model.body(robot.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)}
        if "world" in b and o["name"] not in b and log["steps"] > 10: log["arm_table"] += 1
    p = true_locate(o["name"])
    if not (0.09 < p[0] < 0.36 and abs(p[1]) < 0.16): log["off_mat"] = True
    if log["steps"] % 8 == 0 and "SCENE" not in os.environ: frames.append(Image.fromarray(robot.look("overhead", 480, 360)))
true_locate, view = robot.locate, dict(pos=None, at=0.0, hidden_steps=0)
def hidden():  # as from the overhead camera: the object is under the arm, which lies along the line from the base to the tip
    p, a = true_locate(o["name"])[:2], robot.ee_pos()[:2]
    return float(np.linalg.norm(p - np.clip(p @ a / max(a @ a, 1e-9), 0, 1) * a)) < 0.07
def locate(name):
    p = true_locate(name)
    if name != o["name"]: return p
    if view["pos"] is None or not hidden(): view["pos"], view["at"] = p.copy(), float(log["steps"])
    else: view["hidden_steps"] += 1
    return view["pos"].copy()
if skill == "push_learned" and os.environ.get("SEE_ALL") != "1":  # a learned push is rehearsed part-blind, as it runs
    robot.locate, robot.object_seen_at = locate, lambda name: view["at"]
robot.on_step = on_step
r = run_skill(robot, skill, dict(object=o["name"], to=to))
print(skill, "->", r.success, r.message, "| object now", true_locate(o["name"]).round(3).tolist(), "| looks at the hidden object", view["hidden_steps"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in log.items()},
      "sim seconds", round(log["steps"] * dt, 1), "| max joint lead rad", round(lead[0], 3), "| final tip", robot.ee_pos().round(3).tolist())
if "SCENE" not in os.environ:
    Path("runs").mkdir(exist_ok=True); out = "runs/rehearse_push.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=150, loop=0); frames[-1].save(out.replace(".gif", "_last.png"))
