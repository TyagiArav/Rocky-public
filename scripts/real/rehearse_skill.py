"""Rehearse an object-free skill in sim at the real table height. argv: skill args_json start_joints_json"""
import json, sys, mujoco, numpy as np
from rocky.io.backends import SimBackend
from rocky.sim.scene import SceneSpec
from rocky.skills.registry import run_skill
robot = SimBackend(SceneSpec(objects=[], target=None, table_z=-0.042), control_dt=1 / 30, max_joint_speed=0.4)
start = json.loads(sys.argv[3]); robot.data.qpos[robot.qadr] = start; robot.data.ctrl[:6] = start
mujoco.mj_forward(robot.model, robot.data); robot.shim.reset(measured=robot.joints())
log = dict(steps=0, contacts_after_start=0, min_tip_z=9.0, max_tip_z=-9.0, rejected=0)
def on_step():
    log["steps"] += 1; z = float(robot.ee_pos()[2]); log["min_tip_z"] = min(log["min_tip_z"], z); log["max_tip_z"] = max(log["max_tip_z"], z)
    log["rejected"] += robot.shim.last_report.rejected is not None
    if log["steps"] > 15: log["contacts_after_start"] += robot.data.ncon
robot.on_step = on_step
r = run_skill(robot, sys.argv[1], json.loads(sys.argv[2]))
print(sys.argv[1], "->", r.success, r.message, "| tip", robot.ee_pos().round(3).tolist(), "joints", robot.joints().round(2).tolist(), {k: round(v, 3) for k, v in log.items()}, "s", round(log["steps"] / 30, 1))
