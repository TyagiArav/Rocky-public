"""Run one skill on the real arm, saving camera pictures as it goes. argv: out_dir skill args_json [speed] [control_dt] [raise_floor_m]
raise_floor_m lifts the shim's workspace floor for the skill (a tighter limit: the arm hangs ~1 cm below its
commands, so a policy that rides the floor would touch the mat). The skill is abandoned, and the arm rested,
if the object nears the mat's edge, the measured tip nears the table, or a joint is held far from its command."""
import json, shutil, sys, threading, time
from pathlib import Path
import numpy as np
from rocky.io.real import RealBackend, stale_feeds
from rocky.skills.registry import run_skill
out, skill, args = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
speed = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
kw = dict(control_dt=float(sys.argv[5])) if len(sys.argv) > 5 else {}
robot = RealBackend(max_joint_speed=speed, **kw)
lift = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
floor0 = float(robot.shim.limits.workspace_low[2])
print('shim floor z', round(floor0, 4), 'raised by', lift, '| table z', robot.table_z, '| step rad', np.round(robot.shim.max_step()[0], 4), flush=True)
class Abandon(RuntimeError): pass
watch = dict(n=0, low=9.0, lead=0.0, obj=None)
send = robot.command
def command(target):
    cmd = send(target); watch["n"] += 1
    q = robot.joints(); z = float(robot.kin.fk(q)[2]) - robot.table_z; lead = float(np.abs(cmd - q)[:5].max())
    watch["low"] = min(watch["low"], z); watch["lead"] = max(watch["lead"], lead)
    if guard[0]:
        if z < 0.002: raise Abandon(f"measured tip {z*1000:.0f} mm above the table")
        if lead > 0.35: raise Abandon(f"a joint is {lead:.2f} rad from its command")
        p = watch["obj"]
        if p is not None and not (0.10 < p[0] < 0.35 and abs(p[1]) < 0.15): raise Abandon(f"object near the mat's edge at {np.round(p[:2], 3).tolist()}")
    return cmd
guard = [False]
robot.command = command
assert robot.watch_feeds and not stale_feeds(robot.watch_feeds), "feeds not live"
done = [False]
def snaps():
    i = 0
    while not done[0]:
        for f in ("feed_overhead.jpg", "feed_side.jpg"):
            try: shutil.copy(Path("runs/cameras") / f, out / f"{i:03d}_{f}")
            except OSError: pass
        i += 1; time.sleep(2.0)
threading.Thread(target=snaps, daemon=True).start()
track = []
if "object" in args:
    inner = robot.locate
    def locate(name):
        p = inner(name); watch['obj'] = p; k = len(track)
        if k % 3 == 0:
            try: shutil.copy("runs/cameras/feed_overhead.jpg", out / f"f_{k:04d}.jpg")
            except OSError: pass
        track.append((round(time.time(), 2), p.round(4).tolist(), robot._object(name).hidden, robot.joints().round(4).tolist(), round(float(robot._object(name).yaw), 3))); return p
    robot.locate = locate
t = time.time()
try:
    if "object" in args: print("before:", robot.locate(args["object"]).round(4).tolist(), flush=True)
    robot.arm()
    robot.shim.limits.workspace_low[2] = floor0 + lift; guard[0] = lift > 0
    try:
        r = run_skill(robot, skill, args)
    except Abandon as e:
        from rocky.skills.registry import SkillResult
        r = SkillResult(False, f"ABANDONED: {e}")
    guard[0] = False; robot.shim.limits.workspace_low[2] = floor0  # back to the standard floor for the rest skill
    print("watch:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in watch.items() if k != "obj"}, flush=True)
    print(skill, "->", r.success, r.message, r.data if hasattr(r, "data") else "", "| s", round(time.time() - t, 1), "| bus retries", robot.bus_retries, "| correction", np.round(getattr(robot, "ee_correction", np.zeros(3)), 4).tolist(), flush=True)
    if skill != "rest" and not robot.shim.stopped:
        rr = run_skill(robot, "rest", {}); print("rest ->", rr.success, rr.message, flush=True)
    time.sleep(0.6)
    if "object" in args: print("after:", robot.locate(args["object"]).round(4).tolist(), "hidden:", robot._object(args["object"]).hidden, flush=True)
finally:
    done[0] = True
    robot.close(); time.sleep(1.0)
    for f in ("feed_overhead.jpg", "feed_side.jpg", "feed.jpg"): shutil.copy(Path("runs/cameras") / f, out / f"end_{f}")
    (out / "track.json").write_text(json.dumps(track))
    print("torque off", flush=True)
