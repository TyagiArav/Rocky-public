"""Replay the tracker over frames logged in a real run. argv: run_dir [draw indices...]"""
import json, sys, cv2, numpy as np
from pathlib import Path
from rocky.perception import tracker as T
from rocky.sim.ik import Kinematics
from rocky.sim.scene import ObjectSpec
import mujoco
run = Path(sys.argv[1]); draw = {int(a) for a in sys.argv[2:]}
tr = json.loads((run / "track.json").read_text())
cam = T.OverheadCamera.load()
from rocky.sim.scene import build_scene, SceneSpec
model = build_scene(SceneSpec(objects=[], target=None))
kin = Kinematics(model); outline = T.ArmOutline(kin)
size = json.loads(Path("runs/real_scene.json").read_text())["objects"][0]["size"]
obj = T.Tracked(ObjectSpec(name="o", shape="box", size=tuple(size), pos=tuple(tr[0][1][:2])), yaw=tr[0][4], seen_at=0)
prev = None
for k in range(0, len(tr), 3):
    f = run / f"f_{k:04d}.jpg"
    if not f.exists(): continue
    img = cv2.imread(str(f)); q = np.array(tr[max(k - 1, 0)][3])
    arm = outline.mask(cam, q, img.shape, T.ARM_GROW_PX)
    T.update([obj], img, cam, arm=arm, when=k)
    jump = 0 if prev is None else np.linalg.norm(obj.xy - prev); prev = obj.xy.copy()
    print(k, round(tr[k][0] - tr[0][0], 1), "live", tr[k][1][:2], "| replay", obj.xy.round(3).tolist(), "hidden" if obj.hidden else "clean", "seen" if obj.seen_at == k else "STALE", "JUMP %.0f mm" % (jump * 1000) if jump > 0.03 else "")
    if k in draw:
        vis = img.copy(); vis[arm] = (vis[arm] * 0.5 + np.array([0, 0, 120])).astype(np.uint8)
        u, v = cam.pixels([[obj.xy[0], obj.xy[1], cam.table_z + 0.03]])[0]
        cv2.circle(vis, (int(u), int(v)), 9, (0, 255, 0), 3)
        cv2.imwrite(str(run / f"vis_{k:04d}.jpg"), vis[100:900, 300:1400])
