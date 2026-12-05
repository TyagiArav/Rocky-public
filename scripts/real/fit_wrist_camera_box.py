"""Find the unmodelled wrist-camera bracket in the gripper's frame from logged real frames. argv: run_dirs..."""
import json, sys, cv2, numpy as np, mujoco, itertools
from pathlib import Path
from rocky.perception import tracker as T
from rocky.sim.ik import Kinematics
from rocky.sim.scene import build_scene, SceneSpec
cam = T.OverheadCamera.load(); kin = Kinematics(build_scene(SceneSpec(objects=[], target=None))); outline = T.ArmOutline(kin)
body = kin.model.site_bodyid[kin.site]; print("body", kin.model.body(body).name)
frames = []
for run in map(Path, sys.argv[1:]):
    tr = json.loads((run / "track.json").read_text())
    for k in range(0, len(tr) - 1, 3):
        f = run / f"f_{k:04d}.jpg"
        if not f.exists(): continue
        img = cv2.imread(str(f)); q = np.array(tr[k][3])
        white = T.bright(img, cam); base = outline.mask(cam, q, img.shape, T.ARM_GROW_PX)
        obj = np.zeros_like(white)  # leave the charger out of the count
        u, v = cam.pixels([[tr[k][1][0], tr[k][1][1], cam.table_z + 0.03]])[0]
        resid = (white & ~base).astype(np.float32)
        S = cv2.boxFilter(resid, -1, (71, 71), normalize=False)
        outline.data.qpos[outline.qadr] = q; mujoco.mj_kinematics(kin.model, outline.data)
        frames.append((S, outline.data.xpos[body].copy(), outline.data.xmat[body].reshape(3, 3).copy(), q[4]))
print(len(frames), "frames; roll range", round(min(f[3] for f in frames), 2), round(max(f[3] for f in frames), 2))
grid = np.arange(-0.10, 0.101, 0.01); best = []
C = np.array(list(itertools.product(grid, grid, grid)))
score = np.zeros(len(C)); H, W = frames[0][0].shape
for S, p, R, _ in frames:
    world = p + C @ R.T
    with np.errstate(all="ignore"): px = np.round(cam.pixels(world)).astype(int)
    ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    score[ok] += np.sqrt(S[px[ok, 1], px[ok, 0]])  # sqrt: present in many frames beats huge in a few (the charger)
order = np.argsort(-score)[:6]
for i in order: print(C[i].round(2).tolist(), round(score[i]))
