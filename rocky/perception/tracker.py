"""Where loose objects are on the real table, from the overhead camera, with the arm in the picture.

    cam = OverheadCamera.load()                       # table calibration + the camera's position
    objects = scan(frame_bgr, cam, client)            # what is on the table (one Gemini call names things)
    update(objects, frame_bgr, cam, arm=mask)         # follow them in a newer frame

The mat is dark, so an object is a bright blob on it. Three things make that harder than it sounds:

* The camera sees a tall object partly from the side, so its outline on the table is bigger than its base
  and leans away from the point under the camera. With the camera's position known (`OverheadCamera`,
  solved from the jaw tip held at known points in the air) the outline is pulled back to the base.
* The arm is bright too. `arm_mask` draws where the arm must appear, from its joint angles and the same
  MuJoCo model the kinematics use, and those pixels are ignored.
* While the arm pushes an object it hides part of it. Then the object's last clean outline is slid over
  the picture to where it agrees best with the pixels the arm does not cover (`_fit_hidden`).

Flat paper markers are bright blobs as well; anything smaller than `MIN_SIDE_M` across is taken for one.
A dark object on the dark mat is not found by this module at all.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rocky.perception.calibration import CameraTableCalibration
from rocky.sim.scene import ObjectSpec

REPO = Path(__file__).resolve().parents[2]
CAMERA_FILE = REPO / "data" / "calibration" / "overhead_camera.json"
BRIGHT = 150  # grey level (0-255) above which a pixel is "not mat"
MIN_SIDE_M = 0.024  # blobs narrower than this are paper markers, not objects
MAX_SIDE_M = 0.13
REGION_X, REGION_Y = (0.07, 0.37), (-0.175, 0.175)  # the part of the mat objects may be on, metres
SAME_SIZE = 0.4  # a lost object is re-found in a blob whose sides are within this fraction of its own
MATCH_M = 0.05  # an object is the nearest blob within this distance of where it last was
DEFAULT_HEIGHT_M = 0.03
TALL_M = 0.08  # from this height up, a guessed height is too rough to work to: where the object stands and how much room the arm leaves hang on it
SCAN_BRUSH = 0.15  # a scan keeps a blob with up to this share of it inside the grown arm outline
ARM_GROW_PX = 14  # the drawn arm is grown by this much: model error, cables, and the arm moving between frame and joints
SEARCH_PX = 24  # how far a part-hidden object may have moved since its last clean view, per update
VISIBLE_REACH_M = 0.12  # a part-hidden object is looked for this far from where it last was
VISIBLE_AREA = 0.3  # and at least this fraction of its top must show
VISIBLE_TOL_M = 0.008  # how much longer than the object a visible piece's side may measure
MIN_VISIBLE = 0.35
# The wrist camera and its bracket are not in the arm model. Their place on the gripper (centre and
# half-sizes in the gripper body's frame, metres) was fitted to the bright pixels the model left
# uncovered in 51 overhead frames of a real push with the wrist rolled 0 to -1 rad.
WRIST_CAMERA_BOX = ((0.0, 0.05, -0.02), (0.03, 0.035, 0.04))  # fraction of a part-hidden object's outline band that must be uncovered to trust a fit


class OverheadCamera:
    """The table calibration plus where the camera is, so points above the table can be handled.

    `foot` is the table point straight under the lens and `height` its height above the table (metres).
    A point at height h above the table appears where the table point foot + (p - foot) * height / (height - h)
    would: farther from the foot the taller it is.
    """

    def __init__(self, calibration: CameraTableCalibration, foot_xy, height: float, table_z: float = 0.0):
        self.cal, self.foot, self.height, self.table_z = calibration, np.asarray(foot_xy, dtype=float), float(height), float(table_z)

    @classmethod
    def load(cls, path: Path = CAMERA_FILE, calibration: CameraTableCalibration | None = None) -> "OverheadCamera":
        cal = calibration or CameraTableCalibration.load()
        if not path.is_file():
            raise FileNotFoundError(f"no camera position at {path}")
        d = json.loads(path.read_text())
        return cls(cal, d["foot_xy"], d["height_above_table_m"], cal.info.get("table_z_m", 0.0))

    @property
    def xyz(self) -> np.ndarray:
        """Camera position with z measured up from the table (what `scene_spec.footprint` wants)."""
        return np.array([self.foot[0], self.foot[1], self.height])

    def plane(self, pixels) -> np.ndarray:
        """Pixels (N, 2) -> where their rays meet the table (N, 2)."""
        px = np.atleast_2d(np.asarray(pixels, dtype=float)) * self.cal.scale + self.cal.offset
        u = self.cal.lens.undistort(px)
        p = np.c_[u, np.ones(len(u))] @ self.cal.H.T
        return p[:, :2] / p[:, 2:3]

    def pixels(self, xyz) -> np.ndarray:
        """Points in the robot base frame (N, 3) -> pixels (N, 2)."""
        p = np.atleast_2d(np.asarray(xyz, dtype=float))
        h = np.minimum(p[:, 2] - self.table_z, 0.9 * self.height)
        m = self.foot + (p[:, :2] - self.foot) * (self.height / (self.height - h))[:, None]
        q = np.linalg.solve(self.cal.H, np.c_[m, np.ones(len(m))].T).T
        return (self.cal.lens.distort(q[:, :2] / q[:, 2:3]) - self.cal.offset) / self.cal.scale

    def base_of(self, outline_centre, height_m: float, share: float = 0.5) -> np.ndarray:
        """Centre of an upright object's base, from the centre of its outline on the table.
        The outline is the base joined to the top face, and the top face lands (k - 1) times farther from the
        foot than the base does, k = height / (height - object height); so the outline's centre is half that off.
        `share` is how much of that the centre is off by: 0.5 for base joined to top, 1 for an outline that is the
        top face alone."""
        e = (self.height / (self.height - height_m) - 1.0) * share
        return (np.asarray(outline_centre, dtype=float) + self.foot * e) / (1 + e)

    def lean(self, base_xy, height_m: float) -> np.ndarray:
        """How far the top face lands from the base on the table plane (a vector)."""
        return (np.asarray(base_xy, dtype=float) - self.foot) * (self.height / (self.height - height_m) - 1.0)


def solve_camera_position(tips_xyz, plane_xy, table_z: float) -> dict:
    """Camera foot point and height from points at known positions in the air (`tips_xyz`, base frame) and
    where the table calibration puts their pixels on the table (`plane_xy`). Linear least squares on
    plane = foot + (tip - foot) * H / (H - h)."""
    A, b = [], []
    for T, m in zip(np.asarray(tips_xyz, dtype=float), np.asarray(plane_xy, dtype=float)):
        h = T[2] - table_z
        for k in range(2):
            A.append([m[k] - T[k], h if k == 0 else 0.0, h if k == 1 else 0.0])
            b.append(m[k] * h)
    (H, cx, cy), *_ = np.linalg.lstsq(np.asarray(A), np.asarray(b), rcond=None)
    res = [np.linalg.norm(np.array([cx, cy]) + (T[:2] - [cx, cy]) * H / (H - (T[2] - table_z)) - m)
           for T, m in zip(np.asarray(tips_xyz, dtype=float), np.asarray(plane_xy, dtype=float))]
    return dict(height_above_table_m=float(H), foot_xy=[float(cx), float(cy)], rms_m=float(np.sqrt(np.mean(np.square(res)))),
                max_m=float(np.max(res)), points=len(res))


# ---- the arm in the picture --------------------------------------------------------------
class ArmOutline:
    """Draws where the arm appears in the overhead picture for a joint vector."""

    def __init__(self, kin, every: int = 6):
        import mujoco

        from rocky.sim.scene import ALL_JOINTS, joint_ids

        self.model, self.data = kin.model, mujoco.MjData(kin.model)
        self.qadr, _, _ = joint_ids(self.model, ALL_JOINTS)
        root = self.model.body_rootid[self.model.site_bodyid[kin.site]]
        self.parts = []  # (geom id, vertices in the geom's frame)
        for g in range(self.model.ngeom):
            body = self.model.geom_bodyid[g]
            if body == 0 or self.model.body_rootid[body] != root or self.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = self.model.geom_dataid[g]
            adr, n = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            self.parts.append((g, self.model.mesh_vert[adr:adr + n:every].copy()))
        c, half = (np.asarray(v, dtype=float) for v in WRIST_CAMERA_BOX)
        self.gripper = self.model.site_bodyid[kin.site]
        self.camera_box = c + half * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])

    def hulls(self, cam: OverheadCamera, joints) -> list[np.ndarray]:
        import cv2
        import mujoco

        self.data.qpos[self.qadr] = np.asarray(joints, dtype=float)[: len(self.qadr)]
        mujoco.mj_kinematics(self.model, self.data)
        out = []
        for g, verts in self.parts:
            with np.errstate(all="ignore"):  # macOS's BLAS raises spurious warnings on small float32 products
                world = self.data.geom_xpos[g] + verts.astype(float) @ self.data.geom_xmat[g].reshape(3, 3).T
            out.append(cv2.convexHull(cam.pixels(world).astype(np.float32)).reshape(-1, 2))
        box = self.data.xpos[self.gripper] + self.camera_box @ self.data.xmat[self.gripper].reshape(3, 3).T
        out.append(cv2.convexHull(cam.pixels(box).astype(np.float32)).reshape(-1, 2))
        return out

    def mask(self, cam: OverheadCamera, joints, shape, grow_px: int = ARM_GROW_PX) -> np.ndarray:
        import cv2

        m = np.zeros(shape[:2], np.uint8)
        for hull in self.hulls(cam, joints):
            cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 255)
        if grow_px:
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1)))
        return m > 0


# ---- blobs ----------------------------------------------------------------------------------
def _region_mask(cam: OverheadCamera, shape) -> np.ndarray:
    import cv2

    (x0, x1), (y0, y1) = REGION_X, REGION_Y
    edge = [[x, y0] for x in np.linspace(x0, x1, 12)] + [[x1, y] for y in np.linspace(y0, y1, 12)] + \
           [[x, y1] for x in np.linspace(x1, x0, 12)] + [[x0, y] for y in np.linspace(y1, y0, 12)]
    px = cam.pixels(np.c_[np.asarray(edge), np.full(len(edge), cam.table_z)])
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(px).astype(np.int32)], 255)
    return m > 0


def bright(frame_bgr, cam: OverheadCamera) -> np.ndarray:
    """Pixels on the usable mat that are brighter than the mat."""
    import cv2

    return (cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) > BRIGHT) & _region_mask(cam, frame_bgr.shape)


def blobs(white: np.ndarray, cam: OverheadCamera, arm: np.ndarray | None = None, min_px: int = 250,
          brush: float = 0.0) -> list[dict]:
    """Bright connected regions the arm does not touch, each with its outline's rectangle on the table plane.

    A region that reaches the (grown) arm is left out: part of it may be the arm, or hidden by it. With
    `brush`, a region is kept when no more than that share of it lies inside the grown outline: an object
    resting beside the folded arm only reaches the margin drawn round the arm, not the arm."""
    import cv2

    n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    touching = set(np.unique(labels[arm]).tolist()) if arm is not None else set()
    if brush and touching:
        inside = np.bincount(labels[arm], minlength=n)
        touching = {i for i in touching if inside[i] > brush * stats[i][cv2.CC_STAT_AREA]}
    out = []
    for i in range(1, n):
        if stats[i][cv2.CC_STAT_AREA] < min_px or i in touching:
            continue
        region = (labels == i).astype(np.uint8)
        contour = max(cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len).reshape(-1, 2)
        centre, sides, angle = _rect(contour, cam)
        x, y, bw, bh = (int(stats[i][k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        out.append(dict(centre=centre, sides=sides, angle=angle,
                        box=(x, y, bw, bh), patch=region[y:y + bh, x:x + bw].astype(bool), area_px=int(stats[i][cv2.CC_STAT_AREA])))
    return out


def objects_in(white: np.ndarray, cam: OverheadCamera, arm: np.ndarray | None = None) -> list[dict]:
    """The object-sized blobs, without any that sits inside a larger one: a can's lid shows as a bright rim
    round a bright middle, which is one object, not two."""
    found = sorted((b for b in blobs(white, cam, arm, brush=SCAN_BRUSH) if is_object(b)), key=lambda b: -max(b["sides"]))
    return [b for i, b in enumerate(found)
            if not any(np.linalg.norm(b["centre"] - a["centre"]) < min(a["sides"]) / 2 for a in found[:i])]


def is_object(blob: dict) -> bool:
    return MIN_SIDE_M <= min(blob["sides"]) and max(blob["sides"]) <= MAX_SIDE_M


@dataclass
class Tracked:
    """One object being followed: what it is (`spec`, sizes in metres) and where it was last seen."""

    spec: ObjectSpec
    yaw: float = 0.0
    label: str = ""
    seen_at: float = 0.0  # time of the last frame that placed it
    hidden: bool = False  # the last placement came from a part-hidden fit (or none was possible)
    template: np.ndarray | None = field(default=None, repr=False)  # last clean outline, a boolean image patch
    template_at: tuple[int, int] = (0, 0)  # the patch's top-left pixel
    outline: tuple | None = None  # (centre, sides) of the last clean outline, on the table plane
    top_only: bool = False  # the outline is the top face alone (a dark can with a bright lid), see `resize`

    @property
    def share(self) -> float:
        return 1.0 if self.top_only else 0.5

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def xy(self) -> np.ndarray:
        return np.asarray(self.spec.pos, dtype=float)

    def to_dict(self) -> dict:
        return dict(name=self.name, shape=self.spec.shape, size=list(self.spec.size), pos=list(self.spec.pos), yaw=self.yaw,
                    label=self.label, seen_at=self.seen_at, top_only=self.top_only,
                    outline=None if self.outline is None else [list(map(float, v)) for v in self.outline])

    @classmethod
    def from_dict(cls, d: dict) -> "Tracked":
        return cls(ObjectSpec(name=d["name"], shape=d["shape"], size=tuple(d["size"]), pos=tuple(d["pos"])), d.get("yaw", 0.0),
                   d.get("label", ""), d.get("seen_at", 0.0), top_only=bool(d.get("top_only", False)),
                   outline=None if d.get("outline") is None else tuple(tuple(v) for v in d["outline"]))


def _place(obj: Tracked, blob: dict, cam: OverheadCamera, when: float) -> None:
    """Move a tracked object to a clean blob."""
    h = 2 * obj.spec.half_height
    xy = cam.base_of(blob["centre"], h, obj.share)
    obj.spec.pos = (float(xy[0]), float(xy[1]))
    obj.yaw, obj.seen_at, obj.hidden = blob["angle"], when, False
    obj.template, obj.template_at = blob["patch"], blob["box"][:2]
    obj.outline = (tuple(float(v) for v in blob["centre"]), tuple(float(v) for v in blob["sides"]))


def resize(obj: Tracked, cam: OverheadCamera, height_m: float) -> None:
    """Give a tracked object a height (measured, or a first guess) and stand it where its last clean outline puts
    an object that tall.

    A dark can shows the camera only its bright lid. Its outline is then the top face alone, about as wide as it is
    long however far the can leans in the picture, where the outline of a bright can is longer by that lean; and its
    base is a whole lean back from the outline's centre, not half of one."""
    s = obj.spec
    if s.shape == "sphere":
        return
    size = list(s.size)
    size[-1] = float(height_m) / 2
    s.size = tuple(size)
    if obj.outline is None:
        return
    centre, sides = (np.asarray(v, dtype=float) for v in obj.outline)
    k = cam.height / (cam.height - height_m)
    lean = float(np.linalg.norm(centre - cam.foot)) * (k - 1) / k
    obj.top_only = bool(s.shape == "cylinder" and height_m >= TALL_M and sides[0] - sides[1] < lean / 2)
    xy = cam.base_of(centre, height_m, obj.share)
    s.pos = (float(xy[0]), float(xy[1]))


def footprint(blob: dict, cam: OverheadCamera, height_m: float) -> tuple[np.ndarray, tuple[float, float]]:
    """(base centre, half-extents along the blob's rectangle axes) for an upright object of this height."""
    xy = cam.base_of(blob["centre"], height_m)
    lean = cam.lean(xy, height_m)
    a = np.array([np.cos(blob["angle"]), np.sin(blob["angle"])])
    b = np.array([-a[1], a[0]])
    w, l = blob["sides"]
    return xy, (max(w - abs(lean @ a), 0.01) / 2, max(l - abs(lean @ b), 0.01) / 2)


def _rect(contour_px, cam: OverheadCamera):
    """(centre, (long side, short side), angle of the long side) of an outline, on the table plane, metres."""
    import cv2

    (cx, cy), (w, l), angle = cv2.minAreaRect((cam.plane(contour_px) * 1000).astype(np.float32))
    angle = np.radians(angle)
    if l > w:  # always (long side, short side), angle along the long side: the rectangle is the same, but
        w, l, angle = l, w, angle + np.pi / 2  # a size and a yaw that swap between looks are not
    return np.array([cx, cy]) / 1000, (w / 1000, l / 1000), float((angle + np.pi / 2) % np.pi - np.pi / 2)


def _fit_visible(obj: Tracked, white: np.ndarray, arm: np.ndarray, cam: OverheadCamera):
    """Place an object the arm partly covers from the piece that still shows. Returns (xy, yaw) or None.

    The piece's rectangle is as wide as the object wherever the arm does not cut it. Along a side that
    measures short, the object's known length is restored by growing the rectangle toward the arm. This
    needs no earlier view, so it follows an object that is being pushed and turned."""
    import cv2

    h = 2 * obj.spec.half_height
    known = sorted(2 * np.asarray(obj.spec.aabb[:2], dtype=float), reverse=True)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((white & ~arm).astype(np.uint8), connectivity=8)
    near_arm = cv2.dilate(arm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    best = None
    for i in range(1, n):
        if stats[i][cv2.CC_STAT_AREA] < 250:
            continue
        region = labels == i
        if not (region & near_arm).any():
            continue  # a clean blob: not this object, or it would have been matched already
        contour = max(cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len).reshape(-1, 2)
        centre, sides, angle = _rect(contour, cam)
        xy, half = footprint(dict(centre=centre, sides=sides, angle=angle), cam, h)
        seen = 2 * np.asarray(half)
        if seen[0] * seen[1] < VISIBLE_AREA * known[0] * known[1] or np.linalg.norm(xy - obj.xy) > VISIBLE_REACH_M:
            continue
        axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        fits = []
        for want, yaw in ((known, angle), (known[::-1], angle + np.pi / 2)):  # which of the piece's sides is the object's long one
            missing = np.asarray(want) - seen
            if np.all(missing > -VISIBLE_TOL_M):
                fits.append((float(np.clip(missing, 0, None).sum()), np.clip(missing, 0, None), yaw))
        for _, missing, yaw in sorted(fits, key=lambda f: (int((f[1] >= 0.003).sum()), f[0])):  # fewest hidden ends first
            centre_xy, ok = xy.copy(), True
            for k in range(2):
                if missing[k] < 0.003:
                    continue
                # the hidden end is the one that lies under the arm
                ends = [xy + sign * (seen[k] / 2 + missing[k] / 2) * axes[k] for sign in (1, -1)]
                px = np.round(cam.pixels([[e[0], e[1], cam.table_z + h] for e in ends])).astype(int)
                inside = [0 <= u < arm.shape[1] and 0 <= v < arm.shape[0] and bool(near_arm[v, u]) for u, v in px]
                if inside[0] == inside[1]:
                    ok = False
                    break
                centre_xy = centre_xy + (1 if inside[0] else -1) * missing[k] / 2 * axes[k]
            if ok:
                d = float(np.linalg.norm(centre_xy - obj.xy))
                if best is None or d < best[0]:
                    best = (d, centre_xy, float((yaw + np.pi / 2) % np.pi - np.pi / 2))
                break
    return None if best is None else best[1:]


def _fit_hidden(obj: Tracked, white: np.ndarray, arm: np.ndarray, search: int = SEARCH_PX, step: int = 2):
    """Slide the object's last clean outline to where it agrees best with the pixels the arm does not cover.
    Returns (dx, dy) in pixels, or None when too little of the outline's edge can be seen to tell."""
    import cv2

    t = obj.template
    th, tw = t.shape
    pad = search + 4
    x0, y0 = obj.template_at[0] - pad, obj.template_at[1] - pad
    H, W = white.shape
    if x0 < 0 or y0 < 0 or x0 + tw + 2 * pad > W or y0 + th + 2 * pad > H:
        return None
    win_w = white[y0:y0 + th + 2 * pad, x0:x0 + tw + 2 * pad]
    win_ok = ~arm[y0:y0 + th + 2 * pad, x0:x0 + tw + 2 * pad]
    big = np.zeros((th + 8, tw + 8), bool)
    big[4:-4, 4:-4] = t  # the outline with a rim of mat around it, so its edges count
    kernel = np.ones((9, 9), np.uint8)
    band = cv2.dilate(big.astype(np.uint8), kernel) != cv2.erode(big.astype(np.uint8), kernel)  # near the outline's edge
    best, best_score = None, -1.0
    for dy in range(-search, search + 1, step):
        for dx in range(-search, search + 1, step):
            ys, xs = pad + dy - 4, pad + dx - 4
            w = win_w[ys:ys + th + 8, xs:xs + tw + 8]
            ok = win_ok[ys:ys + th + 8, xs:xs + tw + 8] & band
            seen = ok.sum()
            if seen < MIN_VISIBLE * band.sum():
                continue
            score = float(((w == big) & ok).sum() / seen) - 1e-4 * (abs(dx) + abs(dy))  # ties go to the smaller move
            if score > best_score:
                best, best_score = (dx, dy), score
    return best if best_score > 0.8 else None


def update(objects: list[Tracked], frame_bgr, cam: OverheadCamera, arm: np.ndarray | None = None, when: float | None = None) -> None:
    """Follow every tracked object into a newer frame. An object the arm touches or covers is marked `hidden`:
    it is placed from the piece that still shows, and keeps its last position when too little does."""
    when = time.time() if when is None else when
    white = bright(frame_bgr, cam)
    found = objects_in(white, cam, arm)
    used, lost = set(), []
    for obj in objects:
        h = 2 * obj.spec.half_height
        cands = [(float(np.linalg.norm(cam.base_of(b["centre"], h, obj.share) - obj.xy)), i) for i, b in enumerate(found) if i not in used]
        d, i = min(cands, default=(np.inf, None))
        if i is not None and d <= MATCH_M:
            used.add(i)
            _place(obj, found[i], cam, when)
            continue
        obj.hidden = True
        seen = _fit_visible(obj, white, arm, cam) if arm is not None else None
        if seen is not None:
            obj.spec.pos, obj.yaw, obj.seen_at = (float(seen[0][0]), float(seen[0][1])), seen[1], when
            obj.template = None  # the last clean outline no longer says where the object is
            continue
        shift = _fit_hidden(obj, white, arm) if obj.template is not None and arm is not None else None
        if shift is None:
            lost.append(obj)
            continue
        th, tw = obj.template.shape
        old = np.array([obj.template_at[0] + tw / 2, obj.template_at[1] + th / 2])
        moved = cam.plane([old + shift])[0] - cam.plane([old])[0]
        obj.spec.pos = (float(obj.spec.pos[0] + moved[0]), float(obj.spec.pos[1] + moved[1]))
        obj.template_at = (obj.template_at[0] + shift[0], obj.template_at[1] + shift[1])
        obj.seen_at = when
    # An object that was pushed while hidden can turn up farther away than MATCH_M. It is taken to be the
    # nearest unclaimed blob of about its size, if there is one.
    for obj in lost:
        h = 2 * obj.spec.half_height
        want = sorted(2 * np.asarray(obj.spec.aabb[:2]))
        cands = []
        for i, b in enumerate(found):
            if i in used:
                continue
            xy, half = footprint(b, cam, h)
            got = sorted(2 * np.asarray(half))
            if all(abs(g - w) <= SAME_SIZE * w for g, w in zip(got, want)):
                cands.append((float(np.linalg.norm(xy - obj.xy)), i))
        if cands:
            _, i = min(cands)
            used.add(i)
            _place(obj, found[i], cam, when)


def _fresh_name(base: str, taken: set[str]) -> str:
    name, n = base, 2
    while name in taken:
        name, n = f"{base}_{n}", n + 1
    taken.add(name)
    return name


def scan(frame_bgr, cam: OverheadCamera, client=None, arm: np.ndarray | None = None, when: float | None = None,
         view=(640, 480), side_bgr=None) -> tuple[list[Tracked], list[str]]:
    """What is on the table. Returns (objects, notes).

    Geometry comes from the bright blobs. With a Gemini client, one scene call (the same one the sim lab
    uses) supplies each object's name, nearest simple shape and a guess at its height; without one, objects
    are boxes called object_1, object_2, ... of `DEFAULT_HEIGHT_M`. A Gemini object with no blob near it is
    reported in the notes and left out, since it could not be followed."""
    import cv2

    when = time.time() if when is None else when
    white = bright(frame_bgr, cam)
    found = objects_in(white, cam, arm)
    notes, guesses = [], []
    if client is not None and found:
        from rocky.perception.scene_spec import scene_from_image

        w, h = view
        cal = cam.cal.for_view(w, h)
        H, W = frame_bgr.shape[:2]
        keep = round(H * w / h)
        crop = frame_bgr[:, (W - keep) // 2:(W - keep) // 2 + keep] if W / H > w / h else frame_bgr
        small = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode(".png", small)
        side = None
        if side_bgr is not None:  # heights are read from the side view; 720 px on the long side is plenty
            k = 720 / max(side_bgr.shape[:2])
            side = cv2.imencode(".png", cv2.resize(side_bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))[1].tobytes()
        est = scene_from_image(client, png.tobytes(), cal, w, h, cam.xyz, tag="scene_real", side_png=side)
        notes += est.problems
        if est.ok:
            guesses = [(o, d) for o, d in zip(est.spec.objects, est.detections)]
    objects, taken, used = [], set(), set()
    for blob in found:
        height, shape, name, label = DEFAULT_HEIGHT_M, "box", None, ""
        near = [(float(np.linalg.norm(np.asarray(o.pos) - cam.base_of(blob["centre"], 2 * o.half_height))), j)
                for j, (o, _) in enumerate(guesses) if j not in used]
        d, j = min(near, default=(np.inf, None))
        if j is not None and d <= MATCH_M:
            used.add(j)
            o, det = guesses[j]
            height, shape, name, label = 2 * o.half_height, o.shape, o.name, det["label"]
        xy, (hx, hy) = footprint(blob, cam, height)
        if shape == "cylinder" and j is not None:
            # A dark can shows the camera only its bright lid, which is narrower than its body; Gemini boxes the
            # whole can. Its radius is taken when larger, within reason.
            r = float(np.clip(guesses[j][0].size[0], (hx + hy) / 2, 1.6 * (hx + hy) / 2))
            hx = hy = r
        size = {"box": (hx, hy, height / 2), "cylinder": ((hx + hy) / 2, height / 2), "sphere": ((hx + hy) / 2,)}[shape]
        spec = ObjectSpec(name=_fresh_name(name or "object_1", taken), shape=shape, size=tuple(float(s) for s in size),
                          pos=(float(xy[0]), float(xy[1])))
        obj = Tracked(spec, label=label)
        _place(obj, blob, cam, when)
        if height >= TALL_M:
            resize(obj, cam, height)  # a dark can's bright lid is not its whole outline
        objects.append(obj)
    notes += [f"{o.name!r}: Gemini saw it at {np.round(o.pos, 3).tolist()} but no bright blob is there; it cannot be followed"
              for j, (o, _) in enumerate(guesses) if j not in used]
    return objects, notes
