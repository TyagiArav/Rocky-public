"""Table calibration: camera pixels <-> table coordinates in the robot's frame.

A homography from four or more pixel/table correspondences. In sim they come from
projecting known table points through the MuJoCo camera. On the real arm they come from
touching the gripper tip to markers on the table (`rocky.perception.table_setup`), and the
camera's lens distortion is removed first, because a homography only holds for straight-line optics.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
TABLE_FILE = REPO / "data" / "calibration" / "table.json"


class TableCalibration:
    def __init__(self, H: np.ndarray):
        self.H = np.asarray(H, dtype=float)  # maps homogeneous pixel (u, v, 1) to table (x, y, 1)

    @classmethod
    def from_points(cls, pixels, table_xy) -> "TableCalibration":
        """Least-squares homography (direct linear transform) from >= 4 correspondences."""
        px, xy = np.asarray(pixels, dtype=float), np.asarray(table_xy, dtype=float)
        if px.shape != xy.shape or px.ndim != 2 or px.shape[1] != 2 or len(px) < 4:
            raise ValueError("need at least four matching (u, v) and (x, y) points")
        rows = []
        for (u, v), (x, y) in zip(px, xy):
            rows.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
            rows.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
        _, _, vt = np.linalg.svd(np.asarray(rows))
        return cls(vt[-1].reshape(3, 3) / vt[-1][-1])

    def pixel_to_table(self, uv) -> np.ndarray:
        p = self.H @ np.array([uv[0], uv[1], 1.0])
        return p[:2] / p[2]

    def table_to_pixel(self, xy) -> np.ndarray:
        p = np.linalg.solve(self.H, np.array([xy[0], xy[1], 1.0]))
        return p[:2] / p[2]

    def gemini_point_to_table(self, point_yx, width: int, height: int) -> np.ndarray:
        """Gemini points are [y, x] on a 0 to 1000 scale, whatever the image size."""
        y, x = point_yx
        return self.pixel_to_table([x / 1000.0 * width, y / 1000.0 * height])


class Lens:
    """Radial lens distortion, division model: straight = centre + (seen - centre) / (1 + k1 r^2 + k2 r^4),
    with r the distance from the centre in units of `radius` (half the frame's diagonal)."""

    def __init__(self, k, centre, radius: float):
        self.k, self.centre, self.radius = [float(v) for v in k], np.asarray(centre, dtype=float), float(radius)

    def _gain(self, d: np.ndarray) -> np.ndarray:
        r2 = (d ** 2).sum(-1, keepdims=True)
        return 1 + self.k[0] * r2 + self.k[1] * r2 ** 2

    def undistort(self, uv) -> np.ndarray:
        """Pixels as the camera saw them -> where a distortion-free lens would have put them."""
        d = (np.asarray(uv, dtype=float) - self.centre) / self.radius
        return self.centre + self.radius * d / self._gain(d)

    def distort(self, uv) -> np.ndarray:
        """The inverse of `undistort`, by fixed-point iteration."""
        u = (np.asarray(uv, dtype=float) - self.centre) / self.radius
        d = u.copy()
        for _ in range(50):
            d = u * self._gain(d)
        return self.centre + self.radius * d

    def to_dict(self) -> dict:
        return dict(k=self.k, centre=self.centre.tolist(), radius=self.radius)


class CameraTableCalibration(TableCalibration):
    """A real camera: lens distortion removed, then the homography. Defined on the camera's full frame
    (`size`, width by height); `for_view` gives the same calibration for a centre-cropped, resized frame."""

    def __init__(self, H, lens: Lens, size, view=None, info: dict | None = None):
        super().__init__(H)
        self.lens, self.size, self.info = lens, (int(size[0]), int(size[1])), dict(info or {})
        self.scale, self.offset = (1.0, np.zeros(2)) if view is None else (float(view[0]), np.asarray(view[1], dtype=float))

    def for_view(self, width: int, height: int) -> "CameraTableCalibration":
        """For a frame cut to width/height from the middle of the full frame and resized, as `look` gives."""
        W, H = self.size
        if W / H > width / height:
            keep = round(H * width / height)
            view = (keep / width, [(W - keep) // 2, 0])
        else:
            keep = round(W * height / width)
            view = (W / width, [0, (H - keep) // 2])
        return CameraTableCalibration(self.H, self.lens, self.size, view, self.info)

    def pixel_to_table(self, uv) -> np.ndarray:
        return super().pixel_to_table(self.lens.undistort(np.asarray(uv, dtype=float) * self.scale + self.offset))

    def table_to_pixel(self, xy) -> np.ndarray:
        return (self.lens.distort(super().table_to_pixel(xy)) - self.offset) / self.scale

    def save(self, path: Path = TABLE_FILE) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(size=list(self.size), lens=self.lens.to_dict(), H=self.H.tolist(), **self.info), indent=1))
        return path

    @classmethod
    def load(cls, path: Path = TABLE_FILE) -> "CameraTableCalibration":
        if not path.is_file():
            raise FileNotFoundError(f"no table calibration at {path}; run `uv run rocky calibrate table`")
        d = json.loads(path.read_text())
        return cls(d["H"], Lens(**d["lens"]), d["size"], info={k: v for k, v in d.items() if k not in ("size", "lens", "H")})


def project(model: mujoco.MjModel, data: mujoco.MjData, camera: str, xyz, width: int, height: int) -> np.ndarray:
    """World point -> pixel (u, v) for a MuJoCo camera (pinhole, looking along its -z axis)."""
    cam = model.camera(camera).id
    rot = data.cam_xmat[cam].reshape(3, 3)
    local = rot.T @ (np.asarray(xyz, dtype=float) - data.cam_xpos[cam])
    f = 0.5 * height / np.tan(np.radians(model.cam_fovy[cam]) / 2)
    return np.array([width / 2 + f * local[0] / -local[2], height / 2 - f * local[1] / -local[2]])


def sim_calibration(model, data, camera: str = "overhead", width: int = 640, height: int = 480) -> TableCalibration:
    """Calibrate from four virtual markers on the table, as the ArUco procedure will on the real one."""
    markers = np.array([[0.10, -0.20], [0.10, 0.20], [0.38, 0.20], [0.38, -0.20]])
    pixels = [project(model, data, camera, [x, y, 0.0], width, height) for x, y in markers]
    return TableCalibration.from_points(pixels, markers)
