"""Table calibration: camera pixels <-> table coordinates in the robot's frame.

A homography from four or more pixel/table correspondences. On the real arm the
correspondences come from printed ArUco markers at known table positions; in sim
they come from projecting known table points through the MuJoCo camera.
"""

from __future__ import annotations

import mujoco
import numpy as np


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
