"""The tool layer: the small set of calls Gemini, Claude, and the CLI share.

    look()  locate(name)  joints()  run_skill(name, args)  stop()

`train_skill` joins once the reward loop exists (Phase 2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rocky.io.backends import RealBackend, SimBackend
from rocky.sim.scene import ALL_JOINTS
from rocky.skills import SKILLS, run_skill as _run_skill

BACKENDS = {"sim": SimBackend, "real": RealBackend}


class Rocky:
    def __init__(self, robot=None, backend: str = "sim"):
        self.robot = robot if robot is not None else BACKENDS[backend]()

    def look(self, camera: str = "overhead", out: str | Path | None = None) -> np.ndarray:
        """Current camera frame (RGB array). Saved as an image if `out` is given."""
        frame = self.robot.look(camera)
        if out is not None:
            from PIL import Image

            Image.fromarray(frame).save(out)
        return frame

    def locate(self, name: str) -> dict:
        """An object's position in table coordinates, metres."""
        x, y, z = self.robot.locate(name)
        return dict(name=name, x=round(float(x), 4), y=round(float(y), 4), z=round(float(z), 4))

    def joints(self) -> dict:
        """Joint positions in radians, by joint name."""
        return {n: round(float(q), 4) for n, q in zip(ALL_JOINTS, self.robot.joints())}

    def skills(self) -> dict:
        return {s.name: dict(description=s.description, params=s.params) for s in SKILLS.values()}

    def run_skill(self, name: str, args: dict | None = None) -> dict:
        """Run a named skill through the safety shim. Returns success, a message, and skill data."""
        return _run_skill(self.robot, name, args).to_dict()

    def stop(self) -> dict:
        """Cut torque. Latches until the robot is reset."""
        self.robot.stop()
        return dict(stopped=True)
