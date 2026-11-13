"""The tool layer: the small set of calls Gemini, Claude, and the CLI share.

    look()  locate(name)  scene_spec(client)  joints()  run_skill(name, args)  train_skill(spec)  stop()

Learned skills come from the skill library (data/skills); `rocky curious` adds to it.

`train_skill(spec)` runs a sim-lab training job and returns its metrics.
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

    def scene_spec(self, client, width: int = 640, height: int = 480) -> dict:
        """What the overhead camera sees, as a scene spec the sim lab can build (one Gemini call)."""
        from rocky.perception.pointing import png_bytes
        from rocky.perception.scene_spec import scene_from_image

        frame = self.robot.look("overhead", width, height)
        calibration, camera_xyz = self.robot.camera_calibration("overhead", width, height)
        est = scene_from_image(client, png_bytes(frame), calibration, width, height, camera_xyz)
        return dict(success=est.ok, spec=est.spec.to_dict() if est.ok else None, problems=est.problems,
                    objects=[dict(name=d["name"], label=d["label"]) for d in est.detections])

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

    def train_skill(self, spec: dict) -> dict:
        """Train a push policy in the sim lab and score it on the held-out set. Never touches the arm.

        spec: {"reward_file": path to a reward source file, "steps": int, "seed": int (default 0)}.
        The reward file must pass the sandbox first. Blocks until training finishes.
        """
        from pathlib import Path

        from rocky.learn.experiment import REPO, train_and_score
        from rocky.learn.sandbox import validate_reward

        unknown = set(spec) - {"reward_file", "steps", "seed", "name"}
        if unknown or "reward_file" not in spec or "steps" not in spec:
            raise ValueError(f"train_skill spec needs reward_file and steps (optional seed, name); got {sorted(spec)}")
        steps, seed = int(spec["steps"]), int(spec.get("seed", 0))
        if not 1_000 <= steps <= 5_000_000:
            raise ValueError("steps must be between 1,000 and 5,000,000")
        path = (REPO / spec["reward_file"]).resolve()
        if not path.is_relative_to(REPO) or not path.is_file():
            raise ValueError(f"reward_file must be a file inside the repo, got {spec['reward_file']!r}")
        check = validate_reward(path.read_text())
        if not check.ok:
            return dict(success=False, message="reward failed sandbox validation", errors=check.errors)
        out = train_and_score(str(path.relative_to(REPO)), steps, seed, spec.get("name"))
        return dict(success=True, **out)

    def stop(self) -> dict:
        """Cut torque. Latches until the robot is reset."""
        self.robot.stop()
        return dict(stopped=True)
