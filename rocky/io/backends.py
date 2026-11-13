"""Robot backends. Skills and tools talk to a backend; a backend talks to motors.

`SimBackend` drives the MuJoCo model. `RealBackend` is a stub until the arms are
assembled and calibrated. Both send every joint target through the safety shim.
"""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

from rocky.io.safety import SafetyLimits, SafetyShim
from rocky.sim.ik import Kinematics
from rocky.sim.scene import ALL_JOINTS, EE_SITE, ObjectSpec, SceneSpec, build_scene, joint_ids, joint_limits

HOME = np.array([0.0, -0.80, 0.74, 1.21, 0.0, -0.17])
WORKSPACE_LOW = np.array([0.04, -0.28, 0.005])
WORKSPACE_HIGH = np.array([0.42, 0.28, 0.35])
START_SPEED_CAP = 1.0  # rad/s; raised only after a skill has run cleanly


class SimBackend:
    name = "sim"

    def __init__(self, scene: SceneSpec | None = None, control_dt: float = 0.05, max_joint_speed: float = START_SPEED_CAP):
        self.scene = scene or SceneSpec()
        self.model = build_scene(self.scene)
        self.data = mujoco.MjData(self.model)
        self.n_substeps = max(1, round(control_dt / self.model.opt.timestep))
        self.control_dt = self.n_substeps * self.model.opt.timestep
        self.qadr, self.dadr, self.act = joint_ids(self.model, ALL_JOINTS)
        low, high = joint_limits(self.model, ALL_JOINTS)
        self.kin = Kinematics(self.model)
        self.shim = SafetyShim(
            SafetyLimits(low, high, WORKSPACE_LOW, WORKSPACE_HIGH, max_joint_speed=max_joint_speed),
            dt=self.control_dt, fk=self.kin.fk,
        )
        self.shim.on_stop(self._torque_off)
        self._ee = self.model.site(EE_SITE).id
        self._renderer = None
        self.on_step: Callable[[], None] | None = None  # e.g. frame recorder
        home = np.clip(HOME, low, high)
        self.data.qpos[self.qadr] = home
        self.data.ctrl[self.act] = home
        mujoco.mj_forward(self.model, self.data)
        self.shim.reset(measured=home)

    # ---- sensing ---------------------------------------------------------------
    def joints(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    def joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self.dadr].copy()

    def object_quat(self, name: str) -> np.ndarray:
        """Object orientation (w, x, y, z). Ground truth in sim."""
        if name not in self.object_names():
            raise KeyError(f"no object named {name!r}; scene has {self.object_names()}")
        return self.data.body(name).xquat.copy()

    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._ee].copy()

    def object_names(self) -> list[str]:
        return [o.name for o in self.scene.objects]

    def locate(self, name: str) -> np.ndarray:
        """Object centre in table coordinates. Ground truth in sim; perception on the real arm."""
        if name == "target" and self.scene.target is not None:
            return self.model.site("target").pos.copy()
        if name not in self.object_names():
            raise KeyError(f"no object named {name!r}; scene has {self.object_names()}")
        return self.data.body(name).xpos.copy()

    def object_spec(self, name: str) -> ObjectSpec:
        return next(o for o in self.scene.objects if o.name == name)

    def look(self, camera: str = "overhead", width: int = 640, height: int = 480) -> np.ndarray:
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            self._renderer = mujoco.Renderer(self.model, height, width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    # ---- acting ------------------------------------------------------------------
    def camera_calibration(self, camera: str = "overhead", width: int = 640, height: int = 480):
        """(table calibration, camera position xyz) for a camera, as the ArUco procedure gives on the real rig."""
        from rocky.perception.calibration import sim_calibration

        return (sim_calibration(self.model, self.data, camera, width, height),
                self.data.cam_xpos[self.model.camera(camera).id].copy())

    def command(self, target) -> np.ndarray:
        """Send one joint target through the shim and advance one control period."""
        cmd = self.shim.filter(target, self.joints())
        if not self.shim.stopped:
            self.data.ctrl[self.act] = cmd
        mujoco.mj_step(self.model, self.data, self.n_substeps)
        if self.on_step:
            self.on_step()
        return cmd

    def stop(self) -> None:
        self.shim.stop()

    def _torque_off(self) -> None:
        # Sim stand-in for cutting torque: hold where the arm is and drop the actuator gains' target.
        self.data.ctrl[self.act] = self.joints()

    # ---- persistence (the CLI is one process per call) ------------------------------
    def save_state(self) -> dict:
        return dict(
            scene=self.scene.to_dict(),
            qpos=self.data.qpos.tolist(), qvel=self.data.qvel.tolist(), ctrl=self.data.ctrl.tolist(),
            stopped=self.shim.stopped,
        )

    @classmethod
    def from_state(cls, state: dict) -> "SimBackend":
        scene = SceneSpec.from_dict(state["scene"])
        b = cls(scene)
        b.data.qpos[:] = state["qpos"]
        b.data.qvel[:] = state["qvel"]
        b.data.ctrl[:] = state["ctrl"]
        mujoco.mj_forward(b.model, b.data)
        b.shim.reset(measured=b.data.ctrl[b.act])
        if state.get("stopped"):
            b.shim.stop()
        return b


class RealBackend:
    """Placeholder for the LeRobot SO-101 follower. Filled in once the arm is calibrated (Phase 0/1)."""

    name = "real"

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "The real arm backend is not built yet: the arms are not assembled. Use --backend sim."
        )
