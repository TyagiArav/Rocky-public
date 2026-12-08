"""Position inverse kinematics for the SO-101 on the MuJoCo model (damped least squares).

Solves for the five arm joints so the gripper site reaches an xyz point. With
`pitch` set, the gripper's approach axis is also tilted to that angle below
horizontal (pi/2 = pointing straight down), which keeps pushes from scraping.
"""

from __future__ import annotations

import mujoco
import numpy as np

from rocky.sim.scene import ARM_JOINTS, EE_SITE, joint_ids, joint_limits


class Kinematics:
    """Forward and inverse kinematics on a private MjData, so callers' sim state is untouched."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(EE_SITE).id
        self.qadr, self.dadr, _ = joint_ids(model, ARM_JOINTS)
        self.low, self.high = joint_limits(model, ARM_JOINTS)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def _set(self, q_arm):
        self.data.qpos[self.qadr] = q_arm
        mujoco.mj_kinematics(self.model, self.data)

    def fk(self, q_arm) -> np.ndarray:
        """Gripper site position for the five arm joint angles."""
        self._set(np.asarray(q_arm, dtype=float)[: len(self.qadr)])
        return self.data.site_xpos[self.site].copy()

    def jaws_bottom(self, q) -> float:
        """Height (base frame z) of the lowest point of the jaws, for the arm joints and, if given, the gripper.
        The gripper site sits back from the jaws' very ends, so this is lower than `fk` by up to about a centimetre."""
        from rocky.sim.scene import ALL_JOINTS, JAW_BODIES

        q, m = np.asarray(q, dtype=float), self.model
        if getattr(self, "_jaws", None) is None:
            bodies = {m.body(b).id for b in JAW_BODIES}
            self._jaws = [(g, m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]: m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]].astype(float))
                          for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
            self._grip_adr = joint_ids(m, ALL_JOINTS)[0][-1]
        if len(q) > len(self.qadr):
            self.data.qpos[self._grip_adr] = q[len(self.qadr)]
        self._set(q[: len(self.qadr)])
        with np.errstate(all="ignore"):  # macOS's BLAS raises spurious warnings on small products
            return float(min((self.data.geom_xpos[g][2] + verts @ self.data.geom_xmat[g].reshape(3, 3)[2]).min() for g, verts in self._jaws))

    def approach(self, q_arm) -> np.ndarray:
        """Unit vector along the gripper's approach (jaw) direction."""
        self._set(np.asarray(q_arm, dtype=float)[: len(self.qadr)])
        return self.data.site_xmat[self.site].reshape(3, 3)[:, APPROACH_AXIS] * APPROACH_SIGN

    def jaw_axes(self, q_arm) -> tuple[np.ndarray, np.ndarray]:
        """(approach, opening): unit vectors out along the jaws, and the way the moving jaw swings open.
        The fixed jaw's inner face passes through the gripper site, so an object held against it sits on
        the opening side of the site."""
        self._set(np.asarray(q_arm, dtype=float)[: len(self.qadr)])
        R = self.data.site_xmat[self.site].reshape(3, 3)
        return R[:, APPROACH_AXIS] * APPROACH_SIGN, R[:, OPENING_AXIS].copy()

    def ee_delta_to_joints(self, q_arm, dxyz, damping: float = 0.02) -> np.ndarray:
        """Joint change that moves the gripper tip by a small Cartesian step (damped least squares)."""
        self._set(np.asarray(q_arm, dtype=float)[: len(self.qadr)])
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site)
        J = self._jacp[:, self.dadr]
        return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), np.asarray(dxyz, dtype=float))

    def solve(self, target, q_init, pitch: float | None = None, tol: float = 1e-3,
              max_iters: int = 200, damping: float = 0.03, locked: tuple[int, ...] = ()):
        """Return (q_arm, position_error_m). q_init seeds the search and breaks ties.
        Joints listed in `locked` (indices into the five arm joints) stay at their q_init value."""
        target = np.asarray(target, dtype=float)
        q = np.clip(np.asarray(q_init, dtype=float)[: len(self.qadr)], self.low, self.high)
        for _ in range(max_iters):
            self._set(q)
            mujoco.mj_comPos(self.model, self.data)
            err = target - self.data.site_xpos[self.site]
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site)
            J = self._jacp[:, self.dadr]
            e = err
            if pitch is not None:
                a = self.data.site_xmat[self.site].reshape(3, 3)[:, APPROACH_AXIS] * APPROACH_SIGN
                # d(a_z)/dq = (w x a)_z, with w = Jr dq
                Jr = self._jacr[:, self.dadr]
                Jz = np.array([np.cross(Jr[:, i], a)[2] for i in range(J.shape[1])])
                ez = -np.sin(pitch) - a[2]
                J = np.vstack([J, 0.1 * Jz])
                e = np.append(err, 0.1 * ez)
                done = np.linalg.norm(err) < tol and abs(ez) < 0.02
            else:
                done = np.linalg.norm(err) < tol
            if done:
                break
            if locked:
                J = J.copy()
                J[:, list(locked)] = 0.0
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(J.shape[0]), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.low, self.high)
        self._set(q)
        return q, float(np.linalg.norm(target - self.data.site_xpos[self.site]))


# The gripper site's x axis points out along the jaws (checked against the model at q = 0).
APPROACH_AXIS = 0
APPROACH_SIGN = 1.0
OPENING_AXIS = 2  # the site's z axis: the moving jaw opens towards +z (checked on the jaw meshes)
