"""The pick-and-place task in sim: one object, a target, and everything about them randomized.

`PickPlaceSim` is a sim backend (skills run on it exactly as they do on `SimBackend` or the real arm) with
`reset(config)` to set up one episode and `outcome()` to judge it with the fixed success check.

What a skill is told about the object is what a camera would tell it, not the truth: `locate`, `object_spec`
and `object_quat` return the position, size and turn with the measurement errors drawn for the episode.
`true_position` and `outcome` use the simulator's state. A grasp that only works on exact numbers fails here,
as it would on the table.

Each reset randomizes the object's size, mass, friction, turn, start and target, how hard the gripper can
squeeze, and those measurement errors, unless `reset(config)` pins them (the held-out set).
"""

from __future__ import annotations

import mujoco
import numpy as np

from rocky.io.backends import HOME, START_SPEED_CAP, SimBackend
from rocky.sim.push_env import home_arm, shape_size
from rocky.sim.rewards import SUCCESS_THRESHOLD_M, pick_place_success
from rocky.sim.scene import ObjectSpec, SceneSpec, set_object_properties

OBJECT = "object"
START_ABOVE_M = 0.03  # the tip starts at least this far above the object's top
LIFTED_M = 0.02  # an object whose centre rose this far was picked up

DEFAULT_RANDOMIZATION = dict(
    half_size=(0.0125, 0.025),  # each half-extent, metres: (low, high) for every axis, or three pairs
    mass=(0.01, 0.15),  # kg
    friction=(0.4, 1.0),  # above the jaws' own friction, so the object's value is the one that counts
    object_x=(0.16, 0.30),
    object_y=(-0.12, 0.12),
    target_x=(0.16, 0.30),
    target_y=(-0.12, 0.12),
    move_distance=(0.06, 0.22),  # start-to-target distance
    grip_torque=(1.0, 3.35),  # N m the gripper motor can give; the real one is limited to about half its rating
    seen_xy_m=0.004,  # standard deviation of the error in the position the skill is told
    seen_size=0.08,  # the size it is told is off by up to this fraction
    seen_yaw=0.10,  # rad, standard deviation
    home_noise=0.05,  # rad
)


class PickPlaceSim(SimBackend):
    name = "sim"

    def __init__(self, object_shape: str = "cylinder", table_z: float = 0.0, randomization: dict | None = None,
                 max_joint_speed: float = START_SPEED_CAP, control_dt: float = 0.05):
        self.object_shape = object_shape
        self.rand = {**DEFAULT_RANDOMIZATION, **(randomization or {})}
        scene = SceneSpec(objects=[ObjectSpec(name=OBJECT, shape=object_shape, size=shape_size(object_shape, (0.02, 0.02, 0.02)))],
                          target=(0.25, 0.1), interaction="pick_place", table_z=table_z)
        super().__init__(scene, control_dt=control_dt, max_joint_speed=max_joint_speed)
        joint = self.model.joint(f"{OBJECT}_joint")
        self._oq, self._ov = joint.qposadr[0], joint.dofadr[0]
        self._gripper_act = self.model.actuator("gripper").id
        self._table, self._object_geom = self.model.geom("table").id, self.model.geom(f"{OBJECT}_geom").id
        self.arm_table_contacts = 0
        self._home = home_arm(self.kin, table_z)
        self._rng = np.random.default_rng(0)
        self._seen = dict(xy=np.zeros(2), size=np.ones(3), yaw=0.0)
        self._half = np.full(3, 0.02)
        self._start_z, self.max_rise = 0.0, 0.0
        self.config: dict = {}
        self.on_step = self._watch

    # ---- episode setup ---------------------------------------------------------
    def sample_config(self, rng: np.random.Generator) -> dict:
        r = self.rand
        for _ in range(1000):
            start = np.array([rng.uniform(*r["object_x"]), rng.uniform(*r["object_y"])])
            target = np.array([rng.uniform(*r["target_x"]), rng.uniform(*r["target_y"])])
            if r["move_distance"][0] <= np.linalg.norm(target - start) <= r["move_distance"][1]:
                break
        else:
            raise RuntimeError("could not sample a start/target pair; check the randomization ranges")
        lo, hi = np.asarray(r["half_size"], dtype=float).T
        half = rng.uniform(lo, hi, size=3)
        if self.object_shape == "cylinder":
            half[1] = half[0]
        elif self.object_shape == "sphere":
            half[:] = half[0]
        return dict(
            object_xy=start.tolist(), target_xy=target.tolist(), yaw=float(rng.uniform(-np.pi, np.pi)),
            half_size=half.tolist(), mass=float(rng.uniform(*r["mass"])), friction=float(rng.uniform(*r["friction"])),
            grip_torque=float(rng.uniform(*r["grip_torque"])),
            seen_xy=(rng.normal(0.0, r["seen_xy_m"], 2)).tolist(),
            seen_size=(1.0 + rng.uniform(-r["seen_size"], r["seen_size"], 3)).tolist(),
            seen_yaw=float(rng.normal(0.0, r["seen_yaw"])),
            home_noise=(rng.uniform(-1, 1, 5) * r["home_noise"]).tolist(),
        )

    def reset(self, config: dict | None = None, seed: int | None = None) -> dict:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        cfg = config or self.sample_config(self._rng)
        self.config = cfg
        half = np.asarray(cfg["half_size"], dtype=float)
        self._half = half
        set_object_properties(self.model, OBJECT, self.object_shape, shape_size(self.object_shape, half), cfg["mass"], cfg["friction"])
        torque = float(cfg.get("grip_torque", 3.35))
        self.model.actuator_forcerange[self._gripper_act] = [-torque, torque]
        mujoco.mj_resetData(self.model, self.data)
        home = self._home
        rise = 2 * half[2] + START_ABOVE_M - (self.kin.fk(home)[2] - self.table_z)
        if rise > 0:  # a tall object: the arm starts above it, not inside it
            above = self.kin.fk(home) + [0.0, 0.0, rise]
            for pitch in (1.3, 0.9, None):
                home, err = self.kin.solve(above, self._home, pitch=pitch)
                if err < 5e-3:
                    break
            else:
                raise ValueError(f"no start pose above an object {2 * half[2] * 100:.0f} cm tall")
        q0 = np.append(home + np.asarray(cfg.get("home_noise", np.zeros(5)), dtype=float), HOME[5])
        if "start_joints" in cfg:  # a rehearsal: the arm starts where the real one is
            q0 = np.asarray(cfg["start_joints"], dtype=float)
        q0 = np.clip(q0, self.shim.limits.joint_low, self.shim.limits.joint_high)
        self.data.qpos[self.qadr] = q0
        self.data.ctrl[self.act] = q0
        yaw = cfg.get("yaw", 0.0)
        self.data.qpos[self._oq: self._oq + 7] = [cfg["object_xy"][0], cfg["object_xy"][1], self.table_z + half[2],
                                                  np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.model.site_pos[self.model.site("target").id] = [cfg["target_xy"][0], cfg["target_xy"][1], self.table_z + 0.001]
        mujoco.mj_forward(self.model, self.data)
        self.shim.reset(measured=q0)
        self.shim.rejections = 0
        self._seen = dict(xy=np.asarray(cfg.get("seen_xy", [0.0, 0.0]), dtype=float),
                          size=np.asarray(cfg.get("seen_size", [1.0, 1.0, 1.0]), dtype=float), yaw=float(cfg.get("seen_yaw", 0.0)))
        self._start_z, self.max_rise, self.arm_table_contacts = float(self.table_z + half[2]), 0.0, 0
        return cfg

    def _watch(self) -> None:
        self.max_rise = max(self.max_rise, float(self.data.qpos[self._oq + 2]) - self._start_z)
        for i in range(self.data.ncon):  # the arm touching the table is never part of the plan
            c = self.data.contact[i]
            if (c.geom1 == self._table and c.geom2 != self._object_geom) or (c.geom2 == self._table and c.geom1 != self._object_geom):
                self.arm_table_contacts += 1

    # ---- what the skill is told (a camera's view of it) ------------------------------
    def object_names(self) -> list[str]:
        return [OBJECT]

    def locate(self, name: str) -> np.ndarray:
        p = super().locate(name)
        if name == OBJECT:
            p[:2] += self._seen["xy"]
        return p

    def object_spec(self, name: str) -> ObjectSpec:
        half = self._half * self._seen["size"]
        if self.object_shape != "box":
            half[1] = half[0]
        return ObjectSpec(name=OBJECT, shape=self.object_shape, size=shape_size(self.object_shape, half))

    def object_quat(self, name: str) -> np.ndarray:
        w, x, y, z = super().object_quat(name)
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) + self._seen["yaw"]
        return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])

    # ---- the truth, for judging ----------------------------------------------------
    def true_position(self) -> np.ndarray:
        return self.data.qpos[self._oq: self._oq + 3].copy()

    def outcome(self) -> dict:
        """The episode judged on the simulator's own state, by the fixed success check."""
        pos, quat = self.true_position(), self.data.qpos[self._oq + 3: self._oq + 7].copy()
        target = np.asarray(self.config["target_xy"], dtype=float)
        dist = float(np.linalg.norm(pos[:2] - target))
        return dict(success=pick_place_success(pos, quat, target, float(self._half[2]), self.table_z, SUCCESS_THRESHOLD_M),
                    final_dist_m=dist, lifted=bool(self.max_rise >= LIFTED_M), max_rise_m=round(self.max_rise, 4),
                    upright=round(float(1 - 2 * (quat[1] ** 2 + quat[2] ** 2)), 3),
                    shim_rejections=int(self.shim.rejections), arm_table_contacts=int(self.arm_table_contacts))
