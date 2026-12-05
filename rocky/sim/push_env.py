"""RockyPush-v0: push a block to a target on the table with the SO-101.

Observation (32 floats): joint positions (6), joint velocities (6), gripper tip
position (3), block position (3), block quaternion (4), target xy (2), then three
derived vectors scaled by 10: gripper-to-block (3), block-to-target xy (2), block
half-extents (3). Without the relative vectors SAC did not learn to reach the block.
Action (5 floats in [-1, 1]): per-step deltas for the five arm joints, scaled to
the safety shim's speed cap and passed through the shim. The gripper stays closed.
`action_mode="ee"` instead takes 3 floats, a Cartesian step of the gripper tip that
is converted to joint deltas and sent through the same shim.

Each reset randomizes block size, mass, friction, yaw, start, and target, unless
`reset(options={"config": {...}})` pins them (used for the held-out set).

`object_shape` swaps the box for an upright cylinder or a sphere (the curiosity loop trains on the
shape the camera saw). The object is still called "block" in configs and reward state, and its size
is always the three half-extents of its bounding box, so observations and rewards keep one layout.
The `block_half_size` range is (low, high) for every axis, or three (low, high) pairs, one per axis.

`table_z` is the table's height in the robot base frame (0 by default; negative when the arm's base sits
above the work surface, as on the real rig). The block, the target, the home pose and the workspace floor
all move with it, so a policy trained at one height sees the same task that much lower.
"""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from rocky.io.safety import SafetyLimits, SafetyShim
from rocky.sim.ik import Kinematics
from rocky.sim.rewards import SUCCESS_THRESHOLD_M, manual_push_reward, push_success
from rocky.sim.scene import (
    ALL_JOINTS, ARM_JOINTS, EE_SITE, ObjectSpec, SceneSpec, build_scene, joint_ids, joint_limits,
    set_object_properties,
)

HOME_ARM = np.array([0.0, -0.80, 0.74, 1.21, 0.0])  # tip 8 cm above the table at x = 0.2, pointing down
WORKSPACE_LOW = np.array([0.04, -0.28, 0.005])
WORKSPACE_HIGH = np.array([0.42, 0.28, 0.35])

DEFAULT_RANDOMIZATION = dict(
    block_half_size=(0.0125, 0.025),  # each half-extent, metres
    block_mass=(0.02, 0.15),  # kg
    friction=(0.3, 1.0),
    block_x=(0.16, 0.30),
    block_y=(-0.12, 0.12),
    target_x=(0.14, 0.32),
    target_y=(-0.14, 0.14),
    push_distance=(0.05, 0.15),  # start-to-target distance
    home_noise=0.05,  # rad
)


def home_arm(kin: Kinematics, table_z: float = 0.0) -> np.ndarray:
    """The home pose for a table at `table_z`: the same tip position over the table and the same gripper tilt."""
    if not table_z:
        return HOME_ARM.copy()
    pitch = float(np.arcsin(-kin.approach(HOME_ARM)[2]))
    q, err = kin.solve(kin.fk(HOME_ARM) + [0.0, 0.0, table_z], HOME_ARM, pitch=pitch)
    if err > 2e-3:
        raise ValueError(f"no home pose for a table at z = {table_z} m (inverse kinematics error {err * 100:.1f} cm)")
    return q


def shape_size(shape: str, half_extents) -> tuple[float, ...]:
    """Bounding-box half-extents -> the scene builder's size for that shape."""
    x, _, z = (float(v) for v in half_extents)
    return {"box": tuple(float(v) for v in half_extents), "cylinder": (x, z), "sphere": (x,)}[shape]


def push_observation(joint_pos, joint_vel, ee_pos, block_pos, block_quat, target_xy, half_extents,
                     relative: bool = True) -> np.ndarray:
    """The policy's observation. Shared with the learned-skill runner so both build it the same way."""
    block, ee, target = np.asarray(block_pos), np.asarray(ee_pos), np.asarray(target_xy)
    parts = [joint_pos, joint_vel, ee, block, block_quat, target]
    if relative:
        parts += [10 * (block - ee), 10 * (target - block[:2]), 10 * np.asarray(half_extents)]
    return np.concatenate(parts).astype(np.float32)


class RockyPushEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        reward_fn: Callable[[dict], float] = manual_push_reward,  # any reward(state) -> float
        control_dt: float = 0.05,
        max_joint_speed: float = 1.5,
        success_threshold: float = SUCCESS_THRESHOLD_M,
        randomization: dict | None = None,
        render_mode: str | None = None,
        camera: str = "front",
        relative_obs: bool = True,
        action_mode: str = "joint",
        ee_step_m: float = 0.015,
        object_shape: str = "box",
        table_z: float = 0.0,
    ):
        self.table_z = float(table_z)
        self.object_shape = object_shape
        self.action_mode, self.ee_step_m = action_mode, ee_step_m
        self.relative_obs = relative_obs
        self.reward_fn = reward_fn
        self.success_threshold = success_threshold
        self.rand = {**DEFAULT_RANDOMIZATION, **(randomization or {})}
        self.render_mode = render_mode
        self.camera = camera

        self.model = build_scene(SceneSpec(objects=[ObjectSpec(name="block", shape=object_shape, size=shape_size(object_shape, (0.02, 0.02, 0.02)))],
                                           table_z=self.table_z))
        self.data = mujoco.MjData(self.model)
        self.n_substeps = max(1, round(control_dt / self.model.opt.timestep))
        self.control_dt = self.n_substeps * self.model.opt.timestep

        self.qadr, self.dadr, self.act = joint_ids(self.model, ALL_JOINTS)
        low, high = joint_limits(self.model, ALL_JOINTS)
        self.gripper_closed = low[-1]
        self.kin = Kinematics(self.model)
        self.home = home_arm(self.kin, self.table_z)
        self.shim = SafetyShim(
            SafetyLimits(low, high, WORKSPACE_LOW + [0.0, 0.0, self.table_z], WORKSPACE_HIGH, max_joint_speed=max_joint_speed),
            dt=self.control_dt,
            fk=self.kin.fk,
        )
        self._ee = self.model.site(EE_SITE).id
        self._target_site = self.model.site("target").id
        block_joint = self.model.joint("block_joint")
        self._bq = block_joint.qposadr[0]
        self._bv = block_joint.dofadr[0]
        self._block_size = np.full(3, 0.02)
        self._target = np.zeros(3)
        self._prev_block = np.zeros(3)
        self._renderer = None

        self.action_space = spaces.Box(-1.0, 1.0, (3 if action_mode == "ee" else len(ARM_JOINTS),), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (32 if relative_obs else 24,), np.float32)

    # ---- episode setup ---------------------------------------------------------
    def sample_config(self, rng: np.random.Generator) -> dict:
        r = self.rand
        for _ in range(1000):
            block = np.array([rng.uniform(*r["block_x"]), rng.uniform(*r["block_y"])])
            target = np.array([rng.uniform(*r["target_x"]), rng.uniform(*r["target_y"])])
            if r["push_distance"][0] <= np.linalg.norm(target - block) <= r["push_distance"][1]:
                break
        else:
            raise RuntimeError("could not sample a start/target pair; check the randomization ranges")
        yaw = float(rng.uniform(-np.pi, np.pi))
        lo, hi = np.asarray(r["block_half_size"], dtype=float).T  # scalars, or one value per axis
        half = rng.uniform(lo, hi, size=3)
        if self.object_shape == "cylinder":
            half[1] = half[0]
        elif self.object_shape == "sphere":
            half[:] = half[0]
        return dict(
            block_xy=block.tolist(),
            target_xy=target.tolist(),
            block_yaw=yaw,
            block_half_size=half.tolist(),
            block_mass=float(rng.uniform(*r["block_mass"])),
            friction=float(rng.uniform(*r["friction"])),
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        cfg = (options or {}).get("config") or self.sample_config(self.np_random)
        self.config = cfg
        size = np.asarray(cfg["block_half_size"], dtype=float)
        self._block_size = size
        set_object_properties(self.model, "block", self.object_shape, shape_size(self.object_shape, size),
                              cfg["block_mass"], cfg["friction"])

        mujoco.mj_resetData(self.model, self.data)
        noise = self.np_random.uniform(-1, 1, len(ARM_JOINTS)) * self.rand["home_noise"]
        if "home_noise" in cfg:  # held-out configs pin the arm's start too
            noise = np.asarray(cfg["home_noise"], dtype=float)
        q0 = np.append(self.home + noise, self.gripper_closed)
        self.data.qpos[self.qadr] = q0
        self.data.ctrl[self.act] = q0
        yaw = cfg.get("block_yaw", 0.0)
        self.data.qpos[self._bq : self._bq + 7] = [
            cfg["block_xy"][0], cfg["block_xy"][1], self.table_z + size[2], np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
        ]
        self._target = np.array([cfg["target_xy"][0], cfg["target_xy"][1], self.table_z + size[2]])
        self.model.site_pos[self._target_site] = [self._target[0], self._target[1], self.table_z + 0.001]
        mujoco.mj_forward(self.model, self.data)
        self.shim.reset(measured=q0)
        self._prev_block = self._block_pos()
        return self._obs(), {"config": cfg}

    # ---- stepping ----------------------------------------------------------------
    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        measured = self.data.qpos[self.qadr].copy()
        reference = measured if self.shim.last_command is None else self.shim.last_command
        target = reference.copy()
        if self.action_mode == "ee":
            target[: len(ARM_JOINTS)] += self.kin.ee_delta_to_joints(reference, action * self.ee_step_m)
        else:
            target[: len(ARM_JOINTS)] += action * self.shim.max_step()[: len(ARM_JOINTS)]
        target[-1] = self.gripper_closed
        self.data.ctrl[self.act] = self.shim.filter(target, measured)  # the only write to the motors

        self._prev_block = self._block_pos()
        mujoco.mj_step(self.model, self.data, self.n_substeps)

        state = self.state(action)
        reward = float(self.reward_fn(state))
        dist = float(np.linalg.norm(state["block_pos"][:2] - self._target[:2]))
        info = {
            "is_success": push_success(state["block_pos"], self._target, self.success_threshold),
            "block_target_dist": dist,
            "shim_rejected": self.shim.last_report.rejected is not None,
        }
        return self._obs(), reward, False, False, info

    # ---- state ---------------------------------------------------------------------
    def _block_pos(self) -> np.ndarray:
        return self.data.qpos[self._bq : self._bq + 3].copy()

    def state(self, action=None) -> dict:
        """Everything a reward function may read (see rocky.sim.rewards)."""
        return dict(
            ee_pos=self.data.site_xpos[self._ee].copy(),
            block_pos=self._block_pos(),
            block_quat=self.data.qpos[self._bq + 3 : self._bq + 7].copy(),
            block_size=self._block_size.copy(),
            target_pos=self._target.copy(),
            prev_block_pos=self._prev_block.copy(),
            joint_pos=self.data.qpos[self.qadr].copy(),
            joint_vel=self.data.qvel[self.dadr].copy(),
            action=np.zeros(self.action_space.shape[0]) if action is None else np.asarray(action, dtype=float),
        )

    def _obs(self) -> np.ndarray:
        d = self.data
        return push_observation(d.qpos[self.qadr], d.qvel[self.dadr], d.site_xpos[self._ee],
                                d.qpos[self._bq : self._bq + 3], d.qpos[self._bq + 3 : self._bq + 7],
                                self._target[:2], self._block_size, self.relative_obs)

    # ---- rendering -----------------------------------------------------------------
    def render(self, camera: str | None = None, width: int = 640, height: int = 480):
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            self._renderer = mujoco.Renderer(self.model, height, width)
        self._renderer.update_scene(self.data, camera=camera or self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
