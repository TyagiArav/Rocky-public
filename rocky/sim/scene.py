"""Scene builder: a scene spec becomes a MuJoCo model of the SO-101 on a table.

Objects come from three templates (box, cylinder, sphere). The table top is the
plane z = 0 and the robot base sits on it at the origin, facing +x.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROBOT_XML = Path(__file__).parent / "assets" / "so101" / "so101_new_calib.xml"

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
ALL_JOINTS = ARM_JOINTS + (GRIPPER_JOINT,)
EE_SITE = "gripperframe"

# Collision groups: the arm hits the table and objects but not itself.
_ARM = dict(contype=1, conaffinity=0)
_OBJECT = dict(contype=2, conaffinity=3)
_TABLE = dict(contype=0, conaffinity=3)

SHAPES = ("box", "cylinder", "sphere")


@dataclass
class ObjectSpec:
    """One rigid object. `size` is half-extents: box (x, y, z), cylinder (radius, half-height), sphere (radius,)."""

    name: str = "block"
    shape: str = "box"
    size: tuple[float, ...] = (0.02, 0.02, 0.02)
    pos: tuple[float, float] = (0.25, 0.0)  # xy on the table; z is set so it rests on the surface
    mass: float = 0.05
    friction: float = 0.6
    rgba: tuple[float, float, float, float] = (0.85, 0.2, 0.2, 1.0)

    def __post_init__(self):
        if self.shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}, got {self.shape!r}")
        need = {"box": 3, "cylinder": 2, "sphere": 1}[self.shape]
        if len(self.size) != need or min(self.size) <= 0:
            raise ValueError(f"{self.shape} needs {need} positive size values, got {self.size}")
        if self.mass <= 0 or self.friction <= 0:
            raise ValueError("mass and friction must be positive")

    @property
    def half_height(self) -> float:
        return float({"box": self.size[-1], "cylinder": self.size[1], "sphere": self.size[0]}[self.shape])


@dataclass
class SceneSpec:
    objects: list[ObjectSpec] = field(default_factory=lambda: [ObjectSpec()])
    target: tuple[float, float] | None = (0.25, 0.1)  # xy goal marker, or None
    target_radius: float = 0.02
    interaction: str = "push"


_GEOM_TYPE = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
}


def _mj_size(shape: str, size) -> list[float]:
    s = list(size) + [0.0] * (3 - len(size))
    return s


def build_scene(spec: SceneSpec | None = None) -> mujoco.MjModel:
    """Compile a MuJoCo model for the scene spec."""
    spec = spec or SceneSpec()
    mjs = mujoco.MjSpec.from_file(str(ROBOT_XML))
    for g in mjs.geoms:  # robot collision geoms
        if g.contype or g.conaffinity:
            g.contype, g.conaffinity = _ARM["contype"], _ARM["conaffinity"]

    world = mjs.worldbody
    world.add_light(pos=[0.2, 0, 1.5], dir=[0, 0, -1], diffuse=[0.5, 0.5, 0.5])
    world.add_light(pos=[-0.3, -0.5, 1.0], dir=[0.3, 0.5, -1], diffuse=[0.25, 0.25, 0.25])
    world.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
        rgba=[0.75, 0.72, 0.68, 1], friction=[0.6, 0.005, 0.0001], **_TABLE,
    )
    # Cameras mirror the planned real ones: overhead looks straight down at the table.
    world.add_camera(name="overhead", pos=[0.25, 0, 0.75], quat=[1, 0, 0, 0], fovy=45)
    world.add_camera(name="front", pos=[0.75, -0.45, 0.4], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="lookat")
    world.add_body(name="lookat", pos=[0.2, 0, 0.08], mocap=True)

    for obj in spec.objects:
        body = world.add_body(name=obj.name, pos=[obj.pos[0], obj.pos[1], obj.half_height])
        body.add_freejoint(name=f"{obj.name}_joint")
        body.add_geom(
            name=f"{obj.name}_geom", type=_GEOM_TYPE[obj.shape], size=_mj_size(obj.shape, obj.size),
            mass=obj.mass, friction=[obj.friction, 0.005, 0.0001], rgba=list(obj.rgba), **_OBJECT,
        )

    if spec.target is not None:
        world.add_site(
            name="target", pos=[spec.target[0], spec.target[1], 0.001],
            type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[spec.target_radius, 0.001, 0],
            rgba=[0.1, 0.8, 0.2, 0.6],
        )
    return mjs.compile()


def set_object_properties(model: mujoco.MjModel, name: str, shape: str, size, mass: float, friction: float) -> None:
    """Change an object's size, mass, and friction in place (per-episode randomization).

    The table takes the same sliding friction, because MuJoCo uses the larger of
    the two geoms' coefficients for a contact.
    """
    gid = model.geom(f"{name}_geom").id
    bid = model.body(name).id
    size = np.asarray(size, dtype=float)
    model.geom_size[gid] = _mj_size(shape, size)
    if shape == "box":
        x, y, z = 2 * size
        inertia = mass / 12.0 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
        rbound, aabb = np.linalg.norm(size), size
    elif shape == "cylinder":
        r, h = size[0], 2 * size[1]
        inertia = mass * np.array([(3 * r * r + h * h) / 12.0] * 2 + [r * r / 2.0])
        rbound, aabb = np.hypot(r, size[1]), np.array([r, r, size[1]])
    else:
        r = size[0]
        inertia = np.full(3, 0.4 * mass * r * r)
        rbound, aabb = r, np.full(3, r)
    model.body_mass[bid] = mass
    model.body_inertia[bid] = inertia
    model.geom_rbound[gid] = rbound
    model.geom_aabb[gid] = np.concatenate([np.zeros(3), aabb])
    model.geom_friction[gid, 0] = friction
    model.geom_friction[model.geom("table").id, 0] = friction


def joint_ids(model: mujoco.MjModel, names=ALL_JOINTS):
    """qpos addresses, dof addresses, and actuator ids for the named joints."""
    qadr = np.array([model.joint(n).qposadr[0] for n in names])
    dadr = np.array([model.joint(n).dofadr[0] for n in names])
    act = np.array([model.actuator(n).id for n in names])
    return qadr, dadr, act


def joint_limits(model: mujoco.MjModel, names=ALL_JOINTS):
    """Joint limits narrowed to the actuator control range."""
    lo = np.array([max(model.joint(n).range[0], model.actuator(n).ctrlrange[0]) for n in names])
    hi = np.array([min(model.joint(n).range[1], model.actuator(n).ctrlrange[1]) for n in names])
    return lo, hi
