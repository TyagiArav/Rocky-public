"""Scene builder: a scene spec becomes a MuJoCo model of the SO-101 on a table.

Objects come from three templates (box, cylinder, sphere). The table top is the
plane z = 0 and the robot base sits on it at the origin, facing +x.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
INTERACTIONS = ("push", "touch", "reach", "pick", "pick_place")
GRASP_INTERACTIONS = ("pick", "pick_place")  # scenes for these are built with the grasp contact model below
SIZE_RANGE_M = (0.005, 0.06)  # any half-extent or radius
HALF_HEIGHT_MAX_M = 0.09  # a box or an upright cylinder may stand taller than it is wide: a drinks can is 16 cm
ROLLING_FRICTION_M = 0.001  # rolling resistance of round objects; a 2 cm ball slows at about 0.5 m/s^2
TABLE_X, TABLE_Y = (0.08, 0.40), (-0.26, 0.26)  # where objects and targets may be placed

# Grasp contact model. The robot's collision meshes are used as their convex hulls, and the hull of the
# gripper body fills the space between the jaws with a wedge that shoves an object out as the jaws come
# down over it. For a scene whose interaction is a grasp, the two jaws collide as boxes fitted to slices
# of their meshes instead. Contacts are also made stiff: at MuJoCo's default softness a 50 g object sank
# 1 cm into a closing jaw. Push scenes keep the original model, so results from them do not change.
JAW_BODIES = ("gripper", "moving_jaw_so101_v1")
JAW_SLICES_M = (-0.10, -0.08, -0.06, -0.04, -0.02, 0.01)  # along the jaws, from the palm to the tips (gripper frame x)
JAW_FRICTION = 0.2  # a contact takes the larger of the two frictions, so this is the floor and the object's value counts above it
# The real gripper carries the wrist camera on a bracket, which the arm model lacks. In grasp scenes it is a
# box (centre and half-sizes in the gripper body's frame, the same numbers the tracker fitted from overhead
# pictures: rocky.perception.tracker.WRIST_CAMERA_BOX), so a grasp that would put it through the object or
# the table fails in sim first.
WRIST_CAMERA_BOX = ((0.0, 0.05, -0.02), (0.03, 0.035, 0.04))
GRASP_SOLREF = (0.004, 1.0)  # contact time constant (s) and damping ratio; the default 0.02 s is 25 times softer
GRASP_IMPRATIO = 10.0  # with elliptic friction cones: resists the slow creep of a held object

# JSON schema for a scene spec, the contract between perception/Gemini and the sim lab.
SCENE_SCHEMA = {
    "type": "object",
    "required": ["objects"],
    "properties": {
        "objects": {
            "type": "array", "minItems": 1, "maxItems": 6,
            "items": {
                "type": "object",
                "required": ["name", "shape", "size", "pos"],
                "properties": {
                    "name": {"type": "string", "description": "unique short name, e.g. red_block"},
                    "shape": {"type": "string", "enum": list(SHAPES)},
                    "size": {"type": "array", "items": {"type": "number"},
                             "description": "half-extents in metres: box [x, y, z], cylinder [radius, half_height], sphere [radius]"},
                    "pos": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                            "description": "[x, y] on the table in metres, robot base frame"},
                    "mass": {"type": "number", "description": "kg, default 0.05"},
                    "friction": {"type": "number", "description": "sliding friction, default 0.6"},
                    "rgba": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                },
            },
        },
        "target": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                   "description": "[x, y] goal on the table, or null"},
        "interaction": {"type": "string", "enum": list(INTERACTIONS)},
    },
}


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
        if not self.name.replace("_", "").isalnum() or self.name in ("target", "table", "lookat"):
            raise ValueError(f"bad object name {self.name!r}: use letters, digits, and underscores")

    @property
    def aabb(self) -> tuple[float, float, float]:
        """Half-extents of the upright bounding box, whatever the shape."""
        if self.shape == "box":
            return tuple(float(v) for v in self.size)
        r = float(self.size[0])
        return (r, r, self.half_height)

    @property
    def half_height(self) -> float:
        return float(self.size[0] if self.shape == "sphere" else self.size[-1])


@dataclass
class SceneSpec:
    objects: list[ObjectSpec] = field(default_factory=lambda: [ObjectSpec()])
    target: tuple[float, float] | None = (0.25, 0.1)  # xy goal marker, or None
    target_radius: float = 0.02
    interaction: str = "push"
    table_z: float = 0.0  # table surface height in the robot base frame; negative when the arm's base sits above the table

    def __post_init__(self):
        if not -0.3 <= self.table_z <= 0.05:
            raise ValueError(f"table_z must be between -0.3 and 0.05 m, got {self.table_z!r}")
        if self.interaction not in INTERACTIONS:
            raise ValueError(f"interaction must be one of {INTERACTIONS}, got {self.interaction!r}")
        names = [o.name for o in self.objects]
        if len(set(names)) != len(names):
            raise ValueError(f"object names must be unique, got {names}")

    def to_dict(self) -> dict:
        out = dict(objects=[asdict(o) for o in self.objects], target=list(self.target) if self.target else None,
                   target_radius=self.target_radius, interaction=self.interaction)
        return dict(out, table_z=self.table_z) if self.table_z else out

    @classmethod
    def from_dict(cls, raw: dict) -> "SceneSpec":
        """Build a spec from untrusted JSON (a file, or Gemini's reply), checking every value."""
        if not isinstance(raw, dict) or not isinstance(raw.get("objects"), list) or not raw["objects"]:
            raise ValueError("scene spec needs a non-empty 'objects' list")
        if len(raw["objects"]) > 6:
            raise ValueError("a scene may have at most 6 objects")
        unknown = set(raw) - {"objects", "target", "target_radius", "interaction", "table_z"}
        if unknown:
            raise ValueError(f"unknown scene fields {sorted(unknown)}")

        def xy(v, what):
            if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(isinstance(c, (int, float)) and c == c for c in v):
                raise ValueError(f"{what} must be [x, y] numbers, got {v!r}")
            if not (TABLE_X[0] <= v[0] <= TABLE_X[1] and TABLE_Y[0] <= v[1] <= TABLE_Y[1]):
                raise ValueError(f"{what} {list(v)} is off the usable table area x {TABLE_X}, y {TABLE_Y}")
            return (float(v[0]), float(v[1]))

        objects = []
        for o in raw["objects"]:
            if not isinstance(o, dict):
                raise ValueError("each object must be a JSON object")
            extra = set(o) - {"name", "shape", "size", "pos", "mass", "friction", "rgba"}
            if extra:
                raise ValueError(f"unknown object fields {sorted(extra)}")
            size = o.get("size")
            if not isinstance(size, (list, tuple)) or not all(isinstance(c, (int, float)) for c in size):
                raise ValueError(f"object size must be a list of numbers, got {size!r}")
            tops = [HALF_HEIGHT_MAX_M if o.get("shape") in ("box", "cylinder") and i == len(size) - 1 else SIZE_RANGE_M[1] for i in range(len(size))]
            if not all(SIZE_RANGE_M[0] <= c <= top for c, top in zip(size, tops)):
                raise ValueError(f"object sizes must be within {SIZE_RANGE_M} m (half-height up to {HALF_HEIGHT_MAX_M} m), got {list(size)}")
            kw = dict(name=str(o.get("name", "")), shape=o.get("shape"), size=tuple(float(c) for c in size),
                      pos=xy(o.get("pos"), "object pos"))
            for k, lo, hi in (("mass", 0.001, 1.0), ("friction", 0.05, 2.0)):
                if k in o:
                    if not isinstance(o[k], (int, float)) or not lo <= o[k] <= hi:
                        raise ValueError(f"{k} must be between {lo} and {hi}, got {o[k]!r}")
                    kw[k] = float(o[k])
            if "rgba" in o:
                kw["rgba"] = tuple(float(c) for c in o["rgba"])
            objects.append(ObjectSpec(**kw))
        target = raw.get("target", None)
        return cls(objects=objects, target=xy(target, "target") if target is not None else None,
                   target_radius=float(raw.get("target_radius", 0.02)), interaction=raw.get("interaction", "push"),
                   table_z=float(raw.get("table_z", 0.0)))


_GEOM_TYPE = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
}


def _mj_size(shape: str, size) -> list[float]:
    s = list(size) + [0.0] * (3 - len(size))
    return s


def _jaw_boxes(mjs) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """(body, centre, quaternion, half-size) of boxes covering the jaws' collision meshes, slice by slice.

    The boxes are aligned with the gripper frame (x along the jaws, z the way the moving jaw opens) at the
    model's zero pose, where the jaws are parallel, and are given in their own body's frame."""
    model = mjs.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    site = model.site(EE_SITE).id
    Rs, ps = data.site_xmat[site].reshape(3, 3), data.site_xpos[site]
    boxes = []
    for name in JAW_BODIES:
        bid = model.body(name).id
        Rb, pb = data.xmat[bid].reshape(3, 3), data.xpos[bid]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (Rb.T @ Rs).flatten())
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != bid or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not model.geom_contype[g]:
                continue
            mesh = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mesh]: model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]].astype(np.float64)
            with np.errstate(all="ignore"):  # numpy's matmul warns spuriously on some builds
                loc = (data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T - ps) @ Rs
            for x0, x1 in zip(JAW_SLICES_M[:-1], JAW_SLICES_M[1:]):
                part = loc[(loc[:, 0] >= x0) & (loc[:, 0] < x1)]
                if len(part) < 8:
                    continue
                lo, hi = part.min(0), part.max(0)
                boxes.append((name, Rb.T @ (ps + Rs @ ((lo + hi) / 2) - pb), quat.copy(), np.maximum((hi - lo) / 2, 1e-4)))
    return boxes


def build_scene(spec: SceneSpec | None = None) -> mujoco.MjModel:
    """Compile a MuJoCo model for the scene spec."""
    spec = spec or SceneSpec()
    grasp = spec.interaction in GRASP_INTERACTIONS
    mjs = mujoco.MjSpec.from_file(str(ROBOT_XML))
    for g in mjs.geoms:  # robot collision geoms
        if g.contype or g.conaffinity:
            g.contype, g.conaffinity = _ARM["contype"], _ARM["conaffinity"]
    if grasp:
        boxes = _jaw_boxes(mjs)
        for g in mjs.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype and g.parent.name in JAW_BODIES:
                g.contype = 0
        for i, (body, pos, quat, half) in enumerate(boxes):
            mjs.body(body).add_geom(name=f"jaw_box_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, quat=quat, size=half,
                                    group=3, mass=0, friction=[JAW_FRICTION, 0.005, 0.0001], condim=4,
                                    solref=GRASP_SOLREF, rgba=[0.2, 0.6, 0.9, 0.4], **_ARM)
        centre, half = WRIST_CAMERA_BOX
        mjs.body("gripper").add_geom(name="wrist_camera", type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, size=half, group=3, mass=0,
                                     friction=[JAW_FRICTION, 0.005, 0.0001], solref=GRASP_SOLREF, rgba=[0.1, 0.1, 0.1, 0.6], **_ARM)
        mjs.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        mjs.option.impratio = GRASP_IMPRATIO

    mjs.visual.headlight.ambient = [0.35, 0.35, 0.35]
    mjs.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    mjs.visual.headlight.specular = [0, 0, 0]
    world = mjs.worldbody
    world.add_light(pos=[0.2, 0, 1.5], dir=[0, 0, -1], diffuse=[0.3, 0.3, 0.3], specular=[0.1, 0.1, 0.1])
    world.add_light(pos=[-0.3, -0.5, 1.0], dir=[0.3, 0.5, -1], diffuse=[0.15, 0.15, 0.15], specular=[0, 0, 0])
    world.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, spec.table_z],
        rgba=[0.6, 0.58, 0.55, 1], friction=[0.6, 0.005, 0.0001], **_TABLE,
    )
    # Cameras mirror the planned real ones: overhead looks straight down at the table.
    world.add_camera(name="overhead", pos=[0.25, 0, 0.75], quat=[1, 0, 0, 0], fovy=45)
    world.add_camera(name="front", pos=[0.75, -0.45, 0.4], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="lookat")
    world.add_body(name="lookat", pos=[0.2, 0, 0.08], mocap=True)

    for obj in spec.objects:
        body = world.add_body(name=obj.name, pos=[obj.pos[0], obj.pos[1], spec.table_z + obj.half_height])
        body.add_freejoint(name=f"{obj.name}_joint")
        # Round objects get rolling resistance (condim 6). Without it a sphere, or a cylinder that has
        # tipped onto its side, rolls across the table forever. Boxes keep the default contact model.
        round_kw = {} if obj.shape == "box" else dict(condim=6)
        if grasp:  # stiff contact, and friction against turning in the jaws for every shape
            round_kw = dict(condim=max(4, round_kw.get("condim", 3)), solref=GRASP_SOLREF)
        body.add_geom(
            name=f"{obj.name}_geom", type=_GEOM_TYPE[obj.shape], size=_mj_size(obj.shape, obj.size),
            mass=obj.mass, friction=[obj.friction, 0.005, 0.0001 if obj.shape == "box" else ROLLING_FRICTION_M],
            rgba=list(obj.rgba), **_OBJECT, **round_kw,
        )

    if spec.target is not None:
        world.add_site(
            name="target", pos=[spec.target[0], spec.target[1], spec.table_z + 0.001],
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
