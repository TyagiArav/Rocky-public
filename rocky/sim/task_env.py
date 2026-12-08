"""Any table task in sim: the objects of one scene, randomized, with a record of what happened to them.

`TaskSim` is a sim backend (skills and plans run on it as they do on `SimBackend` or the real arm).
`reset(config)` sets up one episode and `judge(goal)` scores it with the fixed checks in rocky.sim.checks.

The scene is a list of objects as a scan (or Gemini, for an imagined object) describes them:

    {"name": "can", "shape": "cylinder", "size": [0.033, 0.06], "pos": [0.26, 0.0], "yaw": 0.0,
     "mass": [0.012, 0.02], "friction": [0.3, 0.6]}

Each reset moves every object a little, turns it, and redraws its size, mass and friction, how hard the
gripper can squeeze, and the errors in what the skill is told (`locate`, `object_spec`, `object_quat` give a
camera's view; the checks read the simulator's truth). Scenes are always built with the grasp contact model.
"""

from __future__ import annotations

import mujoco
import numpy as np

from rocky.io.backends import HOME, START_SPEED_CAP, SimBackend
from rocky.sim import checks
from rocky.sim.push_env import home_arm, shape_size
from rocky.sim.scene import JAW_BODIES, TABLE_X, TABLE_Y, ObjectSpec, SceneSpec, set_object_properties

START_ABOVE_M = 0.03
DEFAULT_RANDOMIZATION = dict(
    jitter_m=0.02,  # each object starts within this of where the scene has it
    yaw=0.35,  # rad either way; round objects are turned freely
    size=0.06,  # every half-extent is off by up to this fraction
    grip_torque=(1.0, 3.35),  # N m; the real gripper is limited to about half its rating
    seen_xy_m=0.004, seen_size=0.06, seen_yaw=0.08,  # errors in what the skill is told
    home_noise=0.05,
    height_error_m=0.0,  # the table and what is on it sit up to this much higher or lower than the robot is told
)
COLOURS = ((0.85, 0.2, 0.2, 1), (0.2, 0.45, 0.85, 1), (0.2, 0.7, 0.3, 1), (0.9, 0.7, 0.1, 1), (0.6, 0.3, 0.7, 1), (0.9, 0.9, 0.9, 1))


def _pair(v, default):
    if v is None:
        return default
    if isinstance(v, (int, float)):
        return (float(v), float(v))
    return (float(v[0]), float(v[1]))


def _half(shape, size) -> np.ndarray:
    """Half-extents (x, y, z) of a spec's size."""
    return np.asarray(ObjectSpec(shape=shape, size=tuple(size)).aabb, dtype=float)


class TaskSim(SimBackend):
    name = "sim"

    def __init__(self, objects: list[dict], table_z: float = 0.0, marker=None, randomization: dict | None = None,
                 max_joint_speed: float = START_SPEED_CAP, control_dt: float = 0.05, height_error_m: float = 0.0):
        """`height_error_m` is a stress test for the real arm: the table and everything on it sit this much higher than the
        robot is told (as when the arm sags below its commands or the table's height was measured wrong)."""
        self.rand = {**DEFAULT_RANDOMIZATION, **(randomization or {})}
        self.objects = [dict(o) for o in objects]
        specs = [ObjectSpec(name=o["name"], shape=o["shape"], size=tuple(float(v) for v in o["size"]), pos=tuple(o["pos"]),
                            rgba=tuple(o.get("rgba") or COLOURS[i % len(COLOURS)])) for i, o in enumerate(self.objects)]
        scene = SceneSpec(objects=specs, target=tuple(marker) if marker is not None else None, interaction="pick_place", table_z=table_z)
        super().__init__(scene, control_dt=control_dt, max_joint_speed=max_joint_speed)
        self._fixed_error, self.height_error, self._true_z = float(height_error_m), 0.0, float(table_z)
        m = self.model
        self._names = [o["name"] for o in self.objects]
        self._adr = {n: (m.joint(f"{n}_joint").qposadr[0], m.joint(f"{n}_joint").dofadr[0]) for n in self._names}
        self._geom_obj = {m.geom(f"{n}_geom").id: n for n in self._names}
        jaw_ids = [m.body(b).id for b in JAW_BODIES]
        self._geom_jaw = {g: jaw_ids.index(m.geom_bodyid[g]) for g in range(m.ngeom) if m.geom_bodyid[g] in jaw_ids}
        self._table = m.geom("table").id
        self._gripper_act = m.actuator("gripper").id
        self._home = home_arm(self.kin, table_z)
        self._rng = np.random.default_rng(0)
        self._f6 = np.zeros(6)
        self.config: dict = {}
        self.trace: dict = {}
        self.plan_step = ""  # set by a running plan; contacts are filed under it
        self.on_frame = None  # called every control step, for recording a video
        self.on_step = self._watch

    # ---- episode setup ---------------------------------------------------------
    def sample_config(self, rng: np.random.Generator) -> dict:
        r = self.rand
        for _ in range(200):
            placed, ok = {}, True
            for o in self.objects:
                half = _half(o["shape"], o["size"]) * (1.0 + rng.uniform(-r["size"], r["size"], 3))
                if o["shape"] != "box":
                    half[1] = half[0]
                if o["shape"] == "sphere":
                    half[2] = half[0]
                xy = np.asarray(o["pos"], dtype=float) + rng.uniform(-1, 1, 2) * r["jitter_m"]
                xy = np.clip(xy, [TABLE_X[0], TABLE_Y[0]], [TABLE_X[1], TABLE_Y[1]])
                yaw = float(o.get("yaw", 0.0)) + (rng.uniform(-np.pi, np.pi) if o["shape"] != "box" else rng.uniform(-1, 1) * r["yaw"])
                placed[o["name"]] = dict(
                    xy=xy.tolist(), yaw=float(yaw), half_size=half.tolist(),
                    mass=float(rng.uniform(*_pair(o.get("mass"), (0.03, 0.08)))), friction=float(rng.uniform(*_pair(o.get("friction"), (0.4, 0.8)))),
                    seen_xy=rng.normal(0.0, r["seen_xy_m"], 2).tolist(),
                    seen_size=(1.0 + rng.uniform(-r["seen_size"], r["seen_size"], 3)).tolist(), seen_yaw=float(rng.normal(0.0, r["seen_yaw"])))
            names = list(placed)
            for i, a in enumerate(names):  # nothing starts inside anything else
                for b in names[i + 1:]:
                    gap = np.linalg.norm(np.subtract(placed[a]["xy"], placed[b]["xy"]))
                    if gap < np.linalg.norm(placed[a]["half_size"][:2]) + np.linalg.norm(placed[b]["half_size"][:2]) + 0.005:
                        ok = False
            if ok:
                break
        else:
            raise RuntimeError("could not place the scene's objects apart; they start too close together")
        return dict(objects=placed, grip_torque=float(rng.uniform(*r["grip_torque"])), home_noise=(rng.uniform(-1, 1, 5) * r["home_noise"]).tolist(),
                    height_error=float(rng.uniform(-1, 1) * r["height_error_m"]))

    def nominal_config(self) -> dict:
        """The scene exactly as described, told to the skill without error."""
        return dict(objects={o["name"]: dict(xy=list(o["pos"]), yaw=float(o.get("yaw", 0.0)), half_size=_half(o["shape"], o["size"]).tolist(),
                                             mass=float(np.mean(_pair(o.get("mass"), (0.05, 0.05)))),
                                             friction=float(np.mean(_pair(o.get("friction"), (0.6, 0.6))))) for o in self.objects},
                    grip_torque=1.7)

    def reset(self, config: dict | None = None, seed: int | None = None) -> dict:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        cfg = config or self.sample_config(self._rng)
        self.config = cfg
        mujoco.mj_resetData(self.model, self.data)
        # the robot and its shim go by the height they were told; the table itself may be a little off that
        self.height_error = self._fixed_error + float(cfg.get("height_error", 0.0))
        self._true_z = self.table_z + self.height_error
        self.model.geom_pos[self._table][2] = self._true_z
        tallest = 0.0
        self._seen = {}
        for o in self.objects:
            c = cfg["objects"][o["name"]]
            half = np.asarray(c["half_size"], dtype=float)
            set_object_properties(self.model, o["name"], o["shape"], shape_size(o["shape"], half), c["mass"], c["friction"])
            q = self._adr[o["name"]][0]
            self.data.qpos[q: q + 7] = [c["xy"][0], c["xy"][1], self._true_z + half[2], np.cos(c["yaw"] / 2), 0, 0, np.sin(c["yaw"] / 2)]
            tallest = max(tallest, 2 * half[2])
            self._seen[o["name"]] = dict(xy=np.asarray(c.get("seen_xy", [0, 0]), dtype=float),
                                         size=np.asarray(c.get("seen_size", [1, 1, 1]), dtype=float), yaw=float(c.get("seen_yaw", 0.0)))
        torque = float(cfg.get("grip_torque", 3.35))
        self.model.actuator_forcerange[self._gripper_act] = [-torque, torque]
        home = start_pose(self.kin, self.table_z, tallest, self._home)
        q0 = np.append(home + np.asarray(cfg.get("home_noise", np.zeros(5)), dtype=float), HOME[5])
        if "start_joints" in cfg:
            q0 = np.asarray(cfg["start_joints"], dtype=float)
        q0 = np.clip(q0, self.shim.limits.joint_low, self.shim.limits.joint_high)
        self.data.qpos[self.qadr] = q0
        self.data.ctrl[self.act] = q0
        mujoco.mj_forward(self.model, self.data)
        self.shim.reset(measured=q0)
        self.shim.rejections = 0
        self.plan_step = ""
        self.ee_correction = np.zeros(3)
        self.trace = dict(dt=self.control_dt, marker=list(self.scene.target) if self.scene.target else None, arm_table_contacts=0,
                          shim_rejections=0, gripper=[], touches={}, steps={},
                          objects={o["name"]: dict(pos=[], up=[], jaw_force=[], on_table=[], on_object=[], arm_touch=[],
                                                   half_height=float(cfg["objects"][o["name"]]["half_size"][2]),
                                                   radius=float(min(cfg["objects"][o["name"]]["half_size"][:2]))) for o in self.objects})
        self._watch()
        return cfg

    def _watch(self) -> None:
        d, t = self.data, self.trace
        force = {n: [0.0, 0.0] for n in self._names}
        table = dict.fromkeys(self._names, False)
        arm = dict.fromkeys(self._names, False)
        other = {n: [] for n in self._names}
        for i in range(d.ncon):
            c = d.contact[i]
            o1, o2 = self._geom_obj.get(c.geom1), self._geom_obj.get(c.geom2)
            if o1 is None and o2 is None:
                if self._table in (c.geom1, c.geom2):
                    t["touches"].setdefault(self.plan_step, set()).add("arm on the table")
                    t["arm_table_contacts"] += 1  # the arm touching the table is never part of a plan
                continue
            if o1 and o2:
                other[o1].append(o2)
                other[o2].append(o1)
                continue
            name, g = (o1, c.geom2) if o1 else (o2, c.geom1)
            if g == self._table:
                table[name] = True
                continue
            arm[name] = True
            side = self._geom_jaw.get(g)
            part = "wrist camera" if self.model.geom(g).name == "wrist_camera" else ("fixed jaw", "moving jaw")[side] if side is not None else "arm"
            t["touches"].setdefault(self.plan_step, set()).add(f"{part} on {name}")
            if side is not None:
                mujoco.mj_contactForce(self.model, d, i, self._f6)
                force[name][side] += float(self._f6[0])
        for n in self._names:
            q = self._adr[n][0]
            o = t["objects"][n]
            quat = d.qpos[q + 3: q + 7]
            o["pos"].append(d.qpos[q: q + 3].tolist())
            o["up"].append(float(1 - 2 * (quat[1] ** 2 + quat[2] ** 2)))
            o["jaw_force"].append(force[n])
            o["on_table"].append(table[n])
            o["on_object"].append(other[n])
            o["arm_touch"].append(arm[n])
            span = t["steps"].setdefault(self.plan_step, {}).setdefault(n, [o["pos"][-1], o["pos"][-1], 1.0])
            span[1], span[2] = o["pos"][-1], o["up"][-1]
        t["gripper"].append(float(d.qpos[self.qadr[5]]))
        t["shim_rejections"] = int(self.shim.rejections)
        if self.on_frame:
            self.on_frame()

    def settle(self, seconds: float = 0.5) -> None:
        """Hold still so things come to rest before the episode is judged."""
        hold = self.joints() if self.shim.last_command is None else self.shim.last_command
        for _ in range(int(seconds / self.control_dt)):
            self.command(hold)

    # ---- what the skill is told (a camera's view of it) ------------------------------
    def locate(self, name: str) -> np.ndarray:
        p = super().locate(name)
        if name in self._seen:
            p[:2] += self._seen[name]["xy"]
        p[2] -= self.height_error
        return p

    def object_spec(self, name: str) -> ObjectSpec:
        o = next(o for o in self.objects if o["name"] == name)
        half = np.asarray(self.config["objects"][name]["half_size"], dtype=float) * self._seen[name]["size"]
        if o["shape"] != "box":
            half[1] = half[0]
        return ObjectSpec(name=name, shape=o["shape"], size=shape_size(o["shape"], half))

    def object_quat(self, name: str) -> np.ndarray:
        w, x, y, z = super().object_quat(name)
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) + self._seen[name]["yaw"]
        return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])

    # ---- judging, and pictures ---------------------------------------------------------
    def judge(self, goal: list[dict], extra=()) -> dict:
        return checks.judge(self.trace, goal, extra)

    def frame(self, width: int = 480, height: int = 360, azimuth: float = 215.0, elevation: float = -30.0, distance: float = 0.8) -> np.ndarray:
        if getattr(self, "_film", None) is None or (self._film.width, self._film.height) != (width, height):
            self._film = mujoco.Renderer(self.model, height, width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.2, 0.0, self.table_z + 0.06]
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        self._film.update_scene(self.data, camera=cam)
        return self._film.render()


def start_pose(kin, table_z: float, tallest_m: float, home=None) -> np.ndarray:
    """Arm joints a plan starts from: the home pose, raised if need be so the tip is above the tallest object.
    Practice starts here, and a real arm is brought here from rest (the `ready` skill) before a plan runs."""
    home = home_arm(kin, table_z) if home is None else home
    rise = tallest_m + START_ABOVE_M - (kin.fk(home)[2] - table_z)
    if rise <= 0:
        return home
    above = kin.fk(home) + [0.0, 0.0, rise]  # something tall: the arm starts above it, not inside it
    for pitch in (1.3, 0.9, None):
        q, err = kin.solve(above, home, pitch=pitch)
        if err < 5e-3:
            return q
    raise ValueError(f"no start pose above an object {tallest_m * 100:.0f} cm tall")
