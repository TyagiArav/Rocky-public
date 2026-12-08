"""The real SO-101 arms, on LeRobot's Feetech bus.

`LeaderArm` is only ever read. `RealBackend` is the follower: opening it reads and
writes nothing that moves a motor, `arm()` turns torque on with the goal set to where
the arm already is, and `command()` is the single place a goal position is written,
after the safety shim has filtered it.

Units. LeRobot reports the five arm joints in degrees about the middle of each joint's
calibrated range and the gripper as 0..100 % of its range. The rest of Rocky uses the
MuJoCo model's radians, whose zero is that same mid-range pose, so arm joints convert
by deg <-> rad and the gripper maps linearly onto the model's gripper range.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rocky.io.safety import SafetyLimits, SafetyShim
from rocky.sim.scene import ALL_JOINTS

REPO = Path(__file__).resolve().parents[2]
HARDWARE_FILE = REPO / "data" / "hardware.json"
CALIBRATION_DIR = REPO / "data" / "calibration"
CONTROL_HZ = 30.0
FEED_FILE = REPO / "runs" / "cameras" / "feed.jpg"  # written by `rocky camera-feed`
FEED_MAX_AGE_S = 2.0
BUS_READ_TRIES = 6  # joint reads tried, 50 ms apart, before a silent bus is an error
FEED_CHECK_EVERY = 10  # commands between checks that the camera feeds are still live
FRAME_LATENCY_S = 0.1  # roughly how long before its file is written a feed frame was taken
FEED_DIR = FEED_FILE.parent


def feed_path(name: str) -> Path:
    """Where `rocky camera-feed` publishes camera `name`. The wrist camera keeps the original
    feed.jpg, which `look` reads; every other camera gets feed_<name>.jpg beside it."""
    return FEED_FILE if name == "wrist" else FEED_FILE.with_name(f"feed_{name}.jpg")

class HardwareError(RuntimeError):
    """The arms are not in a state Rocky can use (unplugged, uncalibrated, ports swapped)."""


@dataclass(frozen=True)
class Hardware:
    follower_port: str
    leader_port: str
    camera_index: int | None = None
    # How far the arm's base sits above the table (a riser or clamp block), metres. The sim
    # has the base on the table, so the real floor is this much lower in the base frame.
    base_height_m: float = 0.0
    # Every camera to publish, by name -> where it is: the camera's unique id as `rocky cameras`
    # prints it (e.g. {"side": "0x1430000c456366"}; it names the USB port, so it holds however many
    # cameras are plugged in, until the camera moves to another port), or a bare OpenCV index
    # (which shifts whenever a camera is plugged in or out). Left out, the only camera is the
    # wrist one at camera_index.
    cameras: dict[str, int | str] | None = None
    # Cameras mounted turned, by name -> degrees clockwise (90, 180 or 270) to turn the picture
    # so it is upright, e.g. {"side": 90} for a camera on its side. Left out, a camera is upright.
    camera_rotation: dict[str, int] | None = None

    def rotation(self, camera: str) -> int:
        degrees = (self.camera_rotation or {}).get(camera, 0)
        if degrees not in (0, 90, 180, 270):
            raise HardwareError(f"camera_rotation for {camera!r} is {degrees!r}; it must be 0, 90, 180 or 270")
        return degrees

    def camera_names(self) -> list[str]:
        """Every configured camera, plugged in or not."""
        if self.cameras:
            return list(self.cameras)
        return [] if self.camera_index is None else ["wrist"]

    def camera_map(self) -> dict[str, int]:
        """Name -> OpenCV index for every configured camera that is plugged in right now."""
        if not self.cameras:
            return {} if self.camera_index is None else {"wrist": self.camera_index}
        ids, out = None, {}
        for name, where in self.cameras.items():
            if isinstance(where, int):
                out[name] = where
                continue
            if ids is None:
                ids = [c.get("spcamera_unique-id") for c in system_cameras()]
            if where in ids:
                out[name] = ids.index(where)
        return out

    @classmethod
    def load(cls, path: Path | None = None) -> "Hardware":
        path = HARDWARE_FILE if path is None else path
        if not path.is_file():
            raise HardwareError(f"no hardware file at {path}; it names the follower and leader serial ports")
        return cls(**json.loads(path.read_text()))


# ---- units ---------------------------------------------------------------------
JOINT_OFFSETS_FILE = CALIBRATION_DIR / "follower_joint_offsets.json"
SCENE_FILE = REPO / "runs" / "real_scene.json"  # the objects `scan` found, kept between CLI calls


def joint_offsets(path: Path | None = None) -> np.ndarray:
    """Radians to add to the follower's joint readings so they match the arm model (zeros if never measured).

    The by-hand calibration calls whatever pose the arm was held in "zero", which can be several degrees
    from the model's zero. `rocky calibrate table` measures the difference from touches on the flat table.
    """
    path = JOINT_OFFSETS_FILE if path is None else path
    if not path.is_file():
        return np.zeros(len(ALL_JOINTS))
    saved = json.loads(path.read_text())["offsets_deg"]
    return np.deg2rad([float(saved.get(n, 0.0)) for n in ALL_JOINTS])


def to_radians(positions: dict[str, float], gripper_range: tuple[float, float]) -> np.ndarray:
    """LeRobot positions by joint name -> joint vector in the MuJoCo model's radians."""
    lo, hi = gripper_range
    q = [np.deg2rad(positions[n]) for n in ALL_JOINTS[:-1]]
    q.append(lo + (hi - lo) * positions[ALL_JOINTS[-1]] / 100.0)
    return np.array(q, dtype=float)


def from_radians(q, gripper_range: tuple[float, float]) -> dict[str, float]:
    """Inverse of `to_radians`."""
    lo, hi = gripper_range
    q = np.asarray(q, dtype=float)
    out = {n: float(np.rad2deg(v)) for n, v in zip(ALL_JOINTS[:-1], q[:-1])}
    out[ALL_JOINTS[-1]] = float((q[-1] - lo) / (hi - lo) * 100.0)
    return out


# ---- bus -----------------------------------------------------------------------
def _open_bus(port: str, role: str):
    """A connected bus with the role's calibration loaded and checked against the motors. Reads only."""
    import draccus
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

    path = CALIBRATION_DIR / f"{role}.json"
    if not path.is_file():
        raise HardwareError(f"the {role} arm is not calibrated: {path} is missing. Run `rocky calibrate {role}`.")
    with open(path) as f, draccus.config_type("json"):
        calibration = draccus.load(dict[str, MotorCalibration], f)
    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, n in enumerate(ALL_JOINTS[:-1])}
    motors[ALL_JOINTS[-1]] = Motor(len(ALL_JOINTS), "sts3215", MotorNormMode.RANGE_0_100)
    bus = SerialMotorsBus(port=port, motors=motors, calibration=calibration)
    bus.connect()
    try:
        if not bus.is_calibrated:
            raise HardwareError(
                f"the {role} arm's motors do not hold the calibration in {path} (is this the {role} port?). "
                f"Run `rocky calibrate {role}`."
            )
    except Exception:
        bus.disconnect(disable_torque=False)
        raise
    return bus


def system_cameras() -> list[dict]:
    """The cameras macOS lists, in OpenCV's index order (by unique id). Empty off macOS, or
    when the list cannot be read."""
    if sys.platform != "darwin":
        return []
    try:
        listing = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"], capture_output=True, text=True, timeout=15
        ).stdout
        return sorted(json.loads(listing)["SPCameraDataType"], key=lambda c: c.get("spcamera_unique-id", ""))
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return []


def phone_camera_indices() -> dict[int, str]:
    """Camera indices that are an iPhone or iPad, which macOS offers as a Continuity Camera.

    Opening one takes over the phone, so Rocky never does. OpenCV numbers the Mac's cameras
    in order of their unique id, so the same order over the system's camera list gives each
    one's index. Empty off macOS, or when the list cannot be read.
    """
    phones = {}
    for index, camera in enumerate(system_cameras()):
        name = camera.get("_name", "")
        if any(word in f"{name} {camera.get('spcamera_model-id', '')}" for word in ("iPhone", "iPad")):
            phones[index] = name
    return phones


def _open_camera(index: int, name: str):
    """The camera at `index`, opened. Refuses a phone (see `phone_camera_indices`)."""
    import cv2

    phones = phone_camera_indices()
    if index in phones:
        raise HardwareError(
            f"the {name} camera is set to index {index}, which is the phone ({phones[index]}), not a camera on "
            f"the robot. Run `rocky cameras` to see the indices and fix {HARDWARE_FILE.name}."
        )
    return cv2.VideoCapture(index)


def _upright(frame: np.ndarray, degrees: int) -> np.ndarray:
    """The frame turned `degrees` clockwise (0, 90, 180 or 270)."""
    return np.ascontiguousarray(np.rot90(frame, -degrees // 90)) if degrees else frame


def stale_feeds(cameras, max_age_s: float = FEED_MAX_AGE_S) -> list[str]:
    """The named cameras whose live feed file is missing or older than `max_age_s`."""
    out, now = [], time.time()
    for name in cameras:
        try:
            if now - feed_path(name).stat().st_mtime > max_age_s:
                out.append(name)
        except OSError:
            out.append(name)
    return out


def grab_frame(
    camera: str = "wrist", width: int = 640, height: int = 480, camera_index: int | None = None,
    rotation: int | None = None,
) -> np.ndarray:
    """One RGB frame from the named camera. Does not touch the motor bus, so it works during teleop.

    The frame comes out upright (see `Hardware.camera_rotation`; the live feed is already
    upright). A camera mounted on its side gives a tall picture, which comes out `height`
    wide and `width` tall instead of being cropped to a wide one.

    Uses the camera's live feed file when `rocky camera-feed` is running (a program without
    macOS camera permission can still read that file); otherwise opens the camera itself, at
    `camera_index` or the index `data/hardware.json` gives the name.
    """
    import cv2

    frame = _feed_frame(camera)
    if frame is None:
        if camera_index is None:
            hardware = Hardware.load()
            known = hardware.camera_map()
            if camera not in known and camera in hardware.camera_names():
                raise HardwareError(
                    f"the {camera} camera is not plugged in where {HARDWARE_FILE.name} expects it "
                    f"({hardware.cameras[camera]}). Run `rocky cameras` to see what is plugged in."
                )
            if camera not in known:
                raise HardwareError(
                    f"no camera named {camera!r} in {HARDWARE_FILE.name} (it has: {', '.join(known) or 'none'})"
                )
            camera_index = known[camera]
        cap = _open_camera(camera_index, camera)
        try:
            ok = False
            for _ in range(5):  # the first frames after opening are dark while exposure settles
                ok, frame = cap.read()
            if not ok or frame is None:
                raise HardwareError(
                    f"the {camera} camera (index {camera_index}) gave no frame and no live feed is running. If this "
                    "program has no macOS camera permission, run `uv run rocky camera-feed` in a terminal that does."
                )
        finally:
            cap.release()
        if rotation is None:
            rotation = Hardware.load().rotation(camera) if HARDWARE_FILE.is_file() else 0
        frame = _upright(frame, rotation)
    if frame.shape[0] > frame.shape[1]:
        width, height = height, width
    return cv2.cvtColor(cv2.resize(_crop_to_aspect(frame, width / height), (width, height)), cv2.COLOR_BGR2RGB)


def _feed_frame(camera: str = "wrist") -> np.ndarray | None:
    """The newest frame from the camera's live feed (BGR), or None if no feed has written one recently."""
    import cv2

    path = feed_path(camera)
    try:
        if time.time() - path.stat().st_mtime > FEED_MAX_AGE_S:
            return None
    except OSError:
        return None
    return cv2.imread(str(path))


def serve_camera(
    hz: float = 5.0, seconds: float | None = None, capture=None, sleep=time.sleep, captures: dict | None = None,
    rotations: dict[str, int] | None = None, drop_after: int = 15,
) -> dict:
    """Keep every configured camera open and rewrite its feed file `hz` times a second, until Ctrl-C.

    Run by the person at the desk, from a terminal that has camera permission. Frames are
    written to a temporary file and renamed, so a reader never sees half a picture. A camera
    turned in `Hardware.camera_rotation` (or `rotations`, by name) is published upright. A camera
    that gives no frame `drop_after` times in a row (a camera can take a few seconds to start, or
    miss a frame) has its file removed (the web stream then shows "no signal") and the others
    carry on; when none is left, this raises.
    """
    import cv2

    if captures is None:
        if capture is not None:
            captures = {"wrist": capture}
        else:
            hardware = Hardware.load()
            names = hardware.camera_map()
            if not names:
                raise HardwareError(f"no camera in {HARDWARE_FILE.name} is plugged in (it names: "
                                    f"{', '.join(hardware.camera_names()) or 'none'})")
            for name in set(hardware.camera_names()) - set(names):
                print(f"the {name} camera is not plugged in; publishing the others", file=sys.stderr)
            if rotations is None:
                rotations = {name: hardware.rotation(name) for name in names}
            captures = {name: _open_camera(index, name) for name, index in names.items()}
    FEED_DIR.mkdir(parents=True, exist_ok=True)
    live = dict(captures)
    start, frames = time.time(), {name: 0 for name in captures}
    misses = {name: 0 for name in captures}
    try:
        while seconds is None or time.time() - start < seconds:
            for name, cap in list(live.items()):
                ok, frame = cap.read()
                path = feed_path(name)
                if not ok or frame is None:
                    misses[name] += 1
                    if misses[name] >= drop_after:
                        del live[name]
                        path.unlink(missing_ok=True)
                        opened = getattr(cap, "isOpened", lambda: True)()
                        print(
                            f"the {name} camera gave no frame {drop_after} times in a row "
                            f"({'it opened' if opened else 'it did not open'}, {frames[name]} frames before); "
                            "dropping it", file=sys.stderr,
                        )
                    continue
                misses[name] = 0
                tmp = path.with_name(f"{path.stem}_tmp.jpg")
                cv2.imwrite(str(tmp), _upright(frame, (rotations or {}).get(name, 0)))
                tmp.replace(path)
                frames[name] += 1
            if not live:
                raise HardwareError("the camera gave no frame (unplugged, or no macOS camera permission here)")
            sleep(1.0 / hz)
    except KeyboardInterrupt:
        pass
    finally:
        for name, cap in captures.items():
            cap.release()
            feed_path(name).unlink(missing_ok=True)  # a stale picture must not pass for the present
    out = dict(seconds=round(time.time() - start, 1))
    out["frames"] = frames["wrist"] if list(frames) == ["wrist"] else frames
    return out


def _crop_to_aspect(frame: np.ndarray, aspect: float) -> np.ndarray:
    """Centre crop to width/height = aspect, so resizing does not stretch the picture."""
    h, w = frame.shape[:2]
    if w / h > aspect:
        keep = round(h * aspect)
        x0 = (w - keep) // 2
        return frame[:, x0:x0 + keep]
    keep = round(w / aspect)
    y0 = (h - keep) // 2
    return frame[y0:y0 + keep]


def cut_torque(port: str | None = None) -> None:
    """Torque off on the follower. Needs no calibration, so `rocky stop` works in any state."""
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, n in enumerate(ALL_JOINTS)}
    bus = SerialMotorsBus(port=port or Hardware.load().follower_port, motors=motors)
    bus.connect(handshake=False)
    bus.disconnect(disable_torque=True)  # retries, and closes the port even if a motor is silent


def _gripper_range_and_limits():
    """Joint limits and kinematics from the same MuJoCo model the sim backend uses."""
    from rocky.sim.ik import Kinematics
    from rocky.sim.scene import SceneSpec, build_scene, joint_limits

    model = build_scene(SceneSpec())
    low, high = joint_limits(model, ALL_JOINTS)
    return low, high, Kinematics(model)


class LeaderArm:
    """The hand-moved arm. Its positions are read; the only write is torque off, so it stays limp."""

    def __init__(self, port: str | None = None, bus=None, gripper_range: tuple[float, float] | None = None):
        if gripper_range is None:
            low, high, _ = _gripper_range_and_limits()
            gripper_range = (low[-1], high[-1])
        self.gripper_range = gripper_range
        self.bus = bus if bus is not None else _open_bus(port or Hardware.load().leader_port, "leader")
        self.bus.disable_torque(num_retry=2)

    def joints(self) -> np.ndarray:
        return to_radians(self.bus.sync_read("Present_Position", num_retry=2), self.gripper_range)

    def close(self) -> None:
        self.bus.disconnect(disable_torque=True)


class RealBackend:
    """The follower arm. Same surface as `SimBackend` for sensing, `command`, and `stop`."""

    camera_sees_objects = True  # object positions come from the overhead camera, so the arm can be in the way

    name = "real"

    def __init__(self, port: str | None = None, bus=None, control_dt: float = 1.0 / CONTROL_HZ,
                 max_joint_speed: float | None = None, camera_index: int | None = None,
                 base_height_m: float | None = None, paced: bool | None = None, clock=time.perf_counter, sleep=time.sleep):
        from rocky.io.backends import START_SPEED_CAP, WORKSPACE_HIGH, WORKSPACE_LOW

        hardware = None if (bus is not None or port is not None) else Hardware.load()
        # The shim's speed cap is "this much per command", so commands must be one control period apart.
        # A skill's loop does not wait by itself (in sim each command steps the physics), so `command` does.
        self.paced = (bus is None) if paced is None else paced
        self._clock, self._sleep, self._last_command_at, self._last_command_wall = clock, sleep, None, None
        low, high, self.kin = _gripper_range_and_limits()
        self.gripper_range = (low[-1], high[-1])
        self.control_dt = control_dt
        if hardware is not None and camera_index is None:
            self.cameras = hardware.camera_map()
        else:
            self.cameras = {} if camera_index is None else {"wrist": camera_index}
        self.port_for_stop = None if bus is not None else (port or hardware.follower_port)
        self.bus = bus if bus is not None else _open_bus(port or hardware.follower_port, "follower")
        # measured joint angle = reading + offset; only the arm described by data/hardware.json has measured offsets
        self.offsets = joint_offsets() if hardware is not None else np.zeros(len(ALL_JOINTS))
        self.armed, self.bus_retries = False, 0
        if base_height_m is None:
            base_height_m = hardware.base_height_m if hardware else 0.0
        if not 0.0 <= base_height_m <= 0.5:
            raise HardwareError(f"base_height_m must be between 0 and 0.5 m, got {base_height_m}")
        self.table_z = -float(base_height_m)  # the work surface's height in the base frame
        floor = WORKSPACE_LOW - np.array([0.0, 0.0, base_height_m])
        self.shim = SafetyShim(
            SafetyLimits(low, high, floor, WORKSPACE_HIGH,
                         max_joint_speed=START_SPEED_CAP if max_joint_speed is None else max_joint_speed),
            dt=control_dt, fk=self.kin.fk,
        )
        self.shim.on_stop(self._torque_off)
        self.shim.reset(measured=self.joints())
        # Objects on the table, followed in the overhead camera (rocky.perception.tracker). They come from
        # `scan` and are kept in SCENE_FILE, so one CLI call can find them and the next one push them.
        self.objects, self._eyes, self._seen_frame_at = [], None, 0.0
        # On the configured rig the arm moves only while every camera feed is live (checked as it moves).
        self.watch_feeds = hardware.camera_names() if hardware is not None else []
        self._commands = 0
        self._joint_log = deque(maxlen=120)  # (time, joints) at each command, to draw the arm as it was in a frame
        self._last_q = None
        if hardware is not None and SCENE_FILE.is_file():
            from rocky.perception.tracker import Tracked

            self.objects = [Tracked.from_dict(d) for d in json.loads(SCENE_FILE.read_text())["objects"]]

    # ---- sensing ---------------------------------------------------------------
    def joints(self) -> np.ndarray:
        """Joint angles. A read the bus does not answer is tried again for up to about half a second (the
        servos hold their last goal meanwhile); `bus_retries` counts how often that was needed."""
        for attempt in range(BUS_READ_TRIES):
            try:
                raw = self.bus.sync_read("Present_Position", num_retry=2)
                break
            except ConnectionError:
                if attempt == BUS_READ_TRIES - 1:
                    raise
                self.bus_retries += 1
                self._sleep(0.05)
        return to_radians(raw, self.gripper_range) + self.offsets

    def ee_pos(self) -> np.ndarray:
        return self.kin.fk(self.joints())

    def look(self, camera: str = "wrist", width: int = 640, height: int = 480) -> np.ndarray:
        """One RGB frame from a named camera (wrist, or any other in data/hardware.json `cameras`)."""
        return grab_frame(camera, width, height, self.cameras.get(camera))

    def joint_velocities(self) -> np.ndarray:
        """Joint speeds as a skill's clock sees them: the change since the last command, over one control period."""
        q = self.joints()
        return np.zeros_like(q) if self._last_q is None else (q - self._last_q) / self.control_dt

    # ---- objects on the table ---------------------------------------------------
    def _camera(self):
        if self._eyes is None:
            from rocky.perception.tracker import ArmOutline, OverheadCamera

            self._eyes = (OverheadCamera.load(), ArmOutline(self.kin))
        return self._eyes

    def _overhead(self, newer_than: float = 0.0, wait_s: float = 1.5):
        """(frame, the arm's outline in it, the frame's time). Waits for a frame written after `newer_than`."""
        import cv2

        path, deadline = feed_path("overhead"), time.time() + wait_s
        while True:
            try:
                at = path.stat().st_mtime
            except OSError:
                at = 0.0
            if at > newer_than and time.time() - at <= FEED_MAX_AGE_S:
                frame = cv2.imread(str(path))
                if frame is not None:
                    break
            if time.time() > deadline:
                raise HardwareError("no fresh overhead camera frame; is `rocky camera-feed` running?")
            self._sleep(0.02)
        cam, outline = self._camera()
        # the frame was taken a little before it was written; draw the arm as it was then
        then = at - FRAME_LATENCY_S
        q = min(self._joint_log, key=lambda e: abs(e[0] - then))[1] if self._joint_log else self.joints()
        return frame, outline.mask(cam, q, frame.shape), at

    def scan(self, client=None) -> dict:
        """Look for objects on the table and start following them. With a Gemini client they get names,
        shapes and height guesses; without one they are boxes called object_1, ... Replaces what was known."""
        from rocky.perception import tracker

        frame, arm, at = self._overhead()
        side = _feed_frame("side") if client is not None else None  # a side camera, when there is one, shows heights
        self.objects, notes = tracker.scan(frame, self._camera()[0], client, arm, when=at, side_bgr=side)
        self._seen_frame_at = at
        self._save_scene()
        return dict(objects=[o.to_dict() for o in self.objects], notes=notes)

    def _save_scene(self) -> None:
        SCENE_FILE.parent.mkdir(parents=True, exist_ok=True)
        SCENE_FILE.write_text(json.dumps(dict(objects=[o.to_dict() for o in self.objects]), indent=1))

    def _see(self) -> None:
        """Bring every object's position up to date from a frame taken after the last command."""
        from rocky.perception import tracker

        frame, arm, at = self._overhead(newer_than=max(self._last_command_wall or 0.0, self._seen_frame_at - 1e-6))
        if at > self._seen_frame_at:
            tracker.update(self.objects, frame, self._camera()[0], arm, when=at)
            self._seen_frame_at = at
            self._save_scene()

    def _object(self, name: str):
        for o in self.objects:
            if o.name == name:
                return o
        raise KeyError(f"no object named {name!r}; the table has {self.object_names()} (run `rocky --backend real scan`)")

    def object_names(self) -> list[str]:
        return [o.name for o in self.objects]

    def object_spec(self, name: str):
        return self._object(name).spec

    def object_quat(self, name: str) -> np.ndarray:
        """Orientation (w, x, y, z): upright, turned by the yaw the camera sees."""
        yaw = self._object(name).yaw
        return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])

    def camera_calibration(self, camera: str = "overhead", width: int = 640, height: int = 480):
        """(table calibration, camera position) for the overhead camera, from `rocky calibrate table`.
        The camera's position is not measured, so tall objects get no sideways-view correction."""
        from rocky.perception.calibration import CameraTableCalibration

        if camera != "overhead":
            raise HardwareError(f"only the overhead camera is calibrated against the table, not {camera!r}")
        try:
            position = self._camera()[0].xyz  # z up from the table
        except FileNotFoundError:
            position = None
        return CameraTableCalibration.load().for_view(width, height), position

    def locate(self, name: str) -> np.ndarray:
        """Object centre in the robot base frame, from the overhead camera. While the arm hides most of an
        object its last known position is returned."""
        obj = self._object(name)
        self._see()
        return np.array([obj.spec.pos[0], obj.spec.pos[1], self.table_z + obj.spec.half_height])

    def top_sight(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(the overhead camera, the table point it sees the centre of the object's top at), base frame.
        Wherever along the line between them the top is, that is where it is: the line does not depend on the
        object's height, which is what `measure_height` is after."""
        obj, cam = self._object(name), self._camera()[0]
        k = cam.height / (cam.height - 2 * obj.spec.half_height)
        seen = np.asarray(obj.outline[0]) if obj.top_only and obj.outline is not None else cam.foot + (obj.xy - cam.foot) * k
        return np.array([cam.foot[0], cam.foot[1], self.table_z + cam.height]), np.array([seen[0], seen[1], self.table_z])

    def set_height(self, name: str, height_m: float) -> None:
        """A measured height for an object: it is stood where its outline puts something that tall."""
        from rocky.perception import tracker

        tracker.resize(self._object(name), self._camera()[0], float(height_m))
        self._save_scene()

    def seen_clearly(self, name: str) -> bool:
        """Whether the object's position comes from a clean view in the latest frame, not from a part-hidden fit
        or from where it last was."""
        obj = self._object(name)
        self._see()
        return not obj.hidden and obj.seen_at >= self._seen_frame_at - 1e-6

    # ---- acting ------------------------------------------------------------------
    def arm(self) -> None:
        """Turn torque on, holding the arm where it is. Nothing moves until `command`."""
        if self.shim.stopped:
            raise HardwareError("the stop is latched; build a new backend to clear it")
        bus = self.bus
        bus.disable_torque(num_retry=2)
        bus.configure_motors()
        for motor in bus.motors:
            bus.set_operating_mode("position", motor)
            bus.write("P_Coefficient", motor, 16)  # LeRobot's SO-101 follower gains
            bus.write("I_Coefficient", motor, 0)
            bus.write("D_Coefficient", motor, 32)
        bus.write("Max_Torque_Limit", "gripper", 500)  # half torque and current, so a
        bus.write("Protection_Current", "gripper", 250)  # blocked gripper does not burn out
        bus.write("Overload_Torque", "gripper", 25)
        # A stale goal would make the arm jump the moment torque comes on.
        present = bus.sync_read("Present_Position", normalize=False, num_retry=2)
        for motor, raw in present.items():
            bus.write("Goal_Position", motor, raw, normalize=False, num_retry=3)  # the bus sometimes misses one
        self.shim.reset(measured=self.joints())
        bus.enable_torque(num_retry=2)
        self.armed = True

    def command(self, target) -> np.ndarray:
        """Send one joint target through the shim. The only place a goal position is written."""
        if not self.armed and not self.shim.stopped:
            raise HardwareError("the follower is not armed; call arm() first")
        if self.paced and self._last_command_at is not None:
            self._sleep(max(0.0, self.control_dt - (self._clock() - self._last_command_at)))
        self._last_command_at = self._clock()
        self._commands += 1
        if self.watch_feeds and self._commands % FEED_CHECK_EVERY == 0:
            stale = stale_feeds(self.watch_feeds)
            if stale:  # the arm may only move while every camera can see it
                self.shim.stop()
                raise HardwareError(f"camera feed went stale during motion ({', '.join(stale)}); torque is off")
        q = self.joints()
        self._last_q, self._last_command_wall = q, time.time()
        self._joint_log.append((self._last_command_wall, q))
        cmd = self.shim.filter(target, q)
        if not self.shim.stopped:
            self.bus.sync_write("Goal_Position", from_radians(cmd - self.offsets, self.gripper_range))
        return cmd

    @contextmanager
    def slow_motion(self, step_rad: float, raise_floor_m: float = 0.0):
        """For a learned skill: make one command move a joint by at most `step_rad`, the step it trained with.

        The speed cap is untouched; the control period grows to step / speed cap, so the skill plays in slow
        motion. The workspace floor is raised by `raise_floor_m` meanwhile (the arm hangs below its commands,
        and a policy that rides the floor would touch the table). Both go back when the block ends."""
        speed = float(np.max(np.broadcast_to(self.shim.limits.max_joint_speed, (self.shim.limits.n_joints,))[:5]))
        before = self.control_dt, self.shim.dt, float(self.shim.limits.workspace_low[2])
        self.control_dt = self.shim.dt = max(step_rad / speed, before[0])
        self.shim.limits.workspace_low[2] = before[2] + max(0.0, raise_floor_m)
        try:
            yield
        finally:
            self.control_dt, self.shim.dt = before[:2]
            self.shim.limits.workspace_low[2] = before[2]

    def stop(self) -> None:
        self.shim.stop()

    def _torque_off(self) -> None:
        self.armed = False
        self.bus.disable_torque(num_retry=5)

    def close(self) -> None:
        self.armed = False
        try:
            self.bus.disconnect(disable_torque=True)
        except ConnectionError:
            # This connection has gone quiet (it has happened mid-run). The arm must not be left holding,
            # so torque is cut over a new connection; if that fails too, the error says so.
            if self.port_for_stop is None:
                raise
            cut_torque(self.port_for_stop)


def snapshot_cameras(out_dir: Path, indices=range(4)) -> dict:
    """Save one frame from each camera index that opens, to tell which one is on the follower.
    A phone offered as a Continuity Camera is listed under "skipped" and never opened."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    phones = phone_camera_indices()
    listed = system_cameras()
    found = {}
    for i in indices:
        path = out_dir / f"camera{i}.jpg"
        if i in phones:
            path.unlink(missing_ok=True)  # an old picture must not pass for this run's
            continue
        cap = cv2.VideoCapture(i)
        try:
            ok, frame = False, None
            if cap.isOpened():
                for _ in range(8):
                    ok, frame = cap.read()
            if ok and frame is not None:
                cv2.imwrite(str(path), frame)
                found[str(i)] = dict(file=str(path), size=[int(frame.shape[1]), int(frame.shape[0])])
                if i < len(listed):
                    found[str(i)].update(name=listed[i].get("_name"), id=listed[i].get("spcamera_unique-id"))
        finally:
            cap.release()
    if not found:
        raise HardwareError("no camera gave a frame; macOS has not granted this program camera access")
    skipped = {str(i): name for i, name in phones.items() if i in indices}
    if skipped:
        found["skipped"] = skipped
    return found
