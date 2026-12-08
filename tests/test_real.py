"""The real-arm backend and the teleop loop, against a fake motor bus (no hardware)."""

import json
from pathlib import Path
import numpy as np
import pytest

from rocky.io.real import HardwareError, LeaderArm, RealBackend, from_radians, to_radians
from rocky.sim.scene import ALL_JOINTS
from rocky.tools.teleop import follow

GRIPPER = (-0.17453, 1.74533)
REST = dict(shoulder_pan=0.0, shoulder_lift=-45.0, elbow_flex=40.0, wrist_flex=70.0, wrist_roll=0.0, gripper=10.0)


class FakeBus:
    """Motors that reach their goal instantly once torque is on. Logs every call that changes a motor."""

    def __init__(self, positions=REST):
        self.motors = dict.fromkeys(ALL_JOINTS)
        self.pos = dict(positions)
        self.torque = False
        self.log = []

    def sync_read(self, name, normalize=True, num_retry=0):
        assert name == "Present_Position"
        return dict(self.pos) if normalize else {m: 2000 + i for i, m in enumerate(self.pos)}

    def sync_write(self, name, values):
        assert name == "Goal_Position"
        self.log.append(("goal", dict(values)))
        if self.torque:
            self.pos.update(values)

    def write(self, name, motor, value, normalize=True, num_retry=0):
        self.log.append((name, motor, value))

    def enable_torque(self, num_retry=0):
        self.torque = True
        self.log.append("torque_on")

    def disable_torque(self, num_retry=0):
        self.torque = False
        self.log.append("torque_off")

    def configure_motors(self):
        self.log.append("configure")

    def set_operating_mode(self, mode, motor):
        pass

    def disconnect(self, disable_torque=True):
        if disable_torque:
            self.torque = False


def goals(bus):
    return [e[1] for e in bus.log if isinstance(e, tuple) and e[0] == "goal"]


def test_units_round_trip():
    q = to_radians(REST, GRIPPER)
    assert q[1] == pytest.approx(np.deg2rad(-45.0))
    assert q[-1] == pytest.approx(GRIPPER[0] + 0.1 * (GRIPPER[1] - GRIPPER[0]))
    back = from_radians(q, GRIPPER)
    assert back == pytest.approx(REST)


def test_opening_the_follower_writes_nothing_and_command_needs_arming():
    bus = FakeBus()
    robot = RealBackend(bus=bus)
    assert bus.log == [] and not bus.torque
    with pytest.raises(HardwareError, match="not armed"):
        robot.command(robot.joints())
    assert goals(bus) == []


def test_arming_sets_goal_to_present_before_torque():
    bus = FakeBus()
    robot = RealBackend(bus=bus)
    robot.arm()
    names = [e if isinstance(e, str) else e[0] for e in bus.log]
    assert names[0] == "torque_off" and names[-1] == "torque_on"
    raw_goals = [e for e in bus.log if isinstance(e, tuple) and e[0] == "Goal_Position"]
    assert len(raw_goals) == len(ALL_JOINTS)
    assert names.index("Goal_Position") < names.index("torque_on")


def test_command_is_speed_capped_by_the_shim():
    bus = FakeBus()
    robot = RealBackend(bus=bus)
    robot.arm()
    start = robot.joints()
    target = start.copy()
    target[0] += 1.0  # a 57 degree jump on the base in one tick
    cmd = robot.command(target)
    step = robot.shim.max_step()[0]
    assert cmd[0] - start[0] == pytest.approx(step)
    assert goals(bus)[-1]["shoulder_pan"] == pytest.approx(np.rad2deg(start[0] + step))


def test_stop_cuts_torque_and_latches():
    bus = FakeBus()
    robot = RealBackend(bus=bus)
    robot.arm()
    robot.command(robot.joints())
    sent = len(goals(bus))
    robot.stop()
    assert not bus.torque
    target = robot.joints()
    target[0] += 0.5
    robot.command(target)
    assert len(goals(bus)) == sent
    with pytest.raises(HardwareError, match="latched"):
        robot.arm()


def test_follower_converges_on_the_leader():
    lead_pose = dict(REST, shoulder_pan=20.0, gripper=60.0)
    leader = LeaderArm(bus=FakeBus(lead_pose), gripper_range=GRIPPER)
    bus = FakeBus()
    robot = RealBackend(bus=bus)
    robot.arm()
    out = follow(leader, robot, on_tick=iter([True] * 39 + [False]).__next__, sleep=lambda s: None)
    assert out["ticks"] == 40 and out["ticks_limited_by_shim"] > 0
    assert robot.joints() == pytest.approx(leader.joints(), abs=1e-6)
    assert not leader.bus.torque and goals(leader.bus) == []


def test_follow_runs_the_sim_follower_too():
    from rocky.io.backends import SimBackend

    robot = SimBackend(control_dt=1 / 30)
    want = robot.joints()
    want[0] += 0.3

    class Lead:
        def joints(self):
            return want

    follow(Lead(), robot, on_tick=iter([True] * 59 + [False]).__next__, sleep=lambda s: None)
    assert abs(robot.joints()[0] - want[0]) < 0.03


def test_a_raised_base_lowers_the_workspace_floor_by_that_much():
    flat = RealBackend(bus=FakeBus())
    raised = RealBackend(bus=FakeBus(), base_height_m=0.15)
    assert raised.shim.limits.workspace_low[2] == pytest.approx(flat.shim.limits.workspace_low[2] - 0.15)
    assert np.array_equal(raised.shim.limits.workspace_low[:2], flat.shim.limits.workspace_low[:2])
    below_base = [0.2, 0.0, -0.10]
    assert raised.shim.in_workspace(below_base) and not flat.shim.in_workspace(below_base)


def test_camera_frames_are_cropped_not_stretched():
    from rocky.io.real import _crop_to_aspect

    assert _crop_to_aspect(np.zeros((720, 1280, 3)), 4 / 3).shape == (720, 960, 3)
    assert _crop_to_aspect(np.zeros((1080, 1080, 3)), 4 / 3).shape == (810, 1080, 3)
    wide = np.zeros((720, 1280, 3)); wide[:, 640] = 1  # the centre column survives the crop, centred
    assert _crop_to_aspect(wide, 4 / 3)[:, 480].all()


class FakeCapture:
    def __init__(self, frames):
        self.frames, self.released = list(frames), False

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        self.released = True


def test_camera_feed_publishes_frames_that_look_reads_and_clears_them_on_exit(tmp_path, monkeypatch):
    from rocky.io import real

    monkeypatch.setattr(real, "FEED_FILE", tmp_path / "feed.jpg")
    red = np.zeros((720, 1280, 3), np.uint8)
    red[..., 2] = 255  # BGR
    seen = []

    def look_while_serving(_):
        seen.append(real.grab_frame())

    cap = FakeCapture([red, red, red])
    with pytest.raises(real.HardwareError, match="gave no frame"):
        real.serve_camera(capture=cap, sleep=look_while_serving, drop_after=1)
    assert len(seen) == 3 and seen[0].shape == (480, 640, 3)
    assert seen[0][240, 320, 0] > 200 and seen[0][240, 320, 2] < 50  # RGB out
    assert cap.released and not real.FEED_FILE.exists()


def test_a_stale_feed_frame_is_not_used(tmp_path, monkeypatch):
    import os

    import cv2

    from rocky.io import real

    monkeypatch.setattr(real, "FEED_FILE", tmp_path / "feed.jpg")
    cv2.imwrite(str(real.FEED_FILE), np.zeros((48, 64, 3), np.uint8))
    assert real._feed_frame() is not None
    old = real.time.time() - 10
    os.utime(real.FEED_FILE, (old, old))
    assert real._feed_frame() is None


def test_camera_feed_publishes_every_camera_and_keeps_going_when_one_drops(tmp_path, monkeypatch):
    from rocky.io import real

    monkeypatch.setattr(real, "FEED_FILE", tmp_path / "feed.jpg")
    monkeypatch.setattr(real, "FEED_DIR", tmp_path)
    frame = np.zeros((48, 64, 3), np.uint8)
    seen = []

    def check(_):
        seen.append({p.name for p in tmp_path.glob("feed*.jpg")})

    caps = {"wrist": FakeCapture([frame] * 3), "overhead": FakeCapture([frame])}
    with pytest.raises(real.HardwareError):
        real.serve_camera(captures=caps, sleep=check, drop_after=1)
    assert seen[0] == {"feed.jpg", "feed_overhead.jpg"}
    assert seen[1] == {"feed.jpg"}  # the overhead camera dropped; its stale picture is gone, wrist carries on
    assert all(c.released for c in caps.values()) and not list(tmp_path.glob("feed*.jpg"))


def test_camera_map_defaults_to_the_wrist_camera():
    from rocky.io.real import Hardware

    assert Hardware("a", "b", camera_index=0).camera_map() == {"wrist": 0}
    assert Hardware("a", "b", 0, cameras={"wrist": 0, "top": 2}).camera_map() == {"wrist": 0, "top": 2}
    assert Hardware("a", "b").camera_map() == {}


def test_grab_frame_reads_the_named_cameras_feed(tmp_path, monkeypatch):
    import cv2

    from rocky.io import real

    monkeypatch.setattr(real, "FEED_FILE", tmp_path / "feed.jpg")
    blue, green = np.zeros((48, 64, 3), np.uint8), np.zeros((48, 64, 3), np.uint8)
    blue[..., 0], green[..., 1] = 255, 255  # BGR
    cv2.imwrite(str(real.feed_path("wrist")), blue)
    cv2.imwrite(str(real.feed_path("overhead")), green)
    assert real.grab_frame("wrist")[24, 32, 2] > 200  # RGB out: blue
    assert real.grab_frame("overhead")[24, 32, 1] > 200


def test_grab_frame_names_the_cameras_it_knows_when_asked_for_another(tmp_path, monkeypatch):
    from rocky.io import real

    monkeypatch.setattr(real, "FEED_FILE", tmp_path / "feed.jpg")
    monkeypatch.setattr(real.Hardware, "load", classmethod(lambda cls, path=None: cls("a", "b", camera_index=0)))
    with pytest.raises(real.HardwareError, match="no camera named 'side'.*it has: wrist"):
        real.grab_frame("side")


def _fake_camera_list(monkeypatch, real):
    """The Mac lists a built-in camera, a USB one and a phone; OpenCV's order is by unique id."""
    listing = {"SPCameraDataType": [
        {"_name": "MacBook Pro Camera", "spcamera_model-id": "MacBook Pro Camera", "spcamera_unique-id": "6C70"},
        {"_name": "USB cam", "spcamera_model-id": "UVC Camera", "spcamera_unique-id": "0x14"},
        {"_name": "Arav's Camera", "spcamera_model-id": "iPhone16,2", "spcamera_unique-id": "C638"},
    ]}
    monkeypatch.setattr(real.sys, "platform", "darwin")
    monkeypatch.setattr(real.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": json.dumps(listing)})())


def test_the_phone_is_found_by_its_place_in_unique_id_order(monkeypatch):
    from rocky.io import real

    _fake_camera_list(monkeypatch, real)
    assert real.phone_camera_indices() == {2: "Arav's Camera"}
    monkeypatch.setattr(real.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "not json"})())
    assert real.phone_camera_indices() == {}


def test_snapshot_cameras_never_opens_the_phone(tmp_path, monkeypatch):
    import cv2

    from rocky.io import real

    _fake_camera_list(monkeypatch, real)
    opened = []

    class Cap:
        def __init__(self, index):
            opened.append(index)

        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Cap)
    (tmp_path / "camera2.jpg").write_bytes(b"old")
    out = real.snapshot_cameras(tmp_path, indices=range(3))
    assert opened == [0, 1]
    assert out["skipped"] == {"2": "Arav's Camera"} and set(out) == {"0", "1", "skipped"}
    assert not (tmp_path / "camera2.jpg").exists()


def test_a_camera_set_to_the_phones_index_is_refused(tmp_path, monkeypatch):
    from rocky.io import real

    _fake_camera_list(monkeypatch, real)
    monkeypatch.setattr(real, "FEED_FILE", tmp_path / "feed.jpg")
    monkeypatch.setattr(real.Hardware, "load", classmethod(lambda cls, path=None: cls("a", "b", camera_index=2)))
    with pytest.raises(real.HardwareError, match="index 2, which is the phone"):
        real.grab_frame("wrist")
    with pytest.raises(real.HardwareError, match="index 2, which is the phone"):
        real.serve_camera(seconds=0)


def test_a_camera_on_its_side_is_published_and_read_upright(tmp_path, monkeypatch):
    import cv2

    from rocky.io import real

    monkeypatch.setattr(real, "FEED_FILE", tmp_path / "feed.jpg")
    monkeypatch.setattr(real, "FEED_DIR", tmp_path)
    raw = np.zeros((90, 160, 3), np.uint8)
    raw[:, :40] = 255  # white along the raw frame's left edge
    seen = {}

    def check(_):
        seen["file"] = cv2.imread(str(real.feed_path("side")))
        seen["look"] = real.grab_frame("side")

    with pytest.raises(real.HardwareError):
        real.serve_camera(captures={"side": FakeCapture([raw])}, rotations={"side": 90}, sleep=check, drop_after=1)
    assert seen["file"].shape == (160, 90, 3)
    assert seen["file"][20, 45, 0] > 200 and seen["file"][140, 45, 0] < 50  # turned clockwise: left edge is now the top
    assert seen["look"].shape == (640, 480, 3)  # tall, not cropped to a wide picture
    assert seen["look"][40, 240, 0] > 200 and seen["look"][600, 240, 0] < 50


def test_camera_rotation_must_be_a_quarter_turn():
    from rocky.io.real import Hardware

    hardware = Hardware("a", "b", cameras={"side": 0, "wrist": 1}, camera_rotation={"side": 270})
    assert hardware.rotation("side") == 270 and hardware.rotation("wrist") == 0
    with pytest.raises(HardwareError, match="must be 0, 90, 180 or 270"):
        Hardware("a", "b", camera_rotation={"side": 45}).rotation("side")


def test_cameras_named_by_unique_id_keep_their_names_when_another_is_unplugged(monkeypatch):
    from rocky.io import real

    _fake_camera_list(monkeypatch, real)  # index order: 0x14 (USB), 6C70 (built in), C638 (phone)
    hardware = real.Hardware("a", "b", cameras={"overhead": "0x13", "side": "0x14", "old": 3})
    assert hardware.camera_names() == ["overhead", "side", "old"]
    assert hardware.camera_map() == {"side": 0, "old": 3}  # overhead is not plugged in
    monkeypatch.setattr(real.Hardware, "load", classmethod(lambda cls, path=None: hardware))
    monkeypatch.setattr(real, "FEED_FILE", Path("/nonexistent/feed.jpg"))
    with pytest.raises(real.HardwareError, match="overhead camera is not plugged in"):
        real.grab_frame("overhead")


def test_a_camera_that_misses_a_few_frames_is_not_dropped(tmp_path, monkeypatch):
    from rocky.io import real

    monkeypatch.setattr(real, "FEED_FILE", tmp_path / "feed.jpg")
    monkeypatch.setattr(real, "FEED_DIR", tmp_path)
    frame = np.zeros((48, 64, 3), np.uint8)

    class SlowStart:
        """No frame for the first two reads, as a camera that is still starting gives."""
        def __init__(self):
            self.reads = 0

        def read(self):
            self.reads += 1
            return (self.reads > 2, frame if self.reads > 2 else None)

        def release(self):
            pass

    ticks = []
    out = real.serve_camera(captures={"side": SlowStart()}, sleep=ticks.append, seconds=0.05, drop_after=3)
    assert out["frames"]["side"] >= 1


def test_joint_offsets_shift_readings_and_are_taken_back_out_of_goals(tmp_path):
    from rocky.io import real

    assert np.allclose(real.joint_offsets(tmp_path / "none.json"), 0)
    f = tmp_path / "offsets.json"
    f.write_text('{"offsets_deg": {"shoulder_lift": -6.0, "wrist_flex": -9.0}}')
    offsets = real.joint_offsets(f)
    assert np.allclose(np.degrees(offsets), [0, -6, 0, -9, 0, 0])
    bus = FakeBus()
    robot = RealBackend(bus=bus)
    assert np.allclose(robot.offsets, 0)  # a bus handed in (tests, another arm) gets no offsets
    plain = robot.joints()
    robot.offsets = offsets
    assert np.allclose(robot.joints() - plain, offsets)
    robot.shim.reset(measured=robot.joints())
    robot.arm()
    robot.command(robot.joints())  # holding still must send the motors exactly where they already are
    assert goals(bus)[-1] == pytest.approx(REST, abs=1e-6)


def test_commands_on_the_real_arm_are_one_control_period_apart():
    now, naps = [0.0], []

    def sleep(seconds):
        naps.append(seconds)
        now[0] += seconds

    robot = RealBackend(bus=FakeBus(), paced=True, clock=lambda: now[0], sleep=sleep)
    robot.arm()
    for _ in range(3):
        robot.command(robot.joints())
        now[0] += 0.004  # the loop's own work
    assert naps == pytest.approx([robot.control_dt - 0.004] * 2)  # nothing to wait for before the first command
    assert RealBackend(bus=FakeBus()).paced is False  # a fake bus in tests is not slowed down


def test_slow_motion_keeps_the_speed_cap_and_lengthens_the_period():
    """A learned skill's step (0.05 rad) at 0.4 rad/s is one command every 0.125 s, over a raised floor."""
    robot = RealBackend(bus=FakeBus(), max_joint_speed=0.4)
    dt, floor = robot.control_dt, float(robot.shim.limits.workspace_low[2])
    speed = np.array(robot.shim.limits.max_joint_speed, dtype=float).copy()
    with robot.slow_motion(0.05, raise_floor_m=0.012):
        assert robot.control_dt == pytest.approx(0.125) and robot.shim.dt == pytest.approx(0.125)
        assert robot.shim.max_step()[0] == pytest.approx(0.05)
        assert float(robot.shim.limits.workspace_low[2]) == pytest.approx(floor + 0.012)
        assert np.array_equal(np.array(robot.shim.limits.max_joint_speed, dtype=float), speed)
    assert (robot.control_dt, robot.shim.dt, float(robot.shim.limits.workspace_low[2])) == (dt, dt, floor)
    with pytest.raises(RuntimeError):
        with robot.slow_motion(0.05, raise_floor_m=0.012):
            raise RuntimeError("skill failed")
    assert (robot.control_dt, float(robot.shim.limits.workspace_low[2])) == (dt, floor)  # put back even then
