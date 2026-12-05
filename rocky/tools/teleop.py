"""Leader-arm teleoperation: the follower copies the leader, through the safety shim.

    rocky teleop                      leader drives the simulated follower in the MuJoCo viewer
    rocky teleop --follower real      leader drives the real follower (asks before torque comes on)
    rocky calibrate leader|follower   LeRobot's by-hand calibration, saved to data/calibration/

Each tick reads the leader's joints and hands them to the follower backend's `command`,
which is the shim: joint limits, the speed cap, and the workspace box all apply, so the
follower lags or stops short when the leader asks for something outside them.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from rocky.sim.scene import ALL_JOINTS


def follow(leader, follower, seconds: float | None = None, on_tick: Callable[[], bool | None] | None = None,
           clock=time.perf_counter, sleep=time.sleep) -> dict:
    """Run the copy loop until `seconds` pass, `on_tick` returns False, or Ctrl-C.

    Returns how many ticks ran, how many the shim altered and by which limit, and per joint
    the largest gap seen between what the leader asked for and what was sent (degrees).
    """
    dt = follower.control_dt
    start = clock()
    ticks = limited = 0
    worst_gap = np.zeros(len(ALL_JOINTS))
    reasons = dict(joint_limits=0, speed_cap=0, workspace_box=0, refused=0)
    try:
        while seconds is None or clock() - start < seconds:
            tick_start = clock()
            target = leader.joints()
            cmd = follower.command(target)
            ticks += 1
            report = follower.shim.last_report
            limited += report.modified
            reasons["joint_limits"] += report.clamped_limits
            reasons["speed_cap"] += report.clamped_speed
            reasons["workspace_box"] += report.clamped_workspace
            reasons["refused"] += report.rejected is not None
            worst_gap = np.maximum(worst_gap, np.abs(cmd - target))
            if on_tick is not None and on_tick() is False:
                break
            sleep(max(0.0, dt - (clock() - tick_start)))
    except KeyboardInterrupt:
        pass
    return dict(ticks=ticks, seconds=round(clock() - start, 2), ticks_limited_by_shim=int(limited),
                ticks_by_limit={k: int(v) for k, v in reasons.items()},
                worst_gap_deg={n: round(float(np.rad2deg(g)), 1) for n, g in zip(ALL_JOINTS, worst_gap)})


def _gap_degrees(leader, follower) -> dict:
    gap = np.rad2deg(leader.joints() - follower.joints())
    return {n: round(float(g), 1) for n, g in zip(ALL_JOINTS, gap)}


def teleop_sim(seconds: float | None = None) -> dict:
    """Leader drives the simulated follower. Needs `mjpython` on macOS for the viewer window."""
    import mujoco.viewer

    from rocky.io.backends import SimBackend
    from rocky.io.real import CONTROL_HZ, LeaderArm

    follower = SimBackend(control_dt=1.0 / CONTROL_HZ)
    try:
        viewer = mujoco.viewer.launch_passive(follower.model, follower.data)
    except RuntimeError as exc:
        raise RuntimeError(f"{exc} Run it as: uv run mjpython -m rocky.tools.cli teleop") from exc
    leader = LeaderArm()
    try:
        print("Move the leader arm; the simulated follower copies it. Close the viewer or press Ctrl-C to end.")

        def tick():
            viewer.sync()
            return viewer.is_running()

        return follow(leader, follower, seconds, tick)
    finally:
        leader.close()
        viewer.close()


def teleop_real(seconds: float | None = None, confirm: Callable[[str], str] = input) -> dict:
    """Leader drives the real follower. Torque comes on only after ENTER at the desk."""
    from rocky.io.real import LeaderArm, RealBackend

    follower = RealBackend()
    leader = None
    try:
        leader = LeaderArm()
        print("Gap between the arms now, in degrees (leader minus follower):")
        print(" ", _gap_degrees(leader, follower))
        print("When torque comes on the follower closes that gap at the speed cap, so pose the leader like the\n"
              "follower first. Before ending, rest the follower: Ctrl-C cuts torque and the arm goes limp.")
        if confirm("Press ENTER to turn the follower's torque on, or type anything else to quit: ").strip():
            return dict(ticks=0, cancelled=True)
        follower.arm()
        print("Following. Ctrl-C to stop.")
        return follow(leader, follower, seconds)
    finally:
        try:
            follower.stop()  # torque off, latched
        finally:
            if leader is not None:
                leader.close()
            follower.close()


def calibrate(role: str) -> dict:
    """LeRobot's calibration for one arm: hold mid-range, then sweep every joint by hand. Torque stays off."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    from rocky.io.real import CALIBRATION_DIR, Hardware

    hardware = Hardware.load()
    if role == "follower":
        device = SO101Follower(SO101FollowerConfig(port=hardware.follower_port, id=role, calibration_dir=CALIBRATION_DIR))
    elif role == "leader":
        device = SO101Leader(SO101LeaderConfig(port=hardware.leader_port, id=role, calibration_dir=CALIBRATION_DIR))
    else:
        raise ValueError("role must be 'leader' or 'follower'")
    device.bus.connect()  # not device.connect(): that would switch the follower's torque on
    try:
        device.bus.disable_torque(num_retry=2)
        device.calibrate()
    finally:
        device.bus.disconnect(disable_torque=True)
    return dict(calibrated=role, file=str(device.calibration_fpath))
