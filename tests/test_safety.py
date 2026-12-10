import ast
import pathlib

import numpy as np
import pytest

from rocky.io.safety import SafetyLimits, SafetyShim, WorkspaceViolation

LOW = np.array([-1.0, -1.0, -1.0])
HIGH = np.array([1.0, 1.0, 1.0])


def limits(**kw):
    base = dict(
        joint_low=LOW,
        joint_high=HIGH,
        workspace_low=[0.0, -0.2, 0.0],
        workspace_high=[0.4, 0.2, 0.3],
        max_joint_speed=1.0,
        max_lead=10.0,
    )
    base.update(kw)
    return SafetyLimits(**base)


def shim(fk=None, dt=0.1, **kw):
    return SafetyShim(limits(**kw), dt=dt, fk=fk)


def fk_line(q):
    """Toy FK: joint 0 slides the end effector along x, joint 1 along z."""
    return np.array([0.2 + q[0], 0.0, 0.1 + q[1]])


# ---- construction ------------------------------------------------------------
@pytest.mark.parametrize(
    "kw",
    [
        dict(joint_low=[1.0, 0, 0], joint_high=[0.0, 1, 1]),
        dict(joint_low=[0.0, 0], joint_high=[1.0, 1, 1]),
        dict(workspace_low=[0, 0], workspace_high=[1, 1, 1]),
        dict(workspace_low=[1, 0, 0], workspace_high=[0, 1, 1]),
        dict(max_joint_speed=0.0),
        dict(max_joint_speed=[1.0, -1.0, 1.0]),
        dict(max_lead=0.0),
    ],
)
def test_bad_limits_rejected(kw):
    with pytest.raises(ValueError):
        limits(**kw)


def test_bad_dt_rejected():
    with pytest.raises(ValueError):
        SafetyShim(limits(), dt=0.0)


# ---- joint limits --------------------------------------------------------------
def test_target_inside_limits_passes_unchanged():
    s = shim()
    out = s.filter([0.05, -0.05, 0.0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out, [0.05, -0.05, 0.0])
    assert not s.last_report.modified


def test_clamps_to_joint_limits():
    s = shim(max_joint_speed=1000.0)
    out = s.filter([5.0, -5.0, 0.3], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out, [1.0, -1.0, 0.3])
    assert s.last_report.clamped_limits


def test_output_never_leaves_limits_under_random_targets():
    rng = np.random.default_rng(0)
    s = shim()
    q = np.zeros(3)
    for _ in range(2000):
        q = s.filter(rng.uniform(-50, 50, 3), q + rng.normal(0, 0.01, 3))
        assert np.all(q >= LOW) and np.all(q <= HIGH)


def test_measured_outside_limits_is_pulled_back_in():
    s = shim(max_joint_speed=1000.0)
    out = s.filter([1.5, 0.0, 0.0], [1.2, 0.0, 0.0])
    assert out[0] == 1.0


# ---- speed cap -----------------------------------------------------------------
def test_speed_cap_limits_one_step():
    s = shim(dt=0.1, max_joint_speed=1.0)
    out = s.filter([1.0, -1.0, 0.0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out, [0.1, -0.1, 0.0])
    assert s.last_report.clamped_speed


def test_speed_cap_is_per_joint():
    s = shim(dt=0.1, max_joint_speed=[1.0, 2.0, 0.5])
    np.testing.assert_allclose(s.max_step(), [0.1, 0.2, 0.05])
    out = s.filter([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out, [0.1, 0.2, 0.05])


def test_speed_cap_holds_over_many_steps():
    s = shim(dt=0.1, max_joint_speed=1.0)
    q = np.zeros(3)
    prev = q.copy()
    for _ in range(30):
        q = s.filter([1.0, 1.0, 1.0], prev)  # measured lags; command must still ramp
        assert np.all(np.abs(q - prev) <= 0.1 + 1e-12)
        prev = q
    np.testing.assert_allclose(q, [1.0, 1.0, 1.0])


def test_command_cannot_run_away_from_a_blocked_arm():
    s = shim(dt=0.1, max_joint_speed=1.0, max_lead=0.25)
    measured = np.zeros(3)  # arm is jammed and never moves
    for _ in range(50):
        out = s.filter([1.0, 0.0, 0.0], measured)
    assert out[0] == pytest.approx(0.25)


# ---- bad input ------------------------------------------------------------------
@pytest.mark.parametrize("bad", [[np.nan, 0, 0], [np.inf, 0, 0], [0, 0], [[0, 0, 0]]])
def test_invalid_target_holds_position(bad):
    s = shim()
    s.filter([0.05, 0.0, 0.0], [0.0, 0.0, 0.0])
    out = s.filter(bad, [0.05, 0.0, 0.0])
    np.testing.assert_allclose(out, [0.05, 0.0, 0.0])
    assert s.last_report.rejected
    assert s.rejections == 1


def test_invalid_measured_raises():
    with pytest.raises(ValueError):
        shim().filter([0, 0, 0], [np.nan, 0, 0])


# ---- workspace box ---------------------------------------------------------------
def test_in_workspace_and_check_ee_target():
    s = shim()
    assert s.in_workspace([0.2, 0.0, 0.1])
    assert s.in_workspace([0.4, 0.2, 0.3])  # boundary counts as inside
    assert not s.in_workspace([0.5, 0.0, 0.1])
    assert not s.in_workspace([0.2, 0.0, -0.01])
    assert not s.in_workspace([np.nan, 0.0, 0.1])
    assert not s.in_workspace([0.2, 0.0])
    np.testing.assert_allclose(s.check_ee_target([0.2, 0.0, 0.1]), [0.2, 0.0, 0.1])
    with pytest.raises(WorkspaceViolation):
        s.check_ee_target([0.2, 0.0, 0.5])
    assert s.workspace_excess([0.5, 0.0, 0.1]) == pytest.approx(0.1)


def test_joint_target_leaving_workspace_stops_at_the_wall():
    s = shim(fk=fk_line, dt=1.0)
    ok = s.filter([0.1, 0.0, 0.0], [0.0, 0.0, 0.0])  # ee x = 0.3, inside
    np.testing.assert_allclose(ok, [0.1, 0.0, 0.0])
    out = s.filter([0.5, 0.0, 0.0], ok)  # ee x = 0.7, outside: stops just inside x = 0.4
    assert s.last_report.clamped_workspace and s.last_report.rejected is None
    assert 0.39 < fk_line(out)[0] <= 0.4
    out = s.filter([0.15, 0.0, 0.0], out)  # free to move back inside
    np.testing.assert_allclose(out, [0.15, 0.0, 0.0])
    assert not s.last_report.clamped_workspace


def test_motion_along_the_wall_is_kept_when_pushing_into_it():
    """Asking for 'down and sideways' at the floor must still move sideways, not freeze."""
    s = shim(fk=fk_line, dt=0.05)
    q = np.array([0.0, -0.09, 0.0])  # ee z = 0.01, near the floor at z = 0
    for _ in range(20):
        q = s.filter(q + np.array([0.05, -0.05, 0.0]), q)
        assert s.in_workspace(fk_line(q))
    assert q[0] > 0.15  # x kept moving the whole time
    assert s.rejections == 0


def test_no_safe_command_holds():
    s = shim(fk=lambda q: np.array([np.nan, 0.0, 0.0]) if q[0] > 0.05 else fk_line(q), dt=1.0)
    out = s.filter([0.5, 0.0, 0.0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(out, [0.0, 0.0, 0.0])
    assert s.last_report.rejected and s.rejections == 1


def test_end_effector_never_leaves_workspace_under_random_targets():
    rng = np.random.default_rng(1)
    s = shim(fk=fk_line, dt=0.1)
    q = np.zeros(3)
    for _ in range(3000):
        q = s.filter(rng.uniform(-2, 2, 3), q)
        assert s.in_workspace(fk_line(q))


def test_arm_starting_outside_workspace_may_only_move_back_toward_it():
    s = shim(fk=fk_line, dt=0.1)
    start = np.array([0.5, 0.0, 0.0])  # ee x = 0.7, outside by 0.3
    worse = s.filter([0.6, 0.0, 0.0], start)
    np.testing.assert_allclose(worse, start)
    assert s.last_report.rejected
    better = s.filter([0.0, 0.0, 0.0], start)
    np.testing.assert_allclose(better, [0.4, 0.0, 0.0])
    assert s.last_report.rejected is None


# ---- stop -------------------------------------------------------------------------
def test_stop_zeroes_commands_and_latches():
    s = shim()
    s.filter([0.05, 0.0, 0.0], [0.0, 0.0, 0.0])
    s.stop()
    assert s.stopped
    for target in ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]):
        out = s.filter(target, [0.02, 0.0, 0.0])
        np.testing.assert_allclose(out, [0.02, 0.0, 0.0])  # command == measured: no motion
        assert s.last_report.rejected == "stopped"


def test_stop_fires_every_hook_even_if_one_raises():
    s = shim()
    calls = []

    def bad():
        calls.append("bad")
        raise OSError("serial port gone")

    s.on_stop(bad)
    s.on_stop(lambda: calls.append("torque_off"))
    with pytest.raises(RuntimeError):
        s.stop()
    assert calls == ["bad", "torque_off"]
    assert s.stopped


def test_reset_clears_stop_and_reseeds_from_measured():
    s = shim(dt=0.1)
    s.filter([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    s.stop()
    s.reset(measured=[0.3, 0.0, 0.0])
    assert not s.stopped
    out = s.filter([1.0, 0.0, 0.0], [0.3, 0.0, 0.0])
    np.testing.assert_allclose(out, [0.4, 0.0, 0.0])  # ramps from the new position, not the old command


# ---- rule 2 of CLAUDE.md --------------------------------------------------------------
def test_shim_imports_no_hardware_or_simulator():
    src = pathlib.Path(__file__).parents[1] / "rocky" / "io" / "safety.py"
    imported = set()
    for node in ast.walk(ast.parse(src.read_text())):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "dataclasses", "typing", "numpy"}


def test_preview_says_what_filter_would_send_and_changes_nothing():
    from rocky.io.safety import SafetyLimits, SafetyShim

    s = SafetyShim(SafetyLimits([-1, -1, -1], [1, 1, 1], [-9, -9, -9], [9, 9, 9], max_joint_speed=1.0), dt=0.1)
    s.reset(measured=[0, 0, 0])
    cmd, report = s.preview([0.5, 0.05, 0], [0, 0, 0])
    assert cmd == pytest.approx([0.1, 0.05, 0]) and report.clamped_speed
    assert s.last_command == pytest.approx([0, 0, 0]) and not s.last_report.modified and s.rejections == 0
    held, report = s.preview([np.nan, 0, 0], [0, 0, 0])
    assert report.rejected and held == pytest.approx([0, 0, 0]) and s.rejections == 0 and not s.last_report.rejected
    assert s.filter([0.5, 0.05, 0], [0, 0, 0]) == pytest.approx(cmd)  # and the real call still gives the same
