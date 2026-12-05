import json

import numpy as np
import pytest

from rocky.io.backends import SimBackend
from rocky.learn.evaluate import load_heldout
from rocky.sim.scene import ObjectSpec, SceneSpec, build_scene
from rocky.skills import SKILLS, run_skill
from rocky.tools import cli
from rocky.tools.api import Rocky


@pytest.fixture
def robot():
    return SimBackend()


def test_scene_builder_templates_and_validation():
    spec = SceneSpec(objects=[
        ObjectSpec(name="box", shape="box", size=(0.02, 0.02, 0.02), pos=(0.2, 0.0)),
        ObjectSpec(name="can", shape="cylinder", size=(0.02, 0.03), pos=(0.25, 0.08)),
        ObjectSpec(name="ball", shape="sphere", size=(0.02,), pos=(0.25, -0.08)),
    ])
    model = build_scene(spec)
    assert {model.geom(f"{n}_geom").id for n in ("box", "can", "ball")}
    with pytest.raises(ValueError):
        ObjectSpec(shape="teapot")
    with pytest.raises(ValueError):
        ObjectSpec(shape="sphere", size=(0.02, 0.02))


def test_registry_has_the_scripted_skills():
    assert {"reach", "touch", "push"} <= set(SKILLS)


def test_reach(robot):
    r = run_skill(robot, "reach", {"xyz": [0.25, 0.1, 0.12]})
    assert r.success, r.message
    np.testing.assert_allclose(robot.ee_pos(), [0.25, 0.1, 0.12], atol=0.01)


@pytest.mark.parametrize("args", [
    {"xyz": [0.25, 0.1, 0.9]},      # above the workspace box
    {"xyz": [0.25, 0.1, -0.05]},    # under the table
    {"xyz": [0.25, 0.1]},           # malformed
    {"xyz": [0.25, 0.1, float("nan")]},
    {},                              # missing
    {"xyz": [0.25, 0.1, 0.1], "speed": 9},  # unknown argument
])
def test_bad_arguments_are_refused_without_moving(robot, args):
    before = robot.joints()
    r = run_skill(robot, "reach", args)
    assert not r.success and r.message
    np.testing.assert_array_equal(robot.joints(), before)


def test_unknown_skill_and_unknown_object(robot):
    assert not run_skill(robot, "juggle", {}).success
    assert not run_skill(robot, "touch", {"object": "teapot"}).success


def test_touch_reaches_the_object_without_knocking_it(robot):
    r = run_skill(robot, "touch", {"object": "block"})
    assert r.success, r.message
    assert r.data["object_moved_m"] < 0.01


def test_push_moves_block_to_target(robot):
    r = run_skill(robot, "push", {"object": "block"})
    assert r.success, r.message
    assert np.linalg.norm(robot.locate("block")[:2] - robot.locate("target")[:2]) <= 0.02


def test_scripted_push_solves_most_heldout_configs():
    wins = 0
    configs = load_heldout()[:10]
    for c in configs:
        scene = SceneSpec(objects=[ObjectSpec(size=tuple(c["block_half_size"]), pos=tuple(c["block_xy"]),
                                              mass=c["block_mass"], friction=c["friction"])],
                          target=tuple(c["target_xy"]))
        wins += run_skill(SimBackend(scene), "push", {"object": "block"}).success
    assert wins >= 8


def test_skill_motion_respects_the_speed_cap(robot):
    cmds = [robot.joints()]
    robot.on_step = lambda: cmds.append(robot.data.ctrl[robot.act].copy())
    run_skill(robot, "reach", {"xyz": [0.3, -0.1, 0.15]})
    steps = np.abs(np.diff(np.array(cmds), axis=0))
    assert np.all(steps <= robot.shim.max_step() + 1e-9)


def test_stop_blocks_skills_until_reset(robot):
    robot.stop()
    before = robot.joints()
    r = run_skill(robot, "reach", {"xyz": [0.25, 0.1, 0.12]})
    assert not r.success and "stopped" in r.message
    for _ in range(10):
        robot.command(np.zeros(6))
    np.testing.assert_allclose(robot.joints(), before, atol=0.02)


def test_tool_layer_calls(robot, tmp_path):
    rocky = Rocky(robot)
    assert set(rocky.joints()) == {"shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"}
    frame = rocky.look(out=tmp_path / "f.png")
    assert frame.shape == (480, 640, 3) and (tmp_path / "f.png").exists()
    assert rocky.locate("block")["x"] == pytest.approx(0.25, abs=0.01)
    assert rocky.run_skill("push", {"object": "block"})["success"]
    assert rocky.stop() == {"stopped": True} and robot.shim.stopped


def test_cli_round_trip_keeps_sim_state(tmp_path, capsys):
    state = ["--state", str(tmp_path / "state.json")]
    assert cli.main(state + ["reset"]) == 0
    assert cli.main(state + ["run-skill", "push", "--args", '{"object": "block"}']) == 0
    capsys.readouterr()
    assert cli.main(state + ["locate", "block"]) == 0
    pos = json.loads(capsys.readouterr().out)
    assert abs(pos["x"] - 0.25) < 0.02 and abs(pos["y"] - 0.1) < 0.02  # block stayed where the push left it
    assert cli.main(state + ["look", "--out", str(tmp_path / "frame.png")]) == 0
    assert cli.main(state + ["stop"]) == 0
    assert cli.main(state + ["run-skill", "reach", "--args", '{"xyz": [0.2, 0, 0.1]}']) == 2  # still stopped
    assert cli.main(state + ["reset"]) == 0
    assert cli.main(state + ["run-skill", "reach", "--args", '{"xyz": [0.2, 0, 0.1]}']) == 0


def test_cli_real_backend_without_hardware_file_is_a_clear_error(capsys, monkeypatch, tmp_path):
    from rocky.io import real

    monkeypatch.setattr(real, "HARDWARE_FILE", tmp_path / "hardware.json")
    assert cli.main(["--backend", "real", "joints"]) == 1
    assert "no hardware file" in capsys.readouterr().out
