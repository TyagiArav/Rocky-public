from datetime import datetime

import mujoco
import numpy as np
import pytest

from rocky.brain.command import declarations, run_command
from rocky.brain.gemini import GeminiClient
from rocky.io.backends import SimBackend
from rocky.perception.calibration import TableCalibration, project, sim_calibration
from rocky.perception.pointing import measure, parse_points, random_scene
from rocky.tools.api import Rocky


def test_homography_recovers_a_known_mapping():
    true = np.array([[0.001, 0.0002, -0.1], [-0.0001, 0.0012, -0.3], [0.0001, 0.00005, 1.0]])
    px = np.array([[50, 60], [600, 40], [580, 430], [70, 400], [320, 240]], dtype=float)
    table = np.array([(true @ [u, v, 1])[:2] / (true @ [u, v, 1])[2] for u, v in px])
    cal = TableCalibration.from_points(px, table)
    np.testing.assert_allclose(cal.pixel_to_table([200, 300]), (true @ [200, 300, 1])[:2] / (true @ [200, 300, 1])[2], atol=1e-9)
    np.testing.assert_allclose(cal.table_to_pixel(cal.pixel_to_table([123, 321])), [123, 321], atol=1e-6)
    with pytest.raises(ValueError):
        TableCalibration.from_points(px[:3], table[:3])


def test_sim_calibration_matches_the_camera_and_gemini_point_scale():
    robot = SimBackend()
    cal = sim_calibration(robot.model, robot.data)
    for xy in ([0.2, 0.1], [0.33, -0.15], [0.12, 0.0]):
        uv = project(robot.model, robot.data, "overhead", [*xy, 0.0], 640, 480)
        np.testing.assert_allclose(cal.pixel_to_table(uv), xy, atol=1e-6)
        np.testing.assert_allclose(cal.gemini_point_to_table([uv[1] / 480 * 1000, uv[0] / 640 * 1000], 640, 480), xy, atol=1e-6)


def test_projection_agrees_with_the_renderer():
    robot = SimBackend()  # default red block
    robot.data.qpos[robot.qadr[:5]] = [1.6, -1.6, 1.5, 1.0, 0.0]
    mujoco.mj_forward(robot.model, robot.data)
    frame = robot.look("overhead").astype(int)
    red = (frame[..., 0] > 120) & (frame[..., 1] < 90) & (frame[..., 2] < 90)
    v, u = np.nonzero(red)
    top = robot.locate("block") + [0, 0, robot.object_spec("block").half_height]
    np.testing.assert_allclose([u.mean(), v.mean()], project(robot.model, robot.data, "overhead", top, 640, 480), atol=3)


def test_parse_points_keeps_only_valid_points():
    text = 'Here:\n```json\n[{"point": [376, 508], "label": "red block"}, {"point": [1200, 5], "label": "x"},\n {"point": "no", "label": "y"}, {"label": "z"}, {"point": [10, 20], "label": "blue ball"}]\n```'
    assert parse_points(text) == [{"point": [376.0, 508.0], "label": "red block"}, {"point": [10.0, 20.0], "label": "blue ball"}]
    assert parse_points("I cannot see anything") == [] and parse_points("[not json]") == []


class Fake:
    def __init__(self, fn):
        self.fn, self.seen = fn, []

    def __call__(self, model, system, prompt, media, options):
        self.seen.append(dict(model=model, prompt=prompt, media=len(media), options=options))
        return {**dict(input_tokens=500, output_tokens=50, function_calls=[], text=""), **self.fn(prompt, media)}


def client(tmp_path, fn):
    t = Fake(fn)
    return GeminiClient({"spatial": "er", "dispatch": "er"}, {"er": {"input": 1.0, "output": 5.0}}, 5.0, tmp_path, "auto",
                        transport=t, clock=lambda: datetime(2026, 11, 11, 12)), t


def test_measure_reports_error_against_ground_truth(tmp_path):
    """A fake model that points 20 px right of each object's true top-centre gives a known table error."""
    rng = np.random.default_rng(0)
    scenes = [random_scene(rng) for _ in range(2)]
    state = {"i": 0}

    def fake(prompt, media):
        spec, labels = scenes[state["i"]]
        state["i"] += 1
        robot = SimBackend(spec)
        pts = []
        for o in spec.objects:
            u, v = project(robot.model, robot.data, "overhead", [o.pos[0], o.pos[1], 2 * o.half_height], 640, 480)
            pts.append({"point": [v / 480 * 1000, (u + 20) / 640 * 1000], "label": labels[o.name]})
        import json

        return dict(text=json.dumps(pts))

    c, t = client(tmp_path, fake)
    out = measure(c, n_scenes=2, seed=0)
    assert out["missed"] == 0 and out["objects"] == sum(len(s.objects) for s, _ in scenes)
    assert all(m["media"] == 1 for m in t.seen)
    # 20 px at this camera is about 2 cm on the table; height correction removes the parallax part only
    assert 1.5 < out["error_height_corrected"]["mean_cm"] < 2.5


def one_call_at_a_time(script):
    """Fake model in the style of Robotics-ER: one function call per reply, then a closing sentence."""
    state = {"i": 0}

    def fn(prompt, media):
        i = state["i"]
        state["i"] += 1
        if i < len(script):
            return dict(function_calls=[script[i]], model_content={"role": "model", "parts": [{"function_call": script[i]}]})
        return dict(text="Done.")

    return fn


def test_command_loop_runs_gemini_skill_calls_through_the_tool_layer(tmp_path):
    rocky = Rocky(SimBackend())
    c, t = client(tmp_path, one_call_at_a_time([{"name": "push", "args": {"object": "block"}}]))
    out = run_command("push the block to the target", rocky, c)
    assert out["success"] and out["calls"] == [{"name": "push", "args": {"object": "block"}}]
    assert out["turns"] == 2 and out["say"] == "Done."
    assert np.linalg.norm(rocky.robot.locate("block")[:2] - rocky.robot.locate("target")[:2]) <= 0.02
    seen = t.seen[0]
    assert seen["media"] == 1 and "User request: push the block to the target" in seen["prompt"] and "- block:" in seen["prompt"]
    assert {d["name"] for d in seen["options"]["tools"]} == {"reach", "touch", "push"}
    assert seen["options"]["tools"][1]["parameters"]["properties"]["object"]["enum"] == ["block"]


def test_command_loop_chains_calls_across_turns_and_reports_results_back(tmp_path):
    rocky = Rocky(SimBackend())
    script = [{"name": "push", "args": {"object": "block"}}, {"name": "touch", "args": {"object": "block"}},
              {"name": "reach", "args": {"xyz": [0.2, -0.1, 0.12]}}]
    c, t = client(tmp_path, one_call_at_a_time(script))
    out = run_command("push the block, touch it, then move away", rocky, c)
    assert out["success"] and [r["call"]["name"] for r in out["results"]] == ["push", "touch", "reach"]
    assert out["turns"] == 4 and len(t.seen) == 4
    assert t.seen[0]["options"].get("turns") is None
    last = t.seen[3]["options"]["turns"]
    assert [x["responses"][0]["name"] for x in last] == ["push", "touch", "reach"]
    first_response = last[0]["responses"][0]["response"]
    assert first_response["success"] and "block" in first_response["objects_now"]  # the model sees the outcome
    np.testing.assert_allclose(rocky.robot.ee_pos(), [0.2, -0.1, 0.12], atol=0.01)


def test_command_loop_stops_a_model_that_never_finishes(tmp_path):
    rocky = Rocky(SimBackend())
    forever = one_call_at_a_time([{"name": "touch", "args": {"object": "block"}}] * 50)
    c, t = client(tmp_path, forever)
    out = run_command("keep touching the block", rocky, c)
    assert len(out["results"]) == 6 and not out["success"] and len(t.seen) == 6


def test_a_failed_skill_ends_the_exchange(tmp_path):
    rocky = Rocky(SimBackend())
    script = [{"name": "touch", "args": {"object": "block"}}, {"name": "reach", "args": {"xyz": [0.2, 0, 9]}},
              {"name": "push", "args": {"object": "block"}}]
    c, t = client(tmp_path, one_call_at_a_time(script))
    out = run_command("touch, fly, push", rocky, c)
    assert not out["success"] and [r["result"]["success"] for r in out["results"]] == [True, False]
    assert len(t.seen) == 2  # never asked for a third call


@pytest.mark.parametrize("calls", [
    [{"name": "reach", "args": {"xyz": [0.2, 0.0, 5.0]}}, {"name": "push", "args": {"object": "block"}}],  # outside the box
    [{"name": "set_joint", "args": {"joint": 0, "value": 9}}],  # not a skill
    [{"name": "touch", "args": {"object": "teapot"}}],  # not on the table
])
def test_command_loop_refuses_bad_calls_and_stops(tmp_path, calls):
    rocky = Rocky(SimBackend())
    before = rocky.robot.joints()
    c, _ = client(tmp_path, lambda p, m: dict(function_calls=calls))
    out = run_command("do something odd", rocky, c)
    assert not out["success"] and len(out["results"]) == 1  # stopped at the first failure
    np.testing.assert_array_equal(rocky.robot.joints(), before)


def test_no_calls_means_nothing_runs(tmp_path):
    rocky = Rocky(SimBackend())
    c, _ = client(tmp_path, lambda p, m: dict(text="There is no banana on the table."))
    out = run_command("eat the banana", rocky, c)
    assert not out["success"] and out["calls"] == [] and "banana" in out["say"]
    assert declarations(["a"])[2]["parameters"]["required"] == ["object"]
