import json

import mujoco
import numpy as np
import pytest

from rocky.io.backends import SimBackend
from rocky.perception.calibration import project, sim_calibration
from rocky.perception.pointing import random_scene
from rocky.perception.scene_spec import (compare, detections_to_spec, measure, parse_detections, scene_from_image)
from rocky.sim.scene import ObjectSpec, SceneSpec, build_scene

W, H = 640, 480


def surface_points(obj: ObjectSpec) -> np.ndarray:
    """Points covering the outline of an object resting on the table."""
    x, y = obj.pos
    a = np.linspace(0, 2 * np.pi, 73)
    if obj.shape == "box":
        hx, hy, hz = obj.size
        return np.array([[x + sx * hx, y + sy * hy, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0, 2 * hz)])
    if obj.shape == "cylinder":
        r, hh = obj.size
        return np.array([[x + r * np.cos(t), y + r * np.sin(t), z] for t in a for z in (0, 2 * hh)])
    r = obj.size[0]
    return np.array([[x + r * np.cos(t) * np.cos(e), y + r * np.sin(t) * np.cos(e), r + r * np.sin(e)]
                     for t in a for e in np.linspace(-np.pi / 2, np.pi / 2, 37)])


def oracle_reply(spec: SceneSpec, robot, height_scale: float = 1.0) -> str:
    """What a perfect detector would answer: the true silhouette box, shape and height of every object."""
    out = []
    for obj in spec.objects:
        px = np.array([project(robot.model, robot.data, "overhead", p, W, H) for p in surface_points(obj)])
        (u0, v0), (u1, v1) = px.min(axis=0), px.max(axis=0)
        out.append(dict(label=obj.name.replace("_", " "), shape=obj.shape,
                        box_2d=[v0 / H * 1000, u0 / W * 1000, v1 / H * 1000, u1 / W * 1000],
                        height_cm=200 * obj.half_height * height_scale, rgb=[int(c * 255) for c in obj.rgba[:3]]))
    return json.dumps(out)


class FakeClient:
    jobs = {"spatial": "fake-er"}

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def call(self, job, prompt, images=(), tag="", **options):
        self.calls.append(dict(job=job, prompt=prompt, n_images=len(images), tag=tag))
        return type("Reply", (), {"text": self.replies.pop(0)})()


def scene_and_camera(spec):
    robot = SimBackend(spec)
    mujoco.mj_forward(robot.model, robot.data)
    cal = sim_calibration(robot.model, robot.data, "overhead", W, H)
    return robot, cal, robot.data.cam_xpos[robot.model.camera("overhead").id].copy()


def test_parse_detections_keeps_good_entries_and_explains_the_rest():
    text = "Here you go:\n```json\n" + json.dumps([
        dict(label="red block", shape="box", box_2d=[100, 200, 300, 400], height_cm=3, rgb=[200, 10, 10]),
        dict(label="mug", shape="cup", box_2d=[1, 2, 3, 4]),
        dict(label="pen", shape="cylinder", box_2d=[300, 200, 100, 400]),
        dict(label="ball", shape="sphere", box_2d=[10, 10, 50, 50], height_cm="tall", rgb=[1, 2]),
        "junk",
    ]) + "\n```"
    good, problems = parse_detections(text)
    assert [d["label"] for d in good] == ["red block", "ball"]
    assert good[1]["height_cm"] is None and good[1]["rgb"] is None
    assert len(problems) == 3 and "cup" in problems[0] and "box_2d" in problems[1]
    assert parse_detections("I see nothing.") == ([], ["reply contained no JSON list"])
    assert parse_detections("[]") == ([], [])


@pytest.mark.parametrize("seed", range(6))
def test_perfect_detections_recover_the_scene_to_millimetres(seed):
    truth, _ = random_scene(np.random.default_rng(seed))
    robot, cal, cam = scene_and_camera(truth)
    est = scene_from_image(FakeClient([oracle_reply(truth, robot)]), b"png", cal, W, H, cam)
    assert est.ok and not est.problems
    build_scene(est.spec)
    result = compare(truth, est)
    assert result["extra_objects"] == 0 and all(r["found"] and r["shape_correct"] for r in result["rows"])
    for r in result["rows"]:
        assert r["position_error_m"] < 0.002 and r["footprint_error_m"] < 0.002 and r["height_error_m"] < 0.001


def test_tall_object_correction_matters_and_needs_the_camera_position():
    truth = SceneSpec(objects=[ObjectSpec(name="tall_box", shape="box", size=(0.02, 0.02, 0.03), pos=(0.36, 0.2))], target=None)
    robot, cal, cam = scene_and_camera(truth)
    detections, _ = parse_detections(oracle_reply(truth, robot))
    with_cam = compare(truth, detections_to_spec(detections, cal, W, H, cam))["rows"][0]
    without = compare(truth, detections_to_spec(detections, cal, W, H, None))["rows"][0]
    assert with_cam["position_error_m"] < 0.002 and without["position_error_m"] > 0.005
    assert without["footprint_error_m"] > 3 * with_cam["footprint_error_m"]


def test_unusable_objects_are_dropped_or_clipped_with_a_reason():
    truth = SceneSpec(objects=[ObjectSpec(name="block", pos=(0.25, 0.0))], target=None)
    _, cal, cam = scene_and_camera(truth)
    detections = [
        dict(label="far thing", shape="box", box_2d=[0, 0, 30, 30], height_cm=3, rgb=None),       # off the table area
        dict(label="huge slab", shape="box", box_2d=[150, 250, 650, 750], height_cm=40, rgb=None),  # too big for the sim
        dict(label="target", shape="sphere", box_2d=[480, 480, 520, 520], height_cm=None, rgb=[0, 255, 0]),
    ]
    est = detections_to_spec(detections, cal, W, H, cam)
    assert est.ok and [o.name for o in est.spec.objects] == ["huge_slab", "target_object"]
    assert max(est.spec.objects[0].size[:2]) == 0.06 and est.spec.objects[0].size[2] == 0.09  # width range; a box may stand taller
    text = " | ".join(est.problems)
    assert "far thing" in text and "off the usable table" in text and "clipped" in text and "no height estimate" in text
    build_scene(est.spec)
    assert not detections_to_spec(detections[:1], cal, W, H, cam).ok


def test_bad_reply_gives_no_spec_and_says_why():
    truth = SceneSpec(objects=[ObjectSpec()], target=None)
    _, cal, cam = scene_and_camera(truth)
    est = scene_from_image(FakeClient(["no objects here"]), b"png", cal, W, H, cam)
    assert not est.ok and "no JSON list" in est.problems[0] and est.reply_text == "no objects here"


def test_measure_counts_valid_specs_and_errors(tmp_path):
    rng = np.random.default_rng(3)
    replies = []
    for i in range(3):
        truth, _ = random_scene(rng)
        robot = SimBackend(truth)
        robot.data.qpos[robot.qadr[:5]] = [1.6, -1.6, 1.5, 1.0, 0.0]
        mujoco.mj_forward(robot.model, robot.data)
        replies.append("nothing" if i == 1 else oracle_reply(truth, robot, height_scale=1.5))
    client = FakeClient(replies)
    out = measure(client, n_scenes=3, seed=3, out_dir=tmp_path)
    assert out["scenes"] == 3 and out["valid_specs"] == 2 and out["specs_that_build"] == 2
    assert out["found"] == out["shape_correct"] and out["found"] < out["true_objects"] and out["extra_objects"] == 0
    assert out["height_error_cm_excluding_spheres"].get("mean", 1) > 0.5  # the detector overstated heights by half
    assert (tmp_path / "scene_0_truth.png").exists() and (tmp_path / "scene_0_rebuilt.png").exists()
    assert not (tmp_path / "scene_1_rebuilt.png").exists()
    assert all(c["job"] == "spatial" and c["n_images"] == 1 for c in client.calls)


def test_tool_layer_scene_spec_round_trips_through_the_sim():
    from rocky.tools.api import Rocky

    truth, _ = random_scene(np.random.default_rng(1))
    robot = SimBackend(truth)
    robot.data.qpos[robot.qadr[:5]] = [1.6, -1.6, 1.5, 1.0, 0.0]
    mujoco.mj_forward(robot.model, robot.data)
    out = Rocky(robot).scene_spec(FakeClient([oracle_reply(truth, robot)]))
    assert out["success"] and len(out["objects"]) == len(truth.objects)
    rebuilt = SimBackend(SceneSpec.from_dict(out["spec"]))  # the spec is plain JSON the sim accepts
    for obj in truth.objects:
        assert np.linalg.norm(rebuilt.locate(obj.name)[:2] - np.array(obj.pos)) < 0.002
