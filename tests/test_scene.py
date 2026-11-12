import mujoco
import numpy as np
import pytest

from rocky.io.backends import SimBackend
from rocky.sim.scene import SCENE_SCHEMA, ObjectSpec, SceneSpec, build_scene

RAW = {
    "objects": [
        {"name": "red_block", "shape": "box", "size": [0.02, 0.015, 0.02], "pos": [0.22, 0.05], "mass": 0.08},
        {"name": "can", "shape": "cylinder", "size": [0.025, 0.04], "pos": [0.30, -0.10], "friction": 0.4},
        {"name": "ball", "shape": "sphere", "size": [0.02], "pos": [0.18, -0.05], "rgba": [0.2, 0.3, 0.9, 1]},
    ],
    "target": [0.28, 0.12],
    "interaction": "push",
}


def test_spec_round_trips_through_json():
    spec = SceneSpec.from_dict(RAW)
    assert SceneSpec.from_dict(spec.to_dict()).to_dict() == spec.to_dict()
    assert [o.shape for o in spec.objects] == ["box", "cylinder", "sphere"]


def test_builder_makes_each_template_resting_on_the_table():
    spec = SceneSpec.from_dict(RAW)
    model = build_scene(spec)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    types = {"red_block": mujoco.mjtGeom.mjGEOM_BOX, "can": mujoco.mjtGeom.mjGEOM_CYLINDER, "ball": mujoco.mjtGeom.mjGEOM_SPHERE}
    for o in spec.objects:
        assert model.geom(f"{o.name}_geom").type[0] == types[o.name]
        np.testing.assert_allclose(data.body(o.name).xpos, [o.pos[0], o.pos[1], o.half_height], atol=1e-9)
    assert model.body("red_block").mass[0] == pytest.approx(0.08)
    assert model.geom("can_geom").friction[0] == pytest.approx(0.4)
    np.testing.assert_allclose(model.site("target").pos[:2], [0.28, 0.12])
    mujoco.mj_step(model, data, 500)  # one second: the box and can stay put
    for name in ("red_block", "can"):
        o = next(x for x in spec.objects if x.name == name)
        np.testing.assert_allclose(data.body(name).xpos, [o.pos[0], o.pos[1], o.half_height], atol=2e-3)


def test_scene_without_target_and_backend_use():
    robot = SimBackend(SceneSpec.from_dict({"objects": RAW["objects"], "target": None, "interaction": "touch"}))
    assert robot.object_names() == ["red_block", "can", "ball"]
    assert robot.look().shape == (480, 640, 3)


@pytest.mark.parametrize("change, why", [
    ({"objects": []}, "non-empty"),
    ({"objects": [{"name": "a", "shape": "teapot", "size": [0.02], "pos": [0.2, 0]}]}, "shape"),
    ({"objects": [{"name": "a", "shape": "box", "size": [0.02, 0.02], "pos": [0.2, 0]}]}, "needs 3"),
    ({"objects": [{"name": "a", "shape": "box", "size": [0.5, 0.02, 0.02], "pos": [0.2, 0]}]}, "sizes must be within"),
    ({"objects": [{"name": "a", "shape": "sphere", "size": [0.02], "pos": [2.0, 0]}]}, "off the usable table"),
    ({"objects": [{"name": "a", "shape": "sphere", "size": [0.02], "pos": [0.2]}]}, "[x, y]"),
    ({"objects": [{"name": "a", "shape": "sphere", "size": [0.02], "pos": [0.2, 0], "mass": 50}]}, "mass"),
    ({"objects": [{"name": "a b; rm", "shape": "sphere", "size": [0.02], "pos": [0.2, 0]}]}, "bad object name"),
    ({"objects": [{"name": "a", "shape": "sphere", "size": [0.02], "pos": [0.2, 0], "script": "x"}]}, "unknown object fields"),
    ({"objects": RAW["objects"] + [RAW["objects"][0]]}, "unique"),
    ({"objects": RAW["objects"], "target": [0.2, 9]}, "off the usable table"),
    ({"objects": RAW["objects"], "interaction": "juggle"}, "interaction"),
    ({"objects": RAW["objects"], "gravity": 0}, "unknown scene fields"),
])
def test_bad_specs_are_refused(change, why):
    with pytest.raises(ValueError, match=why.replace("[", r"\[").replace("]", r"\]")):
        SceneSpec.from_dict(change)


def test_schema_lists_the_same_fields_the_parser_accepts():
    props = SCENE_SCHEMA["properties"]["objects"]["items"]["properties"]
    assert set(props) == {"name", "shape", "size", "pos", "mass", "friction", "rgba"}
    assert set(SCENE_SCHEMA["properties"]["objects"]["items"]["properties"]["shape"]["enum"]) == {"box", "cylinder", "sphere"}
    assert ObjectSpec().shape in props["shape"]["enum"]
