"""Pick-and-place: the grasp contact model, the fixed check, the routine, the search and learning on request."""
import json
from datetime import datetime

import numpy as np
import pytest

from rocky.brain import command as command_mod
from rocky.brain.command import LEARN, PICK, declarations, learner_for, run_command
from rocky.brain.gemini import GeminiClient
from rocky.brain.learn import learn_skill, physical_priors, revise_ranges, size_ranges
from rocky.io.backends import SimBackend
from rocky.learn.grasp_search import credit, evaluate, heldout_configs, make_configs, search
from rocky.sim.pick_env import DEFAULT_RANDOMIZATION, OBJECT, PickPlaceSim
from rocky.sim.rewards import pick_place_success
from rocky.sim.scene import ObjectSpec, SceneSpec, build_scene
from rocky.skills import SKILLS, grasp, run_skill
from rocky.skills.grasp import PARAM_RANGES, GraspParams, grasp_width, pick_place, rehearse
from rocky.skills.library import SkillLibrary
from rocky.tools.api import Rocky

CAN = ObjectSpec(name="can", shape="cylinder", size=(0.02, 0.03), pos=(0.24, -0.04))
GOOD = dict(pitch=1.5, open_extra=0.43, depth=0.032, clear=0.008, lift=0.05, release=0.007)  # found by a search for this can
CAN_TASK = dict(object_shape="cylinder", randomization=dict(half_size=size_ranges(CAN.aabb)))


def pick_scene(target=(0.22, 0.09)):
    return SceneSpec(objects=[CAN], target=target, interaction="pick_place")


def names(model):
    return [model.geom(i).name for i in range(model.ngeom)]


def test_only_grasp_scenes_get_the_jaw_boxes_and_wrist_camera():
    push, pick = build_scene(SceneSpec(objects=[CAN])), build_scene(pick_scene())
    assert not any(n.startswith("jaw_box") or n == "wrist_camera" for n in names(push))
    boxes = [n for n in names(pick) if n.startswith("jaw_box")]
    assert len(boxes) >= 8 and "wrist_camera" in names(pick)
    assert pick.ngeom == push.ngeom + len(boxes) + 1
    assert push.opt.impratio == 1.0 and pick.opt.impratio > 1.0  # the push model's contact settings are untouched
    # the jaws' own meshes no longer collide in a grasp scene; the boxes stand in for them
    jaw_meshes = lambda m: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in ("gripper", "moving_jaw_so101_v1")
                            and m.geom_type[g] == 7 and m.geom_contype[g]]
    assert jaw_meshes(push) and not jaw_meshes(pick)


def test_pick_place_success_needs_the_object_standing_on_the_table_at_the_target():
    up, tipped = [1, 0, 0, 0], [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]
    assert pick_place_success([0.2, 0.1, 0.03], up, [0.21, 0.1], 0.03)
    assert not pick_place_success([0.2, 0.1, 0.03], up, [0.23, 0.1], 0.03)  # 3 cm away
    assert not pick_place_success([0.2, 0.1, 0.08], up, [0.2, 0.1], 0.03)  # still in the air
    assert not pick_place_success([0.2, 0.1, 0.03], tipped, [0.2, 0.1], 0.03)  # on its side
    assert pick_place_success([0.2, 0.1, -0.012], up, [0.2, 0.1], 0.03, table_z=-0.042)
    assert not pick_place_success([0.2, 0.1, 0.03], up, [0.2, 0.1], 0.03, table_z=-0.042)


def test_grasp_width_takes_a_box_by_its_narrow_side():
    assert grasp_width(CAN, 0.3) == (0.04, None)
    w, direction = grasp_width(ObjectSpec(name="b", shape="box", size=(0.03, 0.01, 0.02)), 0.5)
    assert w == pytest.approx(0.02) and direction == pytest.approx(0.5 + np.pi / 2)
    w, direction = grasp_width(ObjectSpec(name="b", shape="box", size=(0.01, 0.03, 0.02)), 0.5)
    assert w == pytest.approx(0.02) and direction == pytest.approx(0.5)


def test_the_routine_picks_a_can_up_and_stands_it_on_the_target():
    robot = SimBackend(pick_scene())
    start = robot.locate("can").copy()
    seen = dict(top=0.0)
    robot.on_step = lambda: seen.update(top=max(seen["top"], float(robot.locate("can")[2])))
    r = pick_place(robot, "can", [0.22, 0.09], GraspParams.from_dict(GOOD))
    assert r.success and r.data["stage"] == "done", r.message
    assert seen["top"] - start[2] > 0.03  # it was carried, not shoved
    assert np.linalg.norm(robot.locate("can")[:2] - [0.22, 0.09]) < 0.02
    assert robot.shim.rejections == 0


def test_the_routine_says_where_it_stopped():
    robot = SimBackend(SceneSpec(objects=[ObjectSpec(name="slab", shape="box", size=(0.045, 0.045, 0.01), pos=(0.24, 0.0))],
                                 target=(0.2, 0.1), interaction="pick_place"))
    r = pick_place(robot, "slab", [0.2, 0.1], GraspParams())
    assert not r.success and r.data["stage"] == "approach" and "too wide" in r.message
    robot = SimBackend(pick_scene())
    r = pick_place(robot, "can", [0.6, 0.0], GraspParams())  # a target outside the workspace
    assert not r.success and "workspace" in r.message
    assert np.linalg.norm(robot.locate("can")[:2] - [0.24, -0.04]) < 1e-3  # nothing was touched


def test_the_sim_task_tells_the_skill_what_a_camera_would():
    env = PickPlaceSim(**CAN_TASK)
    cfg = env.sample_config(np.random.default_rng(0))
    env.reset(cfg)
    lo, hi = np.asarray(CAN_TASK["randomization"]["half_size"]).T
    assert np.all(np.asarray(cfg["half_size"]) >= lo) and np.all(np.asarray(cfg["half_size"]) <= hi)
    np.testing.assert_allclose(env.true_position()[:2], cfg["object_xy"], atol=1e-6)
    np.testing.assert_allclose(env.locate(OBJECT)[:2] - env.true_position()[:2], cfg["seen_xy"], atol=1e-9)
    assert env.object_spec(OBJECT).size[0] == pytest.approx(cfg["half_size"][0] * cfg["seen_size"][0])
    out = env.outcome()
    assert not out["success"] and not out["lifted"] and out["arm_table_contacts"] == 0
    assert env.reset(cfg) == cfg and env.config is cfg  # a pinned config is used as given


def test_a_tall_object_does_not_start_inside_the_arm():
    env = PickPlaceSim("cylinder", randomization=dict(half_size=[[0.02, 0.02], [0.02, 0.02], [0.055, 0.055]]))
    cfg = env.sample_config(np.random.default_rng(1))
    cfg.update(object_xy=[0.2, 0.0])
    env.reset(cfg)
    assert env.ee_pos()[2] > 2 * 0.055 + 0.01  # above its top, whatever the start noise
    for _ in range(20):
        env.command(env.joints())
    np.testing.assert_allclose(env.true_position()[:2], [0.2, 0.0], atol=1e-3)


def test_evaluate_scores_by_the_fixed_check_and_good_numbers_beat_bad_ones():
    configs = heldout_configs(12, CAN_TASK)
    assert configs == heldout_configs(12, CAN_TASK) and configs != make_configs(12, 1, CAN_TASK)  # held-out setups are fixed
    good = evaluate(GOOD, configs, CAN_TASK)
    bad = evaluate(dict(GOOD, depth=0.008, clear=0.03, open_extra=0.1), configs, CAN_TASK)
    assert good["n"] == 12 and good["success_rate"] >= 0.7 > bad["success_rate"]
    assert sum(good["stages"].values()) == 12 and good["shim_rejections"] == 0
    assert credit(dict(success=True, lifted=True, final_dist_m=0.0, arm_table_contacts=0)) == 1.0
    assert credit(dict(success=True, lifted=True, final_dist_m=0.0, arm_table_contacts=3)) == 0.5
    assert credit(dict(success=False, lifted=False, final_dist_m=0.01, arm_table_contacts=0)) == 0.0
    assert 0.3 < credit(dict(success=False, lifted=True, final_dist_m=0.05, arm_table_contacts=0)) < 1.0


def test_search_stays_inside_its_ranges_and_refuses_ranges_outside_the_allowed_ones():
    found = search(CAN_TASK, rounds=1, population=4, elites=2, setups=2, validation=4, log=lambda m: None,
                   ranges=dict(pitch=(1.4, 1.55)))
    assert set(found["params"]) == set(PARAM_RANGES) and 1.4 <= found["params"]["pitch"] <= 1.55
    assert all(PARAM_RANGES[k][0] <= v <= PARAM_RANGES[k][1] for k, v in found["params"].items())
    assert found["episodes"] == 1 * 4 * 2 + 2 * 4 and len(found["rounds"]) == 1
    with pytest.raises(ValueError):
        search(CAN_TASK, rounds=1, population=2, setups=1, validation=1, ranges=dict(pitch=(0.2, 1.0)), log=lambda m: None)


class Fake:
    def __init__(self, fn):
        self.fn, self.seen = fn, []

    def __call__(self, model, system, prompt, media, options):
        self.seen.append(dict(model=model, system=system, prompt=prompt, media=len(media), options=options))
        return {**dict(input_tokens=500, output_tokens=50, function_calls=[], text=""), **self.fn(prompt, media)}


def client(tmp_path, fn):
    t = Fake(fn)
    return GeminiClient({"spatial": "er", "dispatch": "er", "reward": "er"}, {"er": {"input": 1.0, "output": 5.0}}, 5.0,
                        tmp_path / "logs", "auto", transport=t, clock=lambda: datetime(2026, 12, 7, 12)), t


def test_gemini_estimates_mass_and_friction_and_a_bad_reply_leaves_the_defaults(tmp_path):
    c, t = client(tmp_path, lambda p, m: dict(text='```json\n{"mass_g": [12, 30], "friction": [0.05, 0.4], "notes": "an empty can"}\n```'))
    out = physical_priors(c, b"png", CAN, "blue can")
    assert out["source"] == "gemini" and out["mass"] == [0.012, 0.03] and out["friction"] == [0.2, 0.4]  # clamped to the limits
    assert "blue can" in t.seen[0]["prompt"] and "4.0 x 4.0 cm" in t.seen[0]["prompt"] and t.seen[0]["media"] == 1
    c, _ = client(tmp_path / "b", lambda p, m: dict(text="It looks light."))
    out = physical_priors(c, b"png", CAN, "blue can")
    assert out["source"] == "defaults" and out["mass"] == list(DEFAULT_RANDOMIZATION["mass"]) and "could not be used" in out["notes"]
    assert physical_priors(None, None, CAN, "blue can")["source"] == "defaults"


def test_gemini_may_narrow_the_search_but_not_leave_the_allowed_ranges(tmp_path):
    reply = dict(ranges=dict(depth=[0.02, 0.05], pitch=[0.1, 3.0], lift=[0.05, 0.0501], wobble=[0, 1]), reason="hold it lower")
    c, t = client(tmp_path, lambda p, m: dict(text=json.dumps(reply)))
    heldout = evaluate(GOOD, heldout_configs(6, CAN_TASK), CAN_TASK)
    out = revise_ranges(c, CAN, "blue can", GOOD, {k: list(v) for k, v in PARAM_RANGES.items()}, heldout, 0.99)
    assert out["ranges"] == dict(depth=[0.02, 0.05], pitch=list(PARAM_RANGES["pitch"]))  # pitch clamped; too-narrow and unknown dropped
    assert len(out["dropped"]) == 2 and out["reason"] == "hold it lower"
    assert "needed" in t.seen[0]["prompt"] and "depth" in t.seen[0]["prompt"]


def test_learn_skill_registers_what_passes_reuses_it_and_reports_what_fails(tmp_path):
    lib = SkillLibrary(tmp_path / "skills")
    quick = dict(rounds=1, workers=1, heldout_n=10, out_dir=tmp_path / "reports", log=lambda m: None,
                 search_kwargs=dict(population=6, elites=2, setups=4, validation=8))
    r = learn_skill("pick_place", CAN, 0.0, lib, min_success=0.0, **quick)
    entry = r["registered"]
    assert entry["name"] == "pick_place_can" and entry["interaction"] == "pick_place" and entry["learned_by"] == "search"
    assert set(entry["params"]) == set(PARAM_RANGES) and not (tmp_path / "skills" / "pick_place_can").exists()  # numbers, no policy file
    assert json.loads((tmp_path / "reports" / "pick_place_can.json").read_text())["registered"]["name"] == "pick_place_can"
    assert lib.find("cylinder", CAN.aabb, interaction="pick_place") == entry and lib.find("cylinder", CAN.aabb) is None  # not a push skill
    # the same object again is already covered; a bigger can tries the known grasp before searching
    assert learn_skill("pick_place", CAN, 0.0, lib, **quick)["already_known"]
    bigger = ObjectSpec(name="jar", shape="cylinder", size=(0.027, 0.04))
    r = learn_skill("pick_place", bigger, 0.0, lib, min_success=0.0, **quick)
    assert r["tried"][0]["skill"] == "pick_place_can" and r["registered"]["learned_by"] == "transfer"
    # nothing passes an impossible bar, and nothing is registered
    r = learn_skill("pick_place", ObjectSpec(name="pill", shape="cylinder", size=(0.012, 0.015)), 0.0, lib, min_success=1.01, **quick)
    assert r["registered"] is None and "held-out" in r["reason"] and len(lib.entries()) == 2
    wide = ObjectSpec(name="tub", shape="cylinder", size=(0.045, 0.03))
    r = learn_skill("pick_place", wide, 0.0, lib, **quick)
    assert r["registered"] is None and "across" in r["reason"] and not r["attempts"]
    with pytest.raises(ValueError):
        learn_skill("juggle", CAN, 0.0, lib, **quick)


def test_pick_place_skill_needs_a_library_entry_and_then_runs(tmp_path, monkeypatch):
    lib = SkillLibrary(tmp_path)
    monkeypatch.setattr(grasp, "LIBRARY", lib)
    robot = SimBackend(pick_scene())
    r = run_skill(robot, "pick_place", {"object": "can"})
    assert not r.success and "has to be learned first" in r.message
    lib.add("pick_place_can", None, "cylinder", [0.015] * 2 + [0.0225], [0.025] * 2 + [0.0375], dict(table_z=0.0), 0.9,
            interaction="pick_place", params=GOOD)
    r = run_skill(robot, "pick_place", {"object": "can"})
    assert r.success and r.data["skill"] == "pick_place_can" and "rehearsal" not in r.data  # sim: no rehearsal needed
    check = rehearse(SimBackend(pick_scene()), "can", [0.22, 0.09], GraspParams.from_dict(GOOD))
    assert check["ok"] and check["shim_rejections"] == 0 and check["arm_table_contacts"] == 0


def test_a_real_arm_runs_the_grasp_only_after_the_rehearsal_passes(tmp_path, monkeypatch):
    lib = SkillLibrary(tmp_path)
    monkeypatch.setattr(grasp, "LIBRARY", lib)
    lib.add("pick_place_can", None, "cylinder", [0.015] * 2 + [0.0225], [0.025] * 2 + [0.0375], dict(table_z=0.0), 0.9,
            interaction="pick_place", params=GOOD)
    robot = SimBackend(pick_scene())
    robot.camera_sees_objects = True  # stands in for the real backend
    monkeypatch.setattr(grasp, "rehearse", lambda *a: dict(ok=False, message="object is 9 cm from the target", success=False,
                                                           final_dist_m=0.09, shim_rejections=0, arm_table_contacts=4))
    before = robot.joints().copy()
    r = run_skill(robot, "pick_place", {"object": "can"})
    assert not r.success and r.data["stage"] == "rehearsal" and "4 arm-table contacts" in r.message
    np.testing.assert_allclose(robot.joints(), before)  # the arm did not move


def script(calls):
    state = {"i": 0}

    def fn(prompt, media):
        i = state["i"]
        state["i"] += 1
        if i < len(calls):
            return dict(function_calls=[calls[i]], model_content={"role": "model", "parts": [{"function_call": calls[i]}]})
        return dict(text="Done.")

    return fn


def test_without_a_learner_the_command_exchange_is_what_it_was(tmp_path, monkeypatch):
    monkeypatch.setattr(grasp, "LIBRARY", SkillLibrary(tmp_path / "none"))
    assert [d["name"] for d in declarations(["can"])] == ["reach", "touch", "push"]
    assert [d["name"] for d in declarations(["can"], pick=True, learn={"pick_place": "x"})] == ["reach", "touch", "push", PICK, LEARN]
    c, t = client(tmp_path, script([]))
    run_command("pick up the can", Rocky(SimBackend(pick_scene())), c)
    assert t.seen[0]["system"] == command_mod.SYSTEM and [d["name"] for d in t.seen[0]["options"]["tools"]] == ["reach", "touch", "push"]
    assert "pick-and-place" not in t.seen[0]["prompt"]


def test_a_command_can_have_a_missing_skill_learned_and_then_use_it(tmp_path, monkeypatch):
    lib = SkillLibrary(tmp_path / "skills")
    monkeypatch.setattr(grasp, "LIBRARY", lib)
    rocky = Rocky(SimBackend(pick_scene()))
    c, t = client(tmp_path, script([{"name": LEARN, "args": {"interaction": "pick_place", "object": "can"}},
                                    {"name": PICK, "args": {"object": "can"}}]))
    asked = []

    def learner(interaction, name, image):  # stands in for the sim lab: registers a known-good grasp
        asked.append((interaction, name, len(image) > 0))
        lib.add("pick_place_can", None, "cylinder", [0.015] * 2 + [0.0225], [0.025] * 2 + [0.0375], dict(table_z=0.0), 0.9,
                interaction="pick_place", params=GOOD)
        return dict(success=True, skill="pick_place_can", heldout_success=0.9, seconds=1.0, message="learned")

    out = run_command("pick up the can and put it on the marker", rocky, c, learner=learner)
    assert asked == [("pick_place", "can", True)] and out["success"], out
    assert [r["call"]["name"] for r in out["results"]] == [LEARN, PICK] and out["learned"][0]["skill"] == "pick_place_can"
    assert np.linalg.norm(rocky.robot.locate("can")[:2] - [0.22, 0.09]) < 0.02
    tools = [[d["name"] for d in s["options"]["tools"]] for s in t.seen]
    assert LEARN in tools[0] and PICK not in tools[0] and PICK in tools[1]  # the new skill is offered once it exists
    assert command_mod.SYSTEM_LEARN in t.seen[0]["system"]


def test_a_failed_lesson_ends_the_command(tmp_path, monkeypatch):
    monkeypatch.setattr(grasp, "LIBRARY", SkillLibrary(tmp_path / "skills"))
    rocky = Rocky(SimBackend(pick_scene()))
    c, _ = client(tmp_path, script([{"name": LEARN, "args": {"interaction": "pick_place", "object": "can"}},
                                    {"name": PICK, "args": {"object": "can"}}]))
    out = run_command("pick up the can", rocky, c, learner=lambda *a: dict(success=False, message="could not learn it"))
    assert not out["success"] and len(out["results"]) == 1 and not out["learned"][0]["success"]
    bad = learner_for(rocky, None, log=lambda m: None)
    assert "no object named" in bad("pick_place", "mug", b"")["message"] and "cannot learn" in bad("juggle", "can", b"")["message"]


def test_pick_place_is_a_registered_skill():
    assert "pick_place" in SKILLS and set(SKILLS["pick_place"].params) == {"object", "to?"}
