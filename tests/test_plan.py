"""Step plans, the fixed goal checks, the task simulator and the authoring loop (with a scripted stand-in for Gemini)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from rocky.brain import author as A
from rocky.sim import checks
from rocky.sim.task_env import TaskSim
from rocky.skills import plan as P

TZ = -0.042
BLOCK = dict(name="block", shape="box", size=[0.0125, 0.0125, 0.0125], pos=[0.20, 0.06], mass=[0.02, 0.04], friction=[0.6, 0.9])
CAN = dict(name="can", shape="cylinder", size=[0.033, 0.06], pos=[0.26, 0.0], mass=[0.012, 0.02], friction=[0.6, 0.9])
PICK = {"steps": [
    {"do": "posture", "tilt_deg": 85, "jaws": "narrow", "object": "block", "inset_cm": 1.5},
    {"do": "open", "around": "block", "extra_cm": 2},
    {"do": "move", "to": {"at": "block", "part": "top", "up_cm": 4}, "path": "over"},
    {"do": "move", "to": {"at": "block", "part": "centre"}},
    {"do": "close"},
    {"do": "move", "to": {"at": "block", "part": "centre", "up_cm": 5}},
    {"do": "move", "to": {"at": "block", "part": "centre", "up_cm": 5, "left_cm": -6}},
    {"do": "move", "to": {"at": "block", "part": "centre", "up_cm": 0.3, "left_cm": -6}},
    {"do": "release"},
    {"do": "move", "to": {"at": "block", "part": "top", "up_cm": 6, "left_cm": -6}}]}
GOAL = [dict(check="moved", object="block", left_cm=-6), dict(check="lifted", object="block", cm=2), dict(check="resting", object="block")]


def test_validate_names_the_problem():
    assert P.validate(PICK, ["block"]) == []
    bad = {"steps": [{"do": "fly"}, {"do": "move", "to": {"at": "moon"}}, {"do": "open", "around": "block", "speed": 3},
                     {"do": "posture", "jaws": "narrow"}]}
    problems = P.validate(bad, ["block"])
    assert len(problems) == 4 and "moon" in problems[1] and "speed" in problems[2] and "object" in problems[3]
    assert P.validate({"steps": []}, ["block"])
    assert P.validate({"steps": [{"do": "repeat", "times": 10, "steps": [{"do": "wait"}] * 9}]}, [])  # too many steps


def test_goal_validation():
    assert checks.validate(GOAL, ["block"]) == []
    assert checks.validate([dict(check="moved", object="cup")], ["block"])
    assert checks.validate([dict(check="win", object="block")], ["block"])
    assert checks.validate([dict(check="at_marker", object="block")], ["block"], marker=False)
    assert "moved" in checks.describe() and "squeezed" in checks.describe()


def test_a_plan_picks_and_places_and_is_judged():
    env = TaskSim([BLOCK], table_z=TZ)
    env.reset(env.nominal_config())
    result = P.run_plan(env, PICK)
    env.settle()
    out = env.judge(GOAL)
    assert result.success, result.message
    assert out["success"], out
    assert out["arm_table_contacts"] == 0 and out["shim_rejections"] == 0
    assert any("fixed jaw on block" in v for v in env.trace["touches"].values())  # contacts are filed under the step
    # the same episode fails a goal it did not meet, and extra checks are measured without deciding
    assert not env.judge([dict(check="moved", object="block", left_cm=6)])["success"]
    both = env.judge(GOAL, [dict(check="squeezed", object="block", newtons=500)])
    assert both["success"] and not both["checks"][-1]["ok"] and both["checks"][-1]["required"] is False


def test_doing_nothing_fails_and_an_unreachable_point_is_reported():
    env = TaskSim([BLOCK], table_z=TZ)
    env.reset(env.nominal_config())
    env.settle()
    assert not env.judge(GOAL)["success"]
    assert env.judge([dict(check="undisturbed", object="block")])["success"]
    env.reset(env.nominal_config())
    result = P.run_plan(env, {"steps": [{"do": "posture", "tilt_deg": 0, "jaws": "sideways"},
                                        {"do": "move", "to": {"at": "base", "forward_cm": 12, "up_cm": 3}}]})
    assert not result.success and "step 2 (move)" in result.message and "cannot reach" in result.message


def test_side_grip_under_the_rim_lifts_a_soda_can():
    plan = {"steps": [
        {"do": "posture", "tilt_deg": 20, "jaws": "sideways", "inset_cm": 2.0},
        {"do": "open", "around": "can", "extra_cm": 1.5},
        {"do": "move", "to": {"at": "can", "part": "top", "up_cm": 5}},
        {"do": "move", "to": {"at": "can", "part": "top", "up_cm": -1}},
        {"do": "close"}, {"do": "squeeze", "seconds": 0.5},
        {"do": "move", "to": {"at": "can", "part": "top", "up_cm": 2}}]}
    env = TaskSim([CAN], table_z=TZ)
    env.reset(env.nominal_config())
    assert P.run_plan(env, plan).success
    out = env.judge([dict(check="held", object="can", cm=2), dict(check="squeezed", object="can", newtons=10)])
    assert out["success"], out


def test_perception_is_noisy_but_judging_is_not():
    env = TaskSim([BLOCK], table_z=TZ)
    cfg = env.reset(seed=3)
    true = np.array(cfg["objects"]["block"]["xy"])
    assert 0 < np.linalg.norm(env.locate("block")[:2] - true) < 0.03
    assert np.allclose(env.trace["objects"]["block"]["pos"][0][:2], true)


class FakeClient:
    """Replies in order: the task, then plans. Records the prompts it was sent."""

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def call(self, job, prompt, images=(), tag="", **kw):
        self.prompts.append((tag, prompt, len(images)))
        return SimpleNamespace(text=json.dumps(self.replies.pop(0)), key=f"k{len(self.prompts)}", log_dir="", cost_usd=0.0, replayed=True)


def test_author_revises_from_feedback_and_keeps_the_better_plan(tmp_path):
    task = dict(understanding="move the block", imagine=[], properties={"block": {"mass_g": [20, 40], "friction": [0.6, 0.9]}},
                goal=GOAL, beyond_body=[dict(check="squeezed", object="block", newtons=500, why="too weak")], caveats="")
    lazy = {"idea": "hover", "steps": [{"do": "move", "to": {"at": "block", "part": "top", "up_cm": 5}}]}
    wave = {"idea": "wave", "steps": [{"do": "wait", "seconds": 0.2}]}
    client = FakeClient([task, dict(plans=[lazy, wave]), dict(diagnosis="it never gripped", plans=[dict(PICK, idea="pick it up"), {"steps": [{"do": "fly"}]}])])
    report = A.author("move the block right 6 cm", [dict(BLOCK)], TZ, client, None, out_dir=tmp_path, workers=2, max_revisions=1,
                      practice_n=6, heldout_n=12, do_tune=False, log=lambda m: None)
    assert [a["label"] for a in report["attempts"]] == ["1a", "1b", "2"]  # two candidates, then one valid of the two revised
    assert [a["success"] for a in report["attempts"]][:2] == [0.0, 0.0] and report["chosen_revision"] == 1 and report["attempts"][2]["kept"]
    assert report["success"] >= 0.6 and report["passed"]
    assert report["beyond"] and report["heldout"]["checks"][-1]["required"] is False
    tags = [t for t, _, _ in client.prompts]
    assert tags == ["task", "plan", "revise1"]
    revise = client.prompts[2][1]
    assert "0 of 6 practice runs passed" in revise and "One failed run, step by step" in revise and client.prompts[2][2] > 0
    assert (tmp_path / "report.json").exists() and (tmp_path / "run.mp4").exists()
    entry = A.library_add(report, tmp_path / "plans.json")
    assert A.library_find("Move the block right 6 cm!", [dict(BLOCK)], TZ, tmp_path / "plans.json") == entry
    assert A.library_find("move the block right 6 cm", [dict(BLOCK, size=[0.03, 0.03, 0.03])], TZ, tmp_path / "plans.json") is None
    trial = A.rehearse(entry, [dict(BLOCK)], TZ)
    assert trial["ok"], trial


def test_task_reading_places_imagined_objects_clear_of_real_ones():
    task = dict(understanding="tap", imagine=[dict(name="Pen", shape="box", size_cm=[14, 1, 1], forward_cm=20, left_cm=6, yaw_deg=20)],
                properties={"pen": {"mass_g": [8, 20], "friction": [0.4, 0.8]}}, goal=[dict(check="tapped", object="pen", times=2)], caveats="")
    out = A.read_task(FakeClient([task]), "imagine a pen; tap it", [dict(BLOCK)], None, log=lambda m: None)
    pen = next(o for o in out["objects"] if o["name"] == "pen")
    assert pen["imagined"] and pen["mass"] == [0.008, 0.02]
    assert np.linalg.norm(np.subtract(pen["pos"], BLOCK["pos"])) > 0.07 + 0.0125
    with pytest.raises(ValueError):
        A.read_task(FakeClient([dict(goal=[dict(check="nope")])] * 3), "x", [dict(BLOCK)], None, log=lambda m: None)


def _task(goal=GOAL):
    return dict(understanding="move the block", imagine=[], properties={"block": {"mass_g": [20, 40], "friction": [0.6, 0.9]}}, goal=goal, caveats="")


def test_do_learns_once_then_reuses_the_plan(tmp_path, monkeypatch):
    from rocky.io.backends import SimBackend
    from rocky.sim.scene import ObjectSpec, SceneSpec

    monkeypatch.setattr(A, "RESULTS", tmp_path)
    robot = SimBackend(SceneSpec(objects=[ObjectSpec(name="block", shape="box", size=(0.0125, 0.0125, 0.0125), pos=(0.20, 0.06))], target=None, table_z=TZ))
    client = FakeClient([_task(), dict(PICK, idea="pick it up")])
    kw = dict(library=tmp_path / "plans.json", workers=2, practice_n=6, heldout_n=12, do_tune=False, max_revisions=0, log=lambda m: None)
    first = A.do("move the block right 6 cm", robot, client, **kw)
    assert first["learned"] and first["success"], first
    assert first["rehearsal"]["ok"] and "practice simulator" in first["message"]
    second = A.do("move the block right 6 cm", robot, FakeClient([]), **kw)  # no Gemini call left to make: the stored plan is used
    assert not second["learned"] and second["success"]


def test_do_refuses_a_plan_that_did_not_pass_practice(tmp_path, monkeypatch):
    from rocky.io.backends import SimBackend
    from rocky.sim.scene import ObjectSpec, SceneSpec

    monkeypatch.setattr(A, "RESULTS", tmp_path)
    robot = SimBackend(SceneSpec(objects=[ObjectSpec(name="block", shape="box", size=(0.0125, 0.0125, 0.0125), pos=(0.20, 0.06))], target=None, table_z=TZ))
    lazy = {"idea": "hover", "steps": [{"do": "move", "to": {"at": "block", "part": "top", "up_cm": 5}}]}
    out = A.do("move the block right 6 cm", robot, FakeClient([_task(), lazy]), library=tmp_path / "plans.json", workers=2, practice_n=6,
               heldout_n=12, do_tune=False, max_revisions=0, log=lambda m: None)
    assert not out["success"] and "did not move" in out["message"] and not (tmp_path / "plans.json").exists()


def test_on_a_real_arm_the_plan_runs_only_after_its_rehearsal(tmp_path):
    class Arm(TaskSim):  # stands in for the real backend: objects come from a camera, so plans are rehearsed first
        camera_sees_objects = True

    entry = dict(command="move the block right 6 cm", key="move the block right 6 cm", goal=GOAL, beyond=[], plan=PICK, table_z=TZ, marker=None,
                 objects=[dict(BLOCK, imagined=False)], heldout_success=0.9, heldout_n=200)
    (tmp_path / "plans.json").write_text(json.dumps([entry]))
    arm = Arm([BLOCK], table_z=TZ)
    arm.reset(arm.nominal_config())
    out = A.do("move the block right 6 cm", arm, FakeClient([]), library=tmp_path / "plans.json", log=lambda m: None)
    assert out["success"] and out["rehearsal"]["ok"] and not out["learned"]
    arm.settle()
    assert arm.judge(GOAL)["success"]  # the plan really ran on the "arm"
    # a plan whose rehearsal fails never reaches the arm
    bad = dict(entry, plan={"steps": [{"do": "move", "to": {"at": "block", "part": "top", "up_cm": 5}}]})
    (tmp_path / "plans.json").write_text(json.dumps([bad]))
    arm.reset(arm.nominal_config())
    before = arm.joints().copy()
    out = A.do("move the block right 6 cm", arm, FakeClient([]), library=tmp_path / "plans.json", recheck_n=0, log=lambda m: None)
    assert not out["success"] and "rehearsal" in out["message"] and np.allclose(arm.joints(), before)
    # with the recheck on, a stored plan that no longer works here is dropped and Gemini is asked afresh
    with pytest.raises(IndexError):  # the stand-in client has no reply to give
        A.do("move the block right 6 cm", arm, FakeClient([]), library=tmp_path / "plans.json", workers=2, recheck_n=6, log=lambda m: None)
    # and one with an imagined object is sim only
    ghost = dict(entry, objects=[dict(BLOCK, imagined=False), dict(name="pen", shape="box", size=[0.07, 0.006, 0.006], pos=[0.26, -0.1], imagined=True)])
    (tmp_path / "plans.json").write_text(json.dumps([ghost]))
    out = A.do("move the block right 6 cm", arm, FakeClient([]), library=tmp_path / "plans.json", log=lambda m: None)
    assert not out["success"] and "imagined" in out["message"] and np.allclose(arm.joints(), before)


def test_experience_offers_stored_plans_for_the_same_objects(tmp_path):
    lib = tmp_path / "plans.json"
    report = dict(command="pick up the block", goal=[], plan=dict(PICK), table_z=0.0, objects=[dict(BLOCK)], success=0.9, heldout_n=200)
    A.library_add(report, lib)
    text = A.experience("put the block on the cup", [dict(BLOCK)], lib)
    assert "pick up the block" in text and "90%" in text and '"steps"' in text
    assert A.experience("pick up the block", [dict(BLOCK)], lib) == ""  # the same command is reused, not offered as a hint
    assert A.experience("touch the cup", [dict(BLOCK, name="cup")], lib) == ""  # nothing learned with this object yet


def test_height_error_moves_the_table_but_not_what_the_robot_is_told():
    env = TaskSim([dict(BLOCK)], table_z=-0.04)
    cfg = env.nominal_config()
    env.reset(cfg)
    told = env.locate("block")[2]
    env.reset(dict(cfg, height_error=0.01))
    env.settle(0.3)
    block = env.model.body("block").id
    assert env.table_z == -0.04 and abs(env.data.geom_xpos[env._table][2] + 0.03) < 1e-9  # the table is 1 cm higher than told
    assert abs(env.data.xpos[block][2] - (told + 0.01)) < 2e-3 and abs(env.locate("block")[2] - told) < 2e-3  # the block too; the robot is not told
    assert A.make_configs(3, 1, dict(objects=[dict(BLOCK)], table_z=-0.04))[0]["height_error"] == 0.0  # off unless asked for
    spread = [c["height_error"] for c in A.make_configs(20, 1, dict(objects=[dict(BLOCK)], table_z=-0.04, randomization=dict(height_error_m=0.01)))]
    assert max(spread) > 0.003 and min(spread) < -0.003 and all(abs(v) <= 0.01 for v in spread)


def test_a_stored_plan_is_found_when_the_scan_gives_the_object_another_name(tmp_path):
    lib = tmp_path / "plans.json"
    goal = [dict(check="moved", object="block", forward_cm=0.0, left_cm=-3.0)]
    A.library_add(dict(command="move the block right 3 cm", goal=goal, plan=dict(PICK), table_z=0.0, objects=[dict(BLOCK)], success=0.9, heldout_n=200), lib)
    again = A.library_find("move the block right 3 cm", [dict(BLOCK, name="red_cube")], 0.0, lib)
    assert again is not None and again["goal"][0]["object"] == "red_cube" and again["objects"][0]["name"] == "red_cube"
    assert '"block"' not in json.dumps(again["plan"]) and A.library_find("move the block right 3 cm", [dict(BLOCK)], 0.0, lib)["goal"] == goal
    big = dict(BLOCK, name="red_cube", size=[2 * v for v in BLOCK["size"]])
    assert A.library_find("move the block right 3 cm", [big], 0.0, lib) is None  # another size is another object
    A.library_remove("move the block right 3 cm", lib)
    assert A.library_find("move the block right 3 cm", [dict(BLOCK)], 0.0, lib) is None


def test_the_shorter_plan_wins_a_near_tie():
    grasp = dict(success=0.93, grade=0.95, plan=dict(steps=[{}] * 9))
    push = dict(success=0.92, grade=0.90, plan=dict(steps=[{}] * 2))
    assert A._beats(push, grasp) and not A._beats(grasp, push)
    assert A._beats(dict(grasp, success=0.99), push)  # a clear lead still wins


def test_seen_checks_measure_where_things_ended_up():
    goal = [dict(check="moved", object="block", forward_cm=0.0, left_cm=-3.0), dict(check="undisturbed", object="cup"),
            dict(check="resting", object="block", upright=True)]
    before = dict(block=[0.20, 0.00], cup=[0.25, 0.10])
    moved, still, resting = A.seen_checks(goal, before, dict(block=[0.20, -0.028], cup=[0.25, 0.10]))
    assert moved["ok"] and moved["value"] < 0.3 and still["ok"] and resting["ok"] is None  # a tilt is not measured from above
    dragged = A.seen_checks(goal, before, dict(block=[0.14, 0.00], cup=[0.25, 0.10]))[0]
    assert dragged["ok"] is False and dragged["value"] > 6
    assert A.seen_checks(goal, before, dict(block=[0.20, -0.03], cup=[0.25, 0.10]), unclear=["block"])[0]["ok"] is None


def test_a_bystander_object_need_not_match_for_a_stored_plan_to_be_found(tmp_path):
    lib = tmp_path / "plans.json"
    goal = [dict(check="moved", object="block", forward_cm=0.0, left_cm=-3.0)]
    can = dict(name="can", shape="cylinder", size=[0.02, 0.06], pos=[0.2, -0.12], yaw=0.0)
    A.library_add(dict(command="move the block right 3 cm", goal=goal, plan=dict(PICK), table_z=0.0, objects=[dict(BLOCK), can], success=0.9, heldout_n=200), lib)
    seen_as_box = dict(name="can", shape="box", size=[0.04, 0.02, 0.03], pos=[0.2, -0.12], yaw=0.0)
    assert A.library_find("move the block right 3 cm", [dict(BLOCK), seen_as_box], 0.0, lib) is not None
    assert A.library_find("move the block right 3 cm", [dict(BLOCK)], 0.0, lib) is not None  # or gone altogether


def test_ready_brings_the_arm_from_rest_to_the_pose_plans_are_practised_from():
    from rocky.sim.task_env import start_pose
    from rocky.skills.registry import run_skill

    can = dict(name="can", shape="cylinder", size=[0.029, 0.072], pos=[0.19, -0.12], yaw=0.0)  # 14 cm: taller than the home pose
    env = TaskSim([can], table_z=-0.042)
    env.reset(env.nominal_config())
    practised_from = env.joints().copy()
    assert run_skill(env, "rest", {}).success
    assert env.joints()[5] < -0.1 and env.ee_pos()[2] - env.table_z < 0.04  # folded low, jaws shut
    assert run_skill(env, "ready", {}).success
    assert np.allclose(env.joints()[:5], start_pose(env.kin, env.table_z, 0.144), atol=0.06)
    assert np.allclose(env.joints()[:5], practised_from[:5], atol=0.06) and env.ee_pos()[2] - env.table_z > 0.144
    env.settle(0.3)
    assert np.linalg.norm(env.locate("can")[:2] - can["pos"]) < 0.005  # and the can was not touched on the way up


def test_touched_measures_from_when_the_last_touch_began():
    def trace(pos, touch):
        return dict(objects=dict(block=dict(pos=[[x, 0.0, 0.0] for x in pos], up=[1.0] * len(pos), arm_touch=touch)))

    still = trace([0.20] * 6, [0, 0, 1, 1, 0, 0])
    assert checks.touched(still, "block")["ok"]
    shoved = trace([0.20, 0.20, 0.21, 0.23, 0.24, 0.24], [0, 0, 1, 1, 0, 0])  # the touch itself moved it 4 cm
    assert not checks.touched(shoved, "block")["ok"]
    moved_then_touched = trace([0.20, 0.22, 0.24, 0.24, 0.24, 0.24, 0.24], [0, 1, 1, 0, 0, 1, 0])  # pushed 4 cm, let go, then touched
    out = checks.touched(moved_then_touched, "block")
    assert out["ok"] and out["value"] == 0.0
    assert not checks.touched(trace([0.20] * 4, [0, 0, 0, 0]), "block")["ok"]  # never touched


# ---- disturbances, and check-and-retry -------------------------------------------------------------
def _run(config, check, **env):
    sim = TaskSim([BLOCK], table_z=TZ, **env)
    sim.reset(config)
    result = P.run_plan(sim, PICK, check=check)
    sim.settle()
    return sim, result, sim.judge(GOAL)


def _calm():
    sim = TaskSim([BLOCK], table_z=TZ)
    config = sim.nominal_config()
    sim, result, out = _run(config, False)
    return config, A._timing(sim.trace)["block"], out


def test_disturbances_are_off_by_default_and_reproducible():
    config, timing, out = _calm()
    assert out["success"] and timing["first_touch"] > 20 and timing["carried"] > 20
    sim, result, _ = _run(config, False)
    assert sim.trace["disturbance"] is None and result.data["retries"] == 0 and "start" not in sim.trace["objects"]["block"]
    # the same generator seed gives the same disturbance, and the same disturbed run
    a = sim.sample_disturbance(np.random.default_rng(5), "nudge", "block", timing["first_touch"], config)
    b = sim.sample_disturbance(np.random.default_rng(5), "nudge", "block", timing["first_touch"], config)
    assert a == b and 0 <= a["at_step"] < timing["first_touch"] and 0.01 <= np.linalg.norm(a["shift"]) <= 0.04
    assert sim.sample_disturbance(np.random.default_rng(6), "nudge", "block", timing["first_touch"], config) != a
    ends = []
    for _ in range(2):
        sim, _, _ = _run(dict(config, disturb=a), False)
        assert sim.trace["disturbance"]["applied"] and sim.trace["disturbance"]["step"] == max(a["at_step"], 1)
        ends.append(sim.trace["objects"]["block"]["pos"][-1])
    assert ends[0] == ends[1]
    # after a nudge the checks measure from where it left the block
    assert np.allclose(np.subtract(sim.trace["objects"]["block"]["start"][:2], config["objects"]["block"]["xy"]), a["shift"], atol=1e-6)


def test_a_nudged_block_is_missed_as_written_and_fetched_with_checks():
    config, timing, _ = _calm()
    nudge = dict(kind="nudge", object="block", at_step=timing["first_touch"] - 8, shift=[0.03, 0.02])  # late: the arm is already over it
    _, result, out = _run(dict(config, disturb=nudge), False)
    assert result.success and not out["success"]  # every step ran, on thin air
    sim, result, out = _run(dict(config, disturb=nudge), True, occlusion=True)
    assert result.data["retries"] == 1 and result.data["events"][0]["kind"] == "empty"
    assert out["success"] and out["arm_table_contacts"] == 0, (out, result.message)
    # an early nudge is seen from afar, before the jaws get there
    early = dict(nudge, at_step=5)
    sim, result, out = _run(dict(config, disturb=early), True, occlusion=True)
    assert [e["kind"] for e in result.data["events"]] == ["moved"] and out["success"], (out, result.data["events"])
    # with checks on and nothing disturbed, the plan runs as it always did
    sim, result, out = _run(config, True, occlusion=True)
    assert result.data["retries"] == 0 and out["success"]


def test_a_dropped_block_is_picked_up_again_and_still_taken_to_the_same_place():
    config, timing, _ = _calm()
    drop = dict(kind="drop", object="block", after_steps=timing["carried"] // 2)
    sim, result, out = _run(dict(config, disturb=drop), False)
    assert sim.trace["disturbance"]["applied"] and not out["success"]
    sim, result, out = _run(dict(config, disturb=drop), True, occlusion=True)
    assert "dropped" in [e["kind"] for e in result.data["events"]] and 1 <= result.data["retries"] <= P.MAX_RETRIES
    assert out["success"], (out, result.message, result.data["events"])  # "6 cm to the right" is still measured from where it first lay


def test_the_arm_hides_what_is_under_it_from_the_checks():
    block = dict(BLOCK, pos=[0.24, -0.08])
    sim = TaskSim([block], table_z=TZ, occlusion=True)
    sim.reset(sim.nominal_config())
    assert sim.can_see("block")
    P.run_plan(sim, {"steps": PICK["steps"][:4]})  # the gripper is now down over the block
    assert not sim.can_see("block")
    plain = TaskSim([block], table_z=TZ)  # without the occlusion model everything is seen
    plain.reset(plain.nominal_config())
    P.run_plan(plain, {"steps": PICK["steps"][:4]})
    assert plain.can_see("block")


def test_checks_give_up_cleanly_after_the_retry_limit():
    sim = TaskSim([BLOCK], table_z=TZ)
    sim.reset(sim.nominal_config())
    # the jaws are told to close on the block from 6 cm above it: nothing is ever between them
    plan = {"steps": [PICK["steps"][0], PICK["steps"][1], {"do": "move", "to": {"at": "block", "part": "top", "up_cm": 6}, "path": "over"}, {"do": "close"}]}
    result = P.run_plan(sim, plan, check=True)
    assert not result.success and "gave up after 3 retries" in result.message and result.data["retries"] == P.MAX_RETRIES
    assert sim.trace["arm_table_contacts"] == 0 and sim.trace["shim_rejections"] == 0


@pytest.mark.parametrize("true_cm, told_cm", [(15.6, 12.0), (12.2, 14.5)])
def test_a_height_is_felt_for_when_the_guess_is_wrong(true_cm, told_cm):
    from rocky.skills.registry import run_skill

    env = TaskSim([dict(name="can", shape="cylinder", size=[0.029, true_cm / 200], pos=[0.22, 0.07])], table_z=TZ, max_joint_speed=0.4, control_dt=1 / 30)
    config = env.nominal_config()
    config["objects"]["can"]["seen_size"] = [1, 1, told_cm / true_cm]  # what the skill is told
    env.reset(config)
    assert abs(2 * env.object_spec("can").half_height - told_cm / 100) < 1e-6
    start = env.data.qpos[env._adr["can"][0]: env._adr["can"][0] + 2].copy()
    assert run_skill(env, "ready", {"above": 0.18}).success
    result = run_skill(env, "measure_height", {"object": "can"})
    assert result.success, result.message
    assert abs(result.data["height_m"] - true_cm / 100) < 0.004
    assert abs(2 * env.object_spec("can").half_height - result.data["height_m"]) < 1e-6  # and the skill is told so from then on
    moved = np.linalg.norm(env.data.qpos[env._adr["can"][0]: env._adr["can"][0] + 2] - start)
    assert moved < 0.005 and env.trace["objects"]["can"]["up"][-1] > 0.99
    assert env.shim.rejections == 0 and env.trace["arm_table_contacts"] == 0
