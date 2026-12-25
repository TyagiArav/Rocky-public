import json

import gymnasium as gym
import numpy as np
import pytest

import rocky.sim  # noqa: F401
from rocky.brain import curiosity
from rocky.brain.command import declarations
from rocky.io.backends import SimBackend
from rocky.learn.evaluate import make_configs
from rocky.sim.scene import ObjectSpec, SceneSpec
from rocky.skills import learned, run_skill
from rocky.skills.library import SkillLibrary

CAN = ObjectSpec(name="can", shape="cylinder", size=(0.02, 0.03), pos=(0.22, 0.0))


@pytest.mark.parametrize("shape", ["box", "cylinder", "sphere"])
def test_env_builds_each_shape_with_bounding_box_sizes(shape):
    ranges = [[0.015, 0.02], [0.02, 0.025], [0.03, 0.035]]
    env = gym.make("RockyPush-v0", object_shape=shape, randomization=dict(block_half_size=ranges))
    obs, info = env.reset(seed=0)
    h = info["config"]["block_half_size"]
    assert obs.shape == (32,) and ranges[0][0] <= h[0] <= ranges[0][1]
    if shape == "box":
        assert ranges[1][0] <= h[1] <= ranges[1][1] and ranges[2][0] <= h[2] <= ranges[2][1]
    if shape == "cylinder":
        assert h[0] == h[1] and ranges[2][0] <= h[2] <= ranges[2][1]
    if shape == "sphere":
        assert h[0] == h[1] == h[2]
    u = env.unwrapped
    np.testing.assert_allclose(u.state()["block_size"], h)
    assert abs(u.state()["block_pos"][2] - h[2]) < 1e-6  # resting on the table
    for _ in range(5):
        obs, *_ = env.step(env.action_space.sample())
    assert np.all(np.isfinite(obs))
    env.close()


def test_size_ranges_and_task():
    r = curiosity.size_ranges((0.02, 0.02, 0.058))
    assert r[0] == [0.015, 0.025] and r[2][1] == 0.06  # clipped to the scene limit
    kw = curiosity.task_for(CAN)
    assert kw["object_shape"] == "cylinder" and kw["max_joint_speed"] == 1.0
    assert make_configs(2, 1, env_kwargs=kw)[0]["block_half_size"][0] <= 0.025


def _tiny_policy(tmp_path, env_kwargs):
    from stable_baselines3 import SAC

    env = gym.make("RockyPush-v0", **env_kwargs)
    model = SAC("MlpPolicy", env, seed=0, device="cpu", policy_kwargs=dict(net_arch=[16]))
    model.save(tmp_path / "tiny")
    env.close()
    return tmp_path / "tiny.zip"


def test_library_covers_and_finds(tmp_path):
    lib = SkillLibrary(tmp_path / "lib")
    assert lib.entries() == [] and lib.find("cylinder", CAN.aabb) is None
    kw = curiosity.task_for(CAN)
    policy = _tiny_policy(tmp_path, kw)
    lib.add("push_can", policy, "cylinder", [0.015, 0.015, 0.0225], [0.025, 0.025, 0.0375], kw, 0.7)
    assert lib.find("cylinder", CAN.aabb)["name"] == "push_can"
    assert lib.find("box", (0.02, 0.02, 0.03)) is None  # same size, different shape
    assert lib.find("cylinder", (0.03, 0.03, 0.03)) is None  # too wide
    assert lib.unique_name("push_can") == "push_can_2"
    # a skill is used only on a table at the height it trained at
    assert lib.find("cylinder", CAN.aabb, table_z=-0.042) is None
    lib.add("push_can_low", policy, "cylinder", [0.015, 0.015, 0.0225], [0.025, 0.025, 0.0375], dict(kw, table_z=-0.042), 0.9)
    assert lib.find("cylinder", CAN.aabb, table_z=-0.042)["name"] == "push_can_low"
    assert lib.find("cylinder", CAN.aabb)["name"] == "push_can"
    with pytest.raises(ValueError):
        lib.add("push_can", policy, "cylinder", [0, 0, 0], [1, 1, 1], kw, 0.5)
    f = curiosity.familiarity(SceneSpec(objects=[CAN, ObjectSpec(name="ball", shape="sphere", size=(0.02,), pos=(0.3, 0.1))]), lib)
    assert [o["skill"] for o in f] == ["push_can", None]


def test_push_learned_runs_through_the_shim(tmp_path, monkeypatch):
    lib = SkillLibrary(tmp_path / "lib")
    monkeypatch.setattr(learned, "LIBRARY", lib)
    robot = SimBackend(SceneSpec(objects=[CAN], target=(0.25, 0.08)))
    r = run_skill(robot, "push_learned", {"object": "can"})
    assert not r.success and "unfamiliar" in r.message
    assert "push_learned" not in {d["name"] for d in declarations(["can"])}
    assert "push_learned" in {d["name"] for d in declarations(["can"], learned=True)}

    kw = dict(curiosity.task_for(CAN), max_episode_steps=20)
    lib.add("push_can", _tiny_policy(tmp_path, kw), "cylinder", [0.015, 0.015, 0.02], [0.025, 0.025, 0.04], kw, 0.7)
    sent = []
    original = robot.shim.filter
    monkeypatch.setattr(robot.shim, "filter", lambda t, m: sent.append(1) or original(t, m))
    r = run_skill(robot, "push_learned", {"object": "can"})
    assert r.data["skill"] == "push_can" and "final_dist_m" in r.data  # an untrained policy; only the plumbing is checked
    assert len(sent) >= 20 and robot.shim.rejections == 0
    assert robot.shim.in_workspace(robot.ee_pos())
    r = run_skill(robot, "push_learned", {"object": "can", "to": [2.0, 0.0]})
    assert not r.success  # target outside the workspace is refused before any motion


def test_closest_skill_prefers_same_task_then_shape_then_size(tmp_path):
    lib = SkillLibrary(tmp_path / "lib")
    policy = tmp_path / "p.zip"
    policy.write_bytes(b"x")
    kw = curiosity.task_for(CAN)
    assert curiosity.closest_skill(lib, "cylinder", CAN.aabb, kw) is None
    lib.add("push_box", policy, "box", [0.015] * 3, [0.025] * 3, kw, 0.8)
    assert curiosity.closest_skill(lib, "cylinder", CAN.aabb, kw)["name"] == "push_box"  # another shape beats nothing
    lib.add("push_big_can", policy, "cylinder", [0.03, 0.03, 0.03], [0.04, 0.04, 0.04], kw, 0.7)
    lib.add("push_small_can", policy, "cylinder", [0.015, 0.015, 0.025], [0.02, 0.02, 0.03], kw, 0.7)
    assert curiosity.closest_skill(lib, "cylinder", CAN.aabb, kw)["name"] == "push_small_can"
    assert curiosity.closest_skill(lib, "box", [0.02] * 3, kw)["name"] == "push_box"
    fast = dict(kw, max_joint_speed=1.5, max_episode_steps=100)  # a skill trained under other limits is not a start
    assert curiosity.closest_skill(lib, "cylinder", CAN.aabb, fast) is None


@pytest.mark.slow
def test_learn_object_trains_registers_then_transfers(tmp_path, monkeypatch):
    lib = SkillLibrary(tmp_path / "lib")
    logs = []
    rep = curiosity.learn_object(CAN, lib, steps=1500, min_success=0.0, runs_root=tmp_path / "runs", heldout_n=3, log=logs.append)
    assert rep["trained"]["steps"] == 1500 and rep["registered"]["learned_by"] == "training" and rep["trained"]["init_skill"] is None
    # eight copies step together, so the count is the next multiple of 8; no validation check before the end
    assert rep["trained"]["steps_trained"] == 1504 and not rep["trained"]["stopped_early"]
    assert lib.find("cylinder", CAN.aabb)["name"] == "push_can" and lib.policy_path(lib.get("push_can")).exists()
    bigger = ObjectSpec(name="tin", shape="cylinder", size=(0.028, 0.03), pos=(0.22, 0.0))
    assert lib.find("cylinder", bigger.aabb) is None
    rep = curiosity.learn_object(bigger, lib, steps=1500, min_success=0.0, runs_root=tmp_path / "runs", heldout_n=3, log=logs.append)
    assert rep["trained"] is None and rep["registered"]["learned_by"] == "transfer" and rep["tried"][0]["skill"] == "push_can"
    assert lib.find("cylinder", bigger.aabb)["name"] == "push_tin"
    # A skill that fails the bar is not registered.
    ball = ObjectSpec(name="ball", shape="sphere", size=(0.02,), pos=(0.22, 0.0))
    rep = curiosity.learn_object(ball, lib, steps=1500, min_success=1.01, runs_root=tmp_path / "runs", heldout_n=3, log=logs.append)
    assert rep["registered"] is None and lib.find("sphere", ball.aabb) is None
    assert rep["trained"]["init_skill"] == "push_can"  # no sphere skill, so it fine-tuned from the nearest one
    json.dumps(rep)
    # Fine-tuning continues from the library policy and is recorded on the new skill.
    wide = ObjectSpec(name="drum", shape="cylinder", size=(0.035, 0.03), pos=(0.22, 0.0))
    rep = curiosity.learn_object(wide, lib, steps=1500, min_success=0.0, runs_root=tmp_path / "runs", heldout_n=3,
                                 force_train=True, checkpoint_every=500, n_envs=2, update_ratio=0.5, log=logs.append)
    assert rep["trained"]["init_skill"] in ("push_can", "push_tin") and rep["registered"]["learned_by"] == "fine-tuning"
    run = tmp_path / "runs" / f"push_drum_seed0_1500_from_{rep['trained']['init_skill']}"
    assert json.loads((run / "config.json").read_text())["init_policy"].endswith("policy.zip")
    assert json.loads((run / "config.json").read_text())["n_envs"] == 2  # two simulation copies, on the fine-tuning path
    assert (run / "checkpoints" / "policy_1000.zip").exists()
    # Early stopping: with validation checks every 500 steps and a stop level any policy passes, the run ends at the first.
    import yaml

    cfg = yaml.safe_load((curiosity.REPO / curiosity.BASE_CONFIG).read_text())
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(dict(cfg, eval_every=500, eval_episodes=2)))
    monkeypatch.setattr(curiosity, "BASE_CONFIG", str(tmp_path / "base.yaml"))
    slab = ObjectSpec(name="slab", shape="box", size=(0.02, 0.02, 0.02), pos=(0.22, 0.0))
    kw = dict(steps=1500, min_success=0.0, runs_root=tmp_path / "runs", heldout_n=3, fine_tune=False, log=logs.append)
    rep = curiosity.learn_object(slab, lib, stop_margin=0.0, stop_confirm_episodes=3, **kw)
    assert rep["trained"]["steps"] == 1500 and rep["trained"]["steps_trained"] == 504 and rep["trained"]["stopped_early"]
    assert rep["registered"]["steps"] == 504 and "  stopped early at 504 of 1,500 steps" in logs
    stopped = json.loads((tmp_path / "runs" / "push_slab_seed0_1500" / "early_stop.json").read_text())
    assert stopped["stop_at"] == 0.0 and stopped["trigger"] == 0.0 and stopped["confirmations"][0]["episodes"] == 3
    lib2 = SkillLibrary(tmp_path / "lib2")
    assert curiosity.learn_object(slab, lib2, **kw)["trained"]["steps_trained"] == 504  # the finished run is reused
    with pytest.raises(RuntimeError, match="stopped early"):  # but not passed off as a full-budget run
        curiosity.learn_object(slab, SkillLibrary(tmp_path / "lib3"), early_stop=False, **kw)


@pytest.mark.slow
def test_failed_policy_gets_one_reward_revision_for_tipping(tmp_path, monkeypatch):
    from datetime import datetime

    from rocky.brain.gemini import GeminiClient
    from rocky.learn import reward_loop

    revised = (curiosity.REPO / curiosity.DEFAULT_REWARD).read_text() + "\n# revised\n"
    seen = []

    def transport(model, system, prompt, media, options):
        seen.append(dict(prompt=prompt, media=[m.mime_type for m in media]))
        return dict(text=f"```python\n{revised}```\nKeeps it upright.", input_tokens=2000, output_tokens=400, function_calls=[])

    client = GeminiClient({"reward": "cheap"}, {"cheap": {"input": 1.0, "output": 4.0}}, 10.0, tmp_path / "logs", "auto",
                          transport=transport, clock=lambda: datetime(2026, 11, 23, 12))
    real = reward_loop.diagnose

    def tipping(policy, configs, env_kwargs=None):  # an untrained policy never touches the can; say it tipped it
        assert len(configs) == curiosity.DIAGNOSIS_N
        d = real(policy, configs[:3], env_kwargs)
        return dict(d, failures={"tipped": 3}, problem="tipping", problem_setups=[0, 1])

    monkeypatch.setattr(reward_loop, "diagnose", tipping)
    rep = curiosity.learn_object(CAN, SkillLibrary(tmp_path / "lib"), steps=1500, min_success=1.01, runs_root=tmp_path / "runs",
                                 heldout_n=3, client=client, rewards_dir=tmp_path / "rewards", log=lambda m: None)
    assert len(rep["revisions"]) == 1
    rev = rep["revisions"][0]
    assert rev["diagnosis"]["problem"] == "tipping" and rev["saw_clips"] == 2 and seen[0]["media"] == ["video/mp4"]
    assert "tips the block over" in seen[0]["prompt"] and "upright cylinder" in seen[0]["prompt"]
    assert (tmp_path / "rewards" / "push_can_rev1_tipping.py").read_text() == revised
    assert rev["trained"]["reward_file"].endswith("push_can_rev1_tipping.py") and rev["trained"]["run_dir"].endswith("_rev1_tipping")
    assert rep["trained"]["reward_file"] == curiosity.DEFAULT_REWARD and rep["registered"] is None
    json.dumps(rep)


class _Policy:
    """A policy that always asks for the same joint motion."""

    def __init__(self, *action):
        self.action = np.array(action or [0.0] * 5)

    def predict(self, obs, deterministic=True):
        return self.action, None


def test_a_watched_push_ends_when_the_object_is_near_or_has_been_pushed_far_without_a_view_of_it():
    """On a real arm the camera loses the object under the arm, so a push is cut short for a clear look."""
    robot = SimBackend()
    robot.camera_sees_objects = True  # as the real backend says of itself
    name = robot.object_names()[0]
    half = np.array([0.02, 0.02, 0.05])
    run = lambda policy=_Policy(), steps=12, target=(0.3, 0.1): learned.run_push_policy(robot, policy, name, target, half, steps)
    assert run(steps=4) == "steps"  # in view the whole time (the sim always sees it), and far from the target
    assert run(target=robot.locate(name)[:2]) == "near"  # placed by the camera at the target: stop there
    robot.object_seen_at = lambda n: 1.0  # the camera never places it again, as when the arm covers it
    learned._go_home(robot, float(robot.shim.limits.joint_low[-1]))
    beside = np.array([*robot.ee_pos()[:2], 0.05]) - [0.012, 0.05, 0.0]  # to the side the sweep below goes, a little way back along the jaw
    locate, robot.locate = robot.locate, lambda n: beside
    assert run() == "steps"  # unseen and beside the jaw, but the tip is not moving: nothing has been pushed
    start = robot.ee_pos()
    assert run(_Policy(1.0, 0, 0, 0, 0), steps=60) == "blind"  # sweeping into it, unseen: it is reckoned pushed along
    swept = np.linalg.norm(robot.ee_pos()[:2] - start[:2])
    assert learned.BLIND_TRAVEL_M < swept < learned.BLIND_TRAVEL_M + 0.06  # up to it, then BLIND_TRAVEL_M with it
    robot.locate = lambda n: beside + [0.0, 0.2, 0.0]  # unseen, and the sweep goes away from it
    assert run(_Policy(1.0, 0, 0, 0, 0), steps=9) == "steps"
    robot.locate = locate
    robot.stop()
    assert run() == "stopped"


def test_the_loop_learns_and_looks_up_skills_for_the_height_of_the_table(tmp_path):
    from types import SimpleNamespace

    real_table = -0.042
    lib = SkillLibrary(tmp_path / "lib")
    policy = tmp_path / "p.zip"
    policy.write_bytes(b"x")
    flat, low = curiosity.task_for(CAN), curiosity.task_for(CAN, real_table)
    assert "table_z" not in flat and low["table_z"] == real_table
    ranges = flat["randomization"]["block_half_size"]
    cover = dict(shape="cylinder", half_size_low=[r[0] for r in ranges], half_size_high=[r[1] for r in ranges])
    spec = SimpleNamespace(objects=[CAN])
    lib.add("push_can", policy, env_kwargs=flat, heldout_success=0.9, **cover)
    assert curiosity.familiarity(spec, lib)[0]["skill"] == "push_can"
    assert curiosity.familiarity(spec, lib, real_table)[0]["skill"] is None  # so the loop learns it for this table
    assert curiosity.closest_skill(lib, "cylinder", CAN.aabb, low) is None
    lib.add("push_can_low", policy, env_kwargs=low, heldout_success=0.8, **cover)
    assert curiosity.familiarity(spec, lib, real_table)[0]["skill"] == "push_can_low"
    assert lib.find("cylinder", CAN.aabb, table_z=real_table)["name"] == "push_can_low"  # how the real arm looks it up
    assert curiosity.closest_skill(lib, "cylinder", CAN.aabb, low)["name"] == "push_can_low"


def test_learn_object_registers_the_skill_for_the_table_it_was_given(tmp_path, monkeypatch):
    lib = SkillLibrary(tmp_path / "lib")
    seen = []

    def train(run_dir, env_kwargs, *a, **k):
        seen.append(env_kwargs)
        run_dir.mkdir(parents=True)
        (run_dir / "policy.zip").write_bytes(b"x")
        return run_dir / "policy.zip"

    def score(policy, configs, env_kwargs):
        seen.append(env_kwargs)
        return dict(success_rate=0.9, mean_final_dist_cm=1.0, n=3)

    monkeypatch.setattr(curiosity, "train", train)
    monkeypatch.setattr(curiosity, "_score", score)
    curiosity.learn_object(CAN, lib, steps=1500, runs_root=tmp_path / "runs", heldout_n=3, table_z=-0.042, log=lambda m: None)
    assert [k["table_z"] for k in seen] == [-0.042, -0.042]
    assert lib.find("cylinder", CAN.aabb, table_z=-0.042) and lib.find("cylinder", CAN.aabb) is None
