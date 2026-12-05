import gymnasium as gym
import numpy as np
import pytest

import rocky.sim  # noqa: F401  registers RockyPush-v0
from rocky.sim import rewards
from rocky.sim.push_env import WORKSPACE_HIGH, WORKSPACE_LOW
from rocky.sim.rewards import manual_push_reward, push_success


@pytest.fixture(scope="module")
def env():
    e = gym.make("RockyPush-v0")
    yield e
    e.close()


def test_spaces_and_time_limit(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (32,) and obs.dtype == np.float32
    assert env.action_space.shape == (5,)
    for i in range(100):
        obs, r, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(r) and np.all(np.isfinite(obs)) and not terminated
    assert truncated and i == 99
    assert set(info) >= {"is_success", "block_target_dist", "shim_rejected"}


def test_same_seed_same_episode(env):
    def rollout():
        obs, _ = env.reset(seed=7)
        rng = np.random.default_rng(0)
        out = [obs]
        for _ in range(30):
            out.append(env.step(rng.uniform(-1, 1, 5))[0])
        return np.array(out)

    np.testing.assert_array_equal(rollout(), rollout())


def test_resets_randomize_block_and_target(env):
    cfgs = [env.reset(seed=s)[1]["config"] for s in range(20)]
    for key in ("block_mass", "friction"):
        assert len({round(c[key], 6) for c in cfgs}) == 20
    for c in cfgs:
        d = np.linalg.norm(np.subtract(c["target_xy"], c["block_xy"]))
        assert 0.05 <= d <= 0.15
        assert all(0.0125 <= s <= 0.025 for s in c["block_half_size"])


def test_pinned_config_is_applied_exactly(env):
    cfg = dict(block_xy=[0.2, 0.05], target_xy=[0.26, -0.02], block_yaw=0.3,
               block_half_size=[0.02, 0.015, 0.0175], block_mass=0.07, friction=0.5,
               home_noise=[0.0] * 5)
    env.reset(options={"config": cfg})
    u = env.unwrapped
    s = u.state()
    np.testing.assert_allclose(s["block_pos"], [0.2, 0.05, 0.0175], atol=1e-9)
    np.testing.assert_allclose(s["target_pos"][:2], [0.26, -0.02])
    np.testing.assert_allclose(u.model.geom("block_geom").size, cfg["block_half_size"])
    assert u.model.body("block").mass[0] == pytest.approx(0.07)
    assert u.model.geom("block_geom").friction[0] == pytest.approx(0.5)


def test_block_rests_on_table_when_arm_is_idle(env):
    env.reset(seed=3)
    start = env.unwrapped.state()["block_pos"]
    for _ in range(40):
        env.step(np.zeros(5))
    np.testing.assert_allclose(env.unwrapped.state()["block_pos"], start, atol=1e-3)


def test_actions_go_through_the_shim_and_stay_in_bounds(env):
    env.reset(seed=1)
    u = env.unwrapped
    lim = u.shim.limits
    rng = np.random.default_rng(1)
    prev = u.data.ctrl[u.act].copy()
    for _ in range(300):
        env.step(rng.choice([-1.0, 1.0], 5))  # hardest possible actions
        cmd = u.data.ctrl[u.act].copy()
        np.testing.assert_array_equal(cmd, u.shim.last_command)
        assert np.all(cmd >= lim.joint_low) and np.all(cmd <= lim.joint_high)
        assert np.all(np.abs(cmd - prev) <= u.shim.max_step() + 1e-9)
        ee = u.kin.fk(cmd)
        assert np.all(ee >= WORKSPACE_LOW - 1e-9) and np.all(ee <= WORKSPACE_HIGH + 1e-9)
        prev = cmd


def test_success_check_is_planar_distance_only():
    assert push_success([0.2, 0.0, 0.02], [0.2, 0.019, 0.5])
    assert not push_success([0.2, 0.0, 0.02], [0.2, 0.021, 0.02])
    assert push_success([0.2, 0.0, 0.02], [0.23, 0.0, 0.02], threshold=0.03)


def test_success_does_not_depend_on_the_reward(env):
    """A reward that lies about success must not change is_success."""
    liar = gym.make("RockyPush-v0", reward_fn=lambda s: 1e6)
    for e in (env, liar):
        e.reset(seed=5)
    rng = np.random.default_rng(5)
    for _ in range(50):
        a = rng.uniform(-1, 1, 5)
        i1, i2 = env.step(a)[4], liar.step(a)[4]
        assert i1["is_success"] == i2["is_success"]
        assert i1["block_target_dist"] == i2["block_target_dist"]
    liar.close()
    assert "reward" not in rewards.push_success.__code__.co_names


def test_success_reported_when_block_is_on_target(env):
    cfg = dict(block_xy=[0.25, 0.0], target_xy=[0.25, 0.015], block_yaw=0.0,
               block_half_size=[0.02] * 3, block_mass=0.05, friction=0.6, home_noise=[0.0] * 5)
    env.reset(options={"config": cfg})
    assert env.step(np.zeros(5))[4]["is_success"]
    cfg["target_xy"] = [0.25, 0.08]
    env.reset(options={"config": cfg})
    assert not env.step(np.zeros(5))[4]["is_success"]


def test_manual_reward_prefers_block_near_target_and_gripper_behind_block():
    base = dict(block_size=np.full(3, 0.02), target_pos=np.array([0.3, 0.0, 0.02]))
    far = manual_push_reward({**base, "block_pos": np.array([0.2, 0.0, 0.02]), "ee_pos": np.array([0.16, 0.0, 0.02])})
    near = manual_push_reward({**base, "block_pos": np.array([0.28, 0.0, 0.02]), "ee_pos": np.array([0.24, 0.0, 0.02])})
    done = manual_push_reward({**base, "block_pos": np.array([0.3, 0.0, 0.02]), "ee_pos": np.array([0.26, 0.0, 0.02])})
    wrong_side = manual_push_reward({**base, "block_pos": np.array([0.2, 0.0, 0.02]), "ee_pos": np.array([0.24, 0.0, 0.02])})
    assert done > near > far > wrong_side


def test_render_returns_an_image():
    e = gym.make("RockyPush-v0", render_mode="rgb_array")
    e.reset(seed=0)
    img = e.render()
    assert img.shape == (480, 640, 3) and img.std() > 5
    e.close()


def test_a_lowered_table_moves_the_block_the_home_pose_and_the_floor():
    low = gym.make("RockyPush-v0", table_z=-0.042).unwrapped
    flat = gym.make("RockyPush-v0").unwrapped
    cfg = flat.sample_config(np.random.default_rng(0))
    for e in (low, flat):
        e.reset(seed=0, options=dict(config=dict(cfg, home_noise=[0.0] * 5)))
    assert low.sample_config(np.random.default_rng(0)) == cfg  # the same setups at either height
    assert np.allclose(low.state()["block_pos"] - flat.state()["block_pos"], [0, 0, -0.042], atol=1e-6)
    assert np.allclose(low.state()["target_pos"] - flat.state()["target_pos"], [0, 0, -0.042])
    assert np.allclose(low.state()["ee_pos"] - flat.state()["ee_pos"], [0, 0, -0.042], atol=3e-3)
    assert np.isclose(low.shim.limits.workspace_low[2] - flat.shim.limits.workspace_low[2], -0.042)
    for _ in range(20):
        low.step(np.zeros(5))
    assert abs(low.state()["block_pos"][2] - (-0.042 + cfg["block_half_size"][2])) < 2e-3  # rests on the lowered table
