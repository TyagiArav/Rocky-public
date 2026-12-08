"""The learned-correction wrapper around a plan (rocky/learn/residual.py): with no shift it is the plan's own run."""
import numpy as np

from rocky.learn import residual as R
from rocky.sim.task_env import TaskSim

OBJECTS = [dict(name="box", shape="box", size=[0.04, 0.03, 0.015], pos=[0.25, -0.06], mass=[0.02, 0.08], friction=[0.4, 0.6]),
           dict(name="can", shape="cylinder", size=[0.033, 0.06], pos=[0.27, 0.09], mass=[0.01, 0.02], friction=[0.3, 0.5])]
ENTRY = dict(objects=OBJECTS, goal=[dict(check="near", object="box", of="can", cm=5.0), dict(check="undisturbed", object="can")],
             plan=dict(steps=[dict(do="push", object="box", to=dict(at="can", left_cm=-9.5))]))
KW = dict(objects=OBJECTS, table_z=-0.042, max_joint_speed=0.4, occlusion=True)


def _box(sim):
    return np.asarray(sim.trace["objects"]["box"]["pos"][-1])


def test_zero_shift_is_the_plan_itself():
    sim = TaskSim(**KW)
    config = sim.sample_config(np.random.default_rng(3))
    plain = R.run_with_policy(sim, ENTRY["plan"], ENTRY["goal"], config, None)
    end = _box(sim)
    zero = R.run_with_policy(sim, ENTRY["plan"], ENTRY["goal"], config, lambda obs: np.zeros(2))
    assert zero["seconds"] == plain["seconds"] and np.allclose(_box(sim), end, atol=1e-9)
    assert zero["decisions"] > 10 and zero["largest_shift_cm"] == 0.0


def test_a_shift_moves_the_tip_and_stays_inside_the_cap():
    sim = TaskSim(**KW)
    config = sim.sample_config(np.random.default_rng(3))
    seen = []

    def push_left(obs):
        assert obs.shape == (R.OBS_DIM,) and np.all(np.isfinite(obs))
        seen.append(obs)
        return np.array([0.0, 1.0])

    out = R.run_with_policy(sim, ENTRY["plan"], ENTRY["goal"], config, push_left)
    assert 0.5 < out["largest_shift_cm"] <= R.CAP_M * 100 + 1e-6
    assert len(seen) == out["decisions"]


def test_env_runs_an_episode_and_rewards_only_at_the_end():
    env = R.make_env(ENTRY, KW, seed=1)
    obs, _ = env.reset()
    rewards, done = [], False
    while not done:
        obs, r, done, _, info = env.step(np.zeros(2, dtype=np.float32))
        rewards.append(r)
    assert all(r == 0.0 for r in rewards[:-1]) and "is_success" in info
    assert rewards[-1] == float(info["result"]["success"]) + 0.5 * info["result"]["grade"]
    env.reset()  # a new episode can start, and one can be called off part-way
    env.step(np.zeros(2, dtype=np.float32))
    env.close()
