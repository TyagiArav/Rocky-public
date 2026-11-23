import json
from datetime import datetime

import numpy as np
import pytest
import yaml

from rocky.brain.gemini import GeminiClient
from rocky.learn.evaluate import make_configs
from rocky.learn.experiment import REPO, Experiment
from rocky.learn.reward_io import compile_reward, load_reward
from rocky.learn.reward_loop import (diagnose, extract_code, failure_clips, feedback, format_feedback, object_text,
                                     oneshot_prompt, problem_prompt, revision_prompt, rollouts, task_text, write_reward)
from rocky.learn.sandbox import sample_states

GOOD = '''import numpy as np

def components(state):
    d = float(np.linalg.norm(state["block_pos"][:2] - state["target_pos"][:2]))
    g = float(np.linalg.norm(state["ee_pos"] - state["block_pos"]))
    return {"block": -10.0 * d, "gripper": -2.0 * g}

def reward(state):
    return float(sum(components(state).values()))
'''
BAD = "import os\ndef reward(state):\n    return 0.0\n"


class Scripted:
    """Fake Gemini: replies come from a list; prompts and media are recorded."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, model, system, prompt, media, options):
        self.seen.append(dict(model=model, prompt=prompt, media=[m.mime_type for m in media]))
        text = self.replies.pop(0) if self.replies else f"```python\n{GOOD}```\nSame again."
        return dict(text=text, input_tokens=2000, output_tokens=400, function_calls=[])


def client(tmp_path, replies=()):
    t = Scripted(replies)
    c = GeminiClient({"reward": "cheap"}, {"cheap": {"input": 1.0, "output": 4.0}}, 10.0, tmp_path / "logs", "auto",
                     transport=t, clock=lambda: datetime(2026, 11, 11, 12))
    return c, t


@pytest.fixture(scope="module")
def states():
    return sample_states(40, seed=2)


def test_prompt_states_the_interface_and_task():
    p = oneshot_prompt()
    for needle in ("def reward(state)", "def components(state)", "ee_pos", "block_pos", "target_pos", "2 cm",
                   "import only math and numpy"):
        assert needle in p


def test_extract_code_takes_the_last_python_block():
    assert extract_code("text\n```python\na = 1\n```\nmore\n```python\nb = 2\n```\nbye") == "b = 2\n"
    assert extract_code("def reward(state):\n    return 0.0") == "def reward(state):\n    return 0.0\n"


def test_write_reward_validates_and_returns_source(tmp_path, states):
    c, t = client(tmp_path, [f"Here you go.\n```python\n{GOOD}```\nDistance terms."])
    w = write_reward(c, oneshot_prompt(), tag="t", states=states)
    assert w.ok and w.validation_failures == 0 and w.cost_usd > 0
    assert compile_reward(w.source).components is not None
    assert w.reasoning == "Distance terms."


def test_rejected_code_is_sent_back_with_the_errors(tmp_path, states):
    c, t = client(tmp_path, [f"```python\n{BAD}```", f"```python\n{GOOD}```"])
    w = write_reward(c, oneshot_prompt(), tag="t", states=states)
    assert w.ok and w.validation_failures == 1 and len(t.seen) == 2
    assert "rejected by the validator" in t.seen[1]["prompt"] and "import of 'os'" in t.seen[1]["prompt"]


def test_gives_up_after_repeated_failures(tmp_path, states):
    c, t = client(tmp_path, [f"```python\n{BAD}```"] * 3)
    w = write_reward(c, oneshot_prompt(), tag="t", states=states)
    assert not w.ok and w.validation_failures == 3 and len(t.seen) == 3


def test_feedback_numbers_and_clip(tmp_path):
    (tmp_path / "progress.csv").write_text(
        "steps,wall_s,success_rate,mean_final_dist_m,mean_return,train_success_rate\n1000,3,0.1,0.08,-90.0,0.0\n")
    rng = np.random.default_rng(0)
    eps = rollouts(lambda o: rng.uniform(-1, 1, 5), compile_reward(GOOD), make_configs(3, 5), record=True)
    fb = feedback(tmp_path, eps)
    assert fb["n_episodes"] == 3 and set(fb["components"]) == {"block", "gripper"}
    assert sum(c["share_of_return"] for c in fb["components"].values()) == pytest.approx(1.0)
    text = format_feedback(fb, 1000)
    assert "Success rate" in text and "1000, 0.10, 8.0, -90.0" in text and "block:" in text
    clip, n = failure_clips(eps)
    assert n == sum(not e["success"] for e in eps) and clip[4:8] == b"ftyp"
    prompt = revision_prompt([dict(source=GOOD, feedback_text=text)], with_video=True, n_clips=n)
    assert "--- Reward 1 ---" in prompt and GOOD.strip() in prompt and "attached video" in prompt


@pytest.mark.slow
def test_runner_runs_all_conditions_and_resumes(tmp_path):
    base = yaml.safe_load((REPO / "experiments/configs/push_manual.yaml").read_text())
    base["sac"].update(learning_starts=200, buffer_size=5000)
    base.update(eval_every=600, eval_episodes=3)
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(base))
    cfg = dict(name="t", base_config=str(base_path), seeds=[0, 1], full_steps=600, revision_steps=600, revisions=1,
               judge_seeds=2, feedback_episodes=3, success_threshold=0.5, parallel=6,
               conditions=["A_manual", "B_oneshot", "C_iter_numbers", "D_iter_video"])
    c, t = client(tmp_path)
    exp = Experiment(cfg, c, results_root=tmp_path / "results", runs_root=tmp_path / "runs")
    out = exp.run()
    by = {s["condition"]: s for s in out["conditions"]}
    assert set(by) == set(cfg["conditions"])
    for s in by.values():
        assert len(s["heldout_success_per_seed"]) == 2 and 0 <= s["heldout_success_mean"] <= 1
    assert by["A_manual"]["gemini_cost_usd"] == 0 and by["B_oneshot"]["gemini_cost_usd"] > 0
    assert by["C_iter_numbers"]["revision_steps_spent"] == 2400  # reward_0 and reward_1, two short runs each
    assert [len(j["runs"]) for j in by["C_iter_numbers"]["judged"]] == [2, 2]
    assert (tmp_path / "runs/t/C_iter_numbers/revision0_s1/policy.zip").exists()
    # D judges the same starting reward on the same seeds, so it copies C's runs instead of retraining
    assert "C_iter_numbers/revision0_s1" in (tmp_path / "runs/t/D_iter_video/revision0_s1/reused_from.txt").read_text()
    assert len(by["D_iter_video"]["judged"]) == 2
    res = tmp_path / "results" / "t"
    assert (res / "summary.md").exists() and (res / "B_oneshot/rewards/reward_0.py").exists()
    assert (res / "C_iter_numbers/rewards/reward_1.py").exists() and (res / "A_manual/seed1.json").exists()
    # one-shot call, one numbers-only revision, one revision with video: same model every time
    assert len(t.seen) == 3 and {s["model"] for s in t.seen} == {"cheap"}
    assert [s["media"] for s in t.seen] == [[], [], ["video/mp4"]]
    assert "Learning curve" in t.seen[1]["prompt"] and "Reward components" in t.seen[1]["prompt"]
    assert "trained 2 policies from scratch with different random seeds" in t.seen[1]["prompt"]

    # resuming: nothing retrains, nothing is asked again, results are identical
    c2, t2 = client(tmp_path)
    exp2 = Experiment(cfg, c2, results_root=tmp_path / "results", runs_root=tmp_path / "runs")
    exp2.train = lambda jobs: [(_ for _ in ()).throw(AssertionError("retrained")) for j in jobs
                               if not (j["run_dir"] / "policy.zip").exists()]
    out2 = exp2.run()
    assert t2.seen == [] and json.dumps(out2, sort_keys=True) == json.dumps(out, sort_keys=True)


CAN_TASK = dict(object_shape="cylinder", randomization=dict(block_half_size=[[0.015, 0.025], [0.015, 0.025], [0.0225, 0.0375]]),
                max_joint_speed=1.0, max_episode_steps=30)


def test_task_text_names_the_object_and_keeps_the_experiment_wording():
    assert "(a box with half-extents 1.25 to 2.5 cm, mass 20 to 150 g" in task_text()  # logged prompts replay by this text
    assert object_text(CAN_TASK).startswith("an upright cylinder, like a can, with radius 1.5 to 2.5 cm and half-height 2.2 to 3.8 cm")
    assert "a ball with radius 2.0 to 3.0 cm" in object_text(dict(object_shape="sphere", randomization=dict(block_half_size=(0.02, 0.03))))
    assert "cylinder" in task_text(150, CAN_TASK) and "150 control steps" in task_text(150, CAN_TASK)


def test_diagnose_finds_tipping_and_the_prompt_reports_it():
    configs = make_configs(6, 3, env_kwargs=CAN_TASK)
    d = diagnose(lambda obs: np.zeros(5, dtype=np.float32), configs, CAN_TASK)  # an arm that never moves
    assert d["n"] == 6 and d["success_rate"] == 0 and d["failures"] == {"never_moved": 6}
    assert d["problem"] == "not_pushing" and d["problem_setups"] == list(range(6))
    with pytest.raises(ValueError):
        problem_prompt(GOOD, dict(d, problem=None), 1000)

    tipped = dict(d, failures={"tipped": 4, "overshot": 2}, tilted_share=0.7, success_when_tilted=0.2, success_when_upright=0.9,
                  ended_tipped_share=0.6, median_steps_contact_to_tilt=5.0, median_dist_at_tilt_cm=5.5, problem="tipping")
    p = problem_prompt(GOOD, tipped, 400_000, 150, CAN_TASK, n_clips=2)
    for needle in ("upright cylinder", "- tipped: 4", "Success rate when it tilted: 20%", "stayed upright: 90%",
                   "5 control steps after the arm first touches", "block_quat", "2 evaluation episodes", GOOD.strip()):
        assert needle in p
    p = problem_prompt(GOOD + "# second\n", d, 300_000, 150, CAN_TASK, earlier=[dict(source=GOOD, diagnosis=tipped, train_steps=2_000_000)])
    assert p.index("Reward 1, trained for 2,000,000") < p.index("- tipped: 4") < p.index("Reward 2, trained for 300,000") < p.index("# second")
    assert "does not push the block" in p and "without bringing back the problems of the earlier rewards" in p
