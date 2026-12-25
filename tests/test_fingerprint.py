"""A finished run is reused only for the same reward code, settings and starting policy."""

import json

import pytest
import yaml

from rocky.brain import curiosity
from rocky.learn import experiment
from rocky.learn import fingerprint as fp
from rocky.learn.experiment import Experiment
from rocky.sim.scene import ObjectSpec


class FakeTraining:
    """Stands in for the training subprocess: writes a policy that names the reward it was made with."""

    def __init__(self):
        self.runs = 0

    def __call__(self, cmd, **kw):
        from pathlib import Path

        self.runs += 1
        run_dir = Path(cmd[cmd.index("--run-dir") + 1])
        cfg = yaml.safe_load((run_dir / "train_config.yaml").read_text())
        (run_dir / "policy.zip").write_text(f"{self.runs}: " + (curiosity.REPO / cfg["reward_file"]).read_text())
        (run_dir / "config.json").write_text(json.dumps(dict(cfg, seed=int(cmd[cmd.index("--seed") + 1]))))
        self.returncode = 0
        return self

    def poll(self):
        return 0


@pytest.fixture
def training(monkeypatch):
    fake = FakeTraining()
    monkeypatch.setattr(curiosity.subprocess, "run", fake)
    monkeypatch.setattr(experiment.subprocess, "Popen", fake)
    monkeypatch.setattr(experiment.time, "sleep", lambda s: None)
    return fake


def test_curiosity_retrains_when_the_reward_the_task_or_the_start_changes(tmp_path, training):
    reward, run = tmp_path / "r.py", tmp_path / "runs" / "push_can_seed0_1000"
    reward.write_text("one")
    can = ObjectSpec(name="can", shape="cylinder", size=(0.02, 0.03))
    task = curiosity.task_for(can)

    def train(task=task, **kw):
        return curiosity.train(run, task, str(reward), 1000, 0, **kw).read_text()

    assert train() == "1: one" and train() == "1: one" and training.runs == 1
    reward.write_text("two")
    assert train() == "2: two"
    assert (tmp_path / "runs" / "push_can_seed0_1000.old1" / "policy.zip").read_text() == "1: one"  # kept, not deleted
    assert train(curiosity.task_for(can, -0.042)) == "3: two"
    start = tmp_path / "start.zip"
    start.write_bytes(b"a")
    assert train(init_policy=start) == "4: two" and train(init_policy=start) == "4: two"
    start.write_bytes(b"b")
    assert train(init_policy=start) == "5: two"


def test_the_experiment_retrains_and_rescores_when_the_reward_is_edited(tmp_path, training, monkeypatch):
    reward = tmp_path / "r.py"
    reward.write_text("one")
    cfg = dict(name="t", base_config="experiments/configs/push_manual.yaml", parallel=2, success_threshold=0.5)
    exp = Experiment(cfg, results_root=tmp_path / "results", runs_root=tmp_path / "runs")
    monkeypatch.setattr(exp, "_policy", lambda run_dir: (run_dir / "policy.zip").read_text())
    monkeypatch.setattr(experiment, "evaluate", lambda policy, *a, **k: dict(success_rate=policy, mean_final_dist=0.0))
    monkeypatch.setattr(experiment, "read_curve", lambda run_dir: [])
    job = dict(exp._job("A/seed0", str(reward), 1000, 0), condition="A")

    def result():
        exp.train([job])
        return exp.score(job)["heldout_success"]

    assert result() == "1: one" and result() == "1: one" and training.runs == 1
    reward.write_text("two")
    assert result() == "2: two"
    reward.write_text("one")
    assert result() == "1: one" and training.runs == 2  # the first run was set aside and still fits


def test_a_run_from_before_fingerprints_is_judged_by_its_config_and_said_so(tmp_path):
    run, cfg, said = tmp_path / "run", dict(sac=dict(lr=1), reward_file="r.py"), []
    run.mkdir()
    (run / "policy.zip").write_bytes(b"x")
    (run / "train_config.yaml").write_text(yaml.safe_dump(cfg))
    assert fp.finished(run, "new", cfg, said.append) and "reward's code" in said[0]
    assert not fp.finished(run, "new", dict(cfg, sac=dict(lr=2)), said.append)
    assert not run.exists() and (tmp_path / "run.old1" / "policy.zip").exists()
