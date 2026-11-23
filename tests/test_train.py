import csv
import json

import pytest
import yaml

from rocky.learn import train
from rocky.learn.evaluate import VALIDATION_SEED, make_configs


def test_early_stop_rule_confirms_on_trigger_and_spaces_out_retries():
    stop = train.EarlyStop(stop_at=0.65, trigger=0.6, confirm_episodes=200, retry_after=3)
    assert stop.needed() == 130 and train.EarlyStop(0.65).trigger == pytest.approx(0.6)
    results = iter([(120, 200), (129, 200), (72, 150), (130, 200)])
    calls = []

    def confirm():
        calls.append(1)
        return next(results)

    def check(steps, routine):
        before = len(calls)
        return stop.check(steps, routine, confirm), len(calls) > before

    assert check(1, 0.55) == (False, False)  # below the trigger: no confirmation
    assert check(2, 0.60) == (False, True)  # at the trigger: confirmed, 120/200 fails
    assert check(3, 0.60) == (False, False)  # same routine score right after a failure: not repeated
    assert check(4, 0.50) == (False, False)
    assert check(5, 0.60) == (False, True)  # three evaluations later it is tried again, 129/200 fails
    assert check(6, 0.70) == (False, True)  # a higher routine score is confirmed at once
    assert check(7, 0.70) == (False, False)
    assert check(8, 0.75) == (True, True)  # 130/200 reaches the stop level
    assert stop.stopped_at == 8 and [c["passed"] for c in stop.confirmations] == [False, False, False, True]
    r = stop.report(8, 100)
    assert r["stopped_early"] and r["steps"] == 8 and "130/200" in r["reason"]
    json.dumps(r)
    never = train.EarlyStop(stop_at=0.65)
    assert not never.check(1, 0.2, confirm) and not never.report(100, 100)["stopped_early"]


def _config(tmp_path, **over):
    cfg = dict(env_id="RockyPush-v0", reward_file="experiments/rewards/manual.py", total_steps=1500, eval_every=500,
               eval_episodes=2, max_episode_steps=20,
               sac=dict(learning_rate=3e-4, buffer_size=2000, learning_starts=100, batch_size=32, gamma=0.98, tau=0.005,
                        train_freq=1, gradient_steps=1, net_arch=[16]), **over)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path / "cfg.yaml"


def _steps(run):
    with (run / "progress.csv").open() as f:
        return [int(row["steps"]) for row in csv.DictReader(f)]


@pytest.mark.slow
def test_training_stops_early_only_when_confirmed(tmp_path, capsys):
    from stable_baselines3 import SAC

    cfg = _config(tmp_path)
    base = ["--config", str(cfg), "--skip-benchmark", "--checkpoint-every", "500"]
    # Off by default: the full budget, and no early-stop record.
    train.main(base + ["--run-dir", str(tmp_path / "full")])
    assert _steps(tmp_path / "full") == [500, 1000, 1500] and not (tmp_path / "full" / "early_stop.json").exists()
    assert json.loads((tmp_path / "full" / "config.json").read_text())["early_stop"] is None

    # A stop level of 0 is passed by any policy, so the first evaluation ends the run.
    run = tmp_path / "stops"
    train.main(base + ["--run-dir", str(run), "--stop-at-success", "0.0", "--stop-confirm-episodes", "3"])
    record = json.loads((run / "early_stop.json").read_text())
    assert record["stopped_early"] and record["steps"] == 500 and record["total_steps"] == 1500
    assert record["confirmations"] == [dict(steps=500, routine_success_rate=0.0, successes=0, episodes=3, passed=True)]
    assert _steps(run) == [500] and "stopped early" in capsys.readouterr().out
    assert json.loads((run / "config.json").read_text())["early_stop"]["confirm_episodes"] == 3
    assert SAC.load(run / "policy.zip", device="cpu").num_timesteps == 500
    assert (run / "checkpoints" / "policy_500.zip").exists() and not (run / "checkpoints" / "policy_1000.zip").exists()

    # A level the policy does not reach: a confirmation runs and fails, training goes on to the budget.
    # Fine-tuning from the policy above, to cover the loaded-model path.
    run = tmp_path / "goes_on"
    train.main(base + ["--run-dir", str(run), "--init-policy", str(tmp_path / "stops" / "policy.zip"),
                       "--stop-at-success", "0.9", "--stop-trigger", "0.0", "--stop-confirm-episodes", "10"])
    record = json.loads((run / "early_stop.json").read_text())
    assert not record["stopped_early"] and record["steps"] == 1500 and _steps(run) == [500, 1000, 1500]
    first = record["confirmations"][0]
    assert first["steps"] == 500 and not first["passed"] and first["episodes"] == 2  # given up once 9/10 was out of reach
    assert len(record["confirmations"]) == 1  # the same routine score is not confirmed again straight away


def test_confirmation_setups_extend_the_routine_ones(tmp_path):
    cfg = yaml.safe_load(_config(tmp_path).read_text())
    cb = train.ValidationCallback(cfg, tmp_path, early_stop=train.EarlyStop(0.65, confirm_episodes=4))
    both = make_configs(6, VALIDATION_SEED, env_kwargs=train.env_kwargs(cfg))
    assert cb.configs == both[:2] and cb.confirm_configs == both[2:]
    cb.env.close()
