"""Train a state-based SAC policy on RockyPush-v0.

    uv run python -m rocky.learn.train --config experiments/configs/push_manual.yaml --seed 0

Prints measured steps per second first, then trains. Writes to runs/<name>/:
progress.csv (validation success over time), monitor.csv (training episodes),
tb/ (TensorBoard), policy.zip (final), best_policy.zip (best validation success).

`--init-policy other/policy.zip` continues from an existing policy instead of starting from random
weights (fine-tuning): the networks and the learned entropy weight carry over, the replay buffer
starts empty. `--checkpoint-every N` also saves checkpoints/policy_<steps>.zip.

`--stop-at-success 0.65` ends the run before the step budget once the policy is confirmed at that
success rate on validation setups (see EarlyStop); early_stop.json then says when and why.

`--n-envs N` collects experience from N copies of the simulation at once (see make_train_env). Steps
still count environment transitions, and there are as many gradient updates per transition as with one.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

import rocky.sim  # noqa: F401
from rocky.learn.evaluate import VALIDATION_SEED, evaluate, make_configs, run_episode, sb3_policy
from rocky.learn.reward_io import load_reward

REPO = Path(__file__).resolve().parents[2]


def env_kwargs(cfg: dict) -> dict:
    """gym.make keyword arguments that define the task variant for a run config."""
    kw = dict(cfg.get("env_kwargs", {}))
    if cfg.get("max_episode_steps"):
        kw["max_episode_steps"] = cfg["max_episode_steps"]
    return kw


def make_env(cfg: dict, monitor_path: Path | None = None) -> gym.Env:
    env = gym.make(cfg["env_id"], reward_fn=load_reward(REPO / cfg["reward_file"]).reward, **env_kwargs(cfg))
    if monitor_path is not None:
        env = Monitor(env, str(monitor_path), info_keywords=("is_success",))
    return env


def n_envs(cfg: dict) -> int:
    return int(cfg.get("n_envs") or 1)


def make_train_env(cfg: dict, run_dir: Path | None = None):
    """The environment SAC collects experience from: one, or `n_envs` copies stepped together.

    One copy is the plain environment, exactly as before `n_envs` existed. Several copies run in
    worker processes (`vec_env: dummy` in the config steps them in this process instead); the model
    seeds copy i with the run seed + i, so the copies see different setups.
    """
    n = n_envs(cfg)
    if n == 1:
        return make_env(cfg, run_dir / "monitor.csv" if run_dir else None)
    # Monitor wraps every copy, with or without a file: it supplies the training success rate.
    thunks = [lambda i=i: Monitor(make_env(cfg), str(run_dir / f"env{i}.monitor.csv") if run_dir else None,
                                  info_keywords=("is_success",)) for i in range(n)]
    return DummyVecEnv(thunks) if cfg.get("vec_env") == "dummy" else SubprocVecEnv(thunks)


def sac_settings(cfg: dict) -> dict:
    """SAC keyword arguments. With several environment copies each collection step yields `n_envs`
    transitions, so the gradient steps per collection step are multiplied to keep updates per transition.

    `update_ratio` in the config (default 1) scales the updates per transition, e.g. 0.25 with 8 copies
    gives 2 updates per 8 transitions. Gradient updates are about 90% of the run time on a CPU, so this,
    not the number of copies, is what shortens a run; it changes what is learned per transition.
    """
    sac = dict(cfg["sac"])
    n, ratio = n_envs(cfg), float(cfg.get("update_ratio") or 1.0)
    if n > 1 or ratio != 1.0:
        if sac.get("train_freq", 1) != 1:
            raise ValueError("n_envs > 1 and update_ratio need train_freq 1")
        steps = sac.get("gradient_steps", 1) * n * ratio
        if steps < 1 or abs(steps - round(steps)) > 1e-9:
            raise ValueError(f"gradient_steps x n_envs x update_ratio must be a whole number, got {steps}")
        sac["gradient_steps"] = round(steps)
    return sac


def make_model(cfg: dict, env, seed: int, tb_dir: Path | None = None) -> SAC:
    sac = sac_settings(cfg)
    net_arch = sac.pop("net_arch")
    return SAC("MlpPolicy", env, seed=seed, device="cpu", verbose=0, policy_kwargs=dict(net_arch=net_arch),
               tensorboard_log=str(tb_dir) if tb_dir else None, **sac)


FINE_TUNE_WARMUP_STEPS = 20_000  # steps the loaded policy acts before the first gradient update when fine-tuning


class _PolicyWarmupSAC(SAC):
    """SAC whose warm-up steps use the policy's own actions instead of random ones. Saves as plain SAC."""

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        return super()._sample_action(0, action_noise, n_envs)


def load_model(cfg: dict, env: gym.Env, seed: int, init_policy: Path, tb_dir: Path | None = None) -> SAC:
    """An existing policy set up to keep learning on `env`, with this run's SAC settings where they can change.

    The replay buffer starts empty, so the loaded policy first acts on its own for the warm-up steps and
    updates start from that data. Stable-Baselines3 would act at random during warm-up; a first run that
    did (1,000 random steps, then updates) fell from 59% to 16% success within 50k steps.
    """
    sac = {k: v for k, v in sac_settings(cfg).items() if k != "net_arch"}
    sac["learning_starts"] = cfg.get("fine_tune_warmup_steps", FINE_TUNE_WARMUP_STEPS)
    model = _PolicyWarmupSAC.load(init_policy, env=env, device="cpu", tensorboard_log=str(tb_dir) if tb_dir else None,
                                  custom_objects=sac)
    model.set_random_seed(seed)
    return model


def measure_speed(cfg: dict, steps: int = 3000) -> float:
    """SAC steps per second with gradient updates running (the number that sets wall time)."""
    bench = {**cfg, "sac": {**cfg["sac"], "learning_starts": 500, "buffer_size": 10_000}}
    env = make_train_env(bench)
    model = make_model(bench, env, seed=0)
    model.learn(1000)  # warm up past learning_starts
    t = time.perf_counter()
    model.learn(steps, reset_num_timesteps=False)
    sps = steps / (time.perf_counter() - t)
    env.close()
    return sps


STOP_TRIGGER_MARGIN = 0.05  # default gap between the stop level and the routine score that triggers a confirmation
STOP_CONFIRM_EPISODES = 200
STOP_RETRY_AFTER = 4  # routine evaluations


class EarlyStop:
    """Decides when a run has learned enough to stop before its step budget. Validation setups only.

    The routine check (20 episodes) is too noisy to stop on: its standard error near 60% is 11 points.
    So a routine score at or above `trigger` only asks for a confirmation on `confirm_episodes` further
    validation setups, and the run stops when that confirmation is at or above `stop_at`. `stop_at` sits
    a margin above the gate the policy must pass later on held-out setups, because the first confirmation
    to pass out of several is on average a little lucky.

    After a failed confirmation the next one waits until the routine score is higher than the one that
    failed, or until `retry_after` routine evaluations have passed (the policy has kept training, and
    the routine setups are fixed, so waiting for a higher score alone could wait forever). A run that
    hovers at the trigger without improving is therefore confirmed at most every `retry_after`
    evaluations instead of at every one.
    """

    def __init__(self, stop_at: float, trigger: float | None = None, confirm_episodes: int = STOP_CONFIRM_EPISODES,
                 retry_after: int = STOP_RETRY_AFTER):
        self.stop_at = stop_at
        self.trigger = stop_at - STOP_TRIGGER_MARGIN if trigger is None else trigger
        self.confirm_episodes = confirm_episodes
        self.retry_after = retry_after
        self.failed_at = -1.0  # routine score at the last failed confirmation
        self.since_failed = 0  # routine evaluations since then
        self.confirmations: list[dict] = []
        self.stopped_at: int | None = None

    def settings(self) -> dict:
        return dict(stop_at=self.stop_at, trigger=self.trigger, confirm_episodes=self.confirm_episodes, retry_after=self.retry_after)

    def needed(self) -> int:
        """Successes a confirmation needs to reach the stop level."""
        return int(np.ceil(self.stop_at * self.confirm_episodes - 1e-9))

    def check(self, steps: int, routine: float, confirm) -> bool:
        """True if training should stop now. `confirm()` runs the confirmation and returns (successes, episodes run)."""
        self.since_failed += 1
        if routine < self.trigger - 1e-9 or (routine <= self.failed_at and self.since_failed < self.retry_after):
            return False
        successes, n = confirm()
        passed = successes >= self.needed()
        self.confirmations.append(dict(steps=steps, routine_success_rate=routine, successes=successes, episodes=n, passed=passed))
        if passed:
            self.stopped_at = steps
        else:
            self.failed_at, self.since_failed = routine, 0
        return passed

    def report(self, steps: int, total_steps: int) -> dict:
        if self.stopped_at is None:
            reason = f"step budget reached; no confirmation reached {self.stop_at:.0%}"
        else:
            c = self.confirmations[-1]
            reason = (f"validation success {c['successes']}/{c['episodes']} at {self.stopped_at:,} steps "
                      f"is at or above the stop level {self.stop_at:.0%}")
        return dict(stopped_early=self.stopped_at is not None, steps=steps, total_steps=total_steps, reason=reason,
                    **self.settings(), confirmations=self.confirmations)


class ValidationCallback(BaseCallback):
    """Every `every` steps, score the deterministic policy on fixed validation configs."""

    def __init__(self, cfg: dict, run_dir: Path, checkpoint_every: int | None = None, early_stop: EarlyStop | None = None):
        super().__init__()
        self.run_dir = run_dir
        self.every = cfg["eval_every"]
        self.checkpoint_every = checkpoint_every
        self.early_stop = early_stop
        n = cfg["eval_episodes"]
        # One seeded stream: the confirmation setups follow the routine ones, so the two never overlap
        # and the confirmation is not biased by the routine score that triggered it.
        configs = make_configs(n + (early_stop.confirm_episodes if early_stop else 0), VALIDATION_SEED, cfg["env_id"], env_kwargs(cfg))
        self.configs, self.confirm_configs = configs[:n], configs[n:]
        self.env = make_env(cfg)
        self.best = -1.0
        self.t0 = time.time()
        self._last = 0  # num_timesteps at the previous call
        self._row(["steps", "wall_s", "success_rate", "mean_final_dist_m", "mean_return", "train_success_rate"], "w")

    def _row(self, row, mode="a"):
        # Reopen for every row: a handle held for the whole run loses its data if the file is replaced.
        with (self.run_dir / "progress.csv").open(mode, newline="") as f:
            csv.writer(f).writerow(row)

    def _evaluate(self):
        r = evaluate(sb3_policy(self.model), self.configs, env=self.env)
        recent = [ep.get("is_success", 0) for ep in self.model.ep_info_buffer]
        train_sr = float(np.mean(recent)) if recent else float("nan")
        self._row([self.num_timesteps, round(time.time() - self.t0), r["success_rate"],
                   round(r["mean_final_dist"], 4), round(r["mean_return"], 2), round(train_sr, 3)])
        self.logger.record("val/success_rate", r["success_rate"])
        self.logger.record("val/mean_final_dist", r["mean_final_dist"])
        self.logger.record("val/mean_return", r["mean_return"])
        self.logger.dump(self.num_timesteps)
        print(f"[{self.num_timesteps:>8} steps, {(time.time() - self.t0) / 60:6.1f} min] val success "
              f"{r['success_rate']:.0%}  final dist {r['mean_final_dist'] * 100:.1f} cm  train success {train_sr:.0%}", flush=True)
        if r["success_rate"] > self.best:
            self.best = r["success_rate"]
            self.model.save(self.run_dir / "best_policy")
        return r["success_rate"]

    def _confirm(self) -> tuple[int, int]:
        """Successes on the confirmation setups, ending as soon as the stop level is out of reach."""
        policy, allowed, successes = sb3_policy(self.model), len(self.confirm_configs) - self.early_stop.needed(), 0
        for i, c in enumerate(self.confirm_configs, 1):
            successes += run_episode(self.env, policy, c)["success"]
            if i - successes > allowed:
                break
        print(f"[{self.num_timesteps:>8} steps] confirmation on validation setups: {successes}/{i} "
              f"(stops at {self.early_stop.needed()}/{len(self.confirm_configs)})", flush=True)
        return successes, i

    def _reached(self, every: int) -> bool:
        """True when this call's steps reached a multiple of `every`. With one environment that is
        num_timesteps % every == 0; with several the count moves n_envs at a time and may step over it."""
        return self.num_timesteps // every > self._last // every

    def _on_step(self) -> bool:
        stop = False
        self._evaluated = self._reached(self.every)
        if self._evaluated:
            routine = self._evaluate()
            stop = self.early_stop is not None and self.early_stop.check(self.num_timesteps, routine, self._confirm)
        if self.checkpoint_every and self._reached(self.checkpoint_every):
            self.model.save(self.run_dir / "checkpoints" / f"policy_{self.num_timesteps}")
        self._last = self.num_timesteps
        return not stop  # False ends learn() before the next gradient update, so the saved policy is the confirmed one

    def _on_training_end(self):
        if not getattr(self, "_evaluated", False):  # the last step was not an evaluation step
            self._evaluate()
        self.env.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, help="override total_steps from the config")
    p.add_argument("--name", help="run name (default: <config>_seed<seed>)")
    p.add_argument("--run-dir", type=Path, help="write here instead of runs/<name>")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads; 1 lets several seeds share the machine")
    p.add_argument("--n-envs", type=int, help="simulation copies stepped together (default: n_envs in the config, else 1)")
    p.add_argument("--update-ratio", type=float, help="gradient updates per transition relative to the config's "
                   "(default 1); below 1 is faster and learns less per transition")
    p.add_argument("--skip-benchmark", action="store_true")
    p.add_argument("--init-policy", type=Path, help="continue training from this policy.zip instead of from scratch")
    p.add_argument("--checkpoint-every", type=int, help="also save checkpoints/policy_<steps>.zip this often")
    p.add_argument("--stop-at-success", type=float, help="stop early once a confirmation on validation setups reaches "
                   "this success rate (set it a margin above the gate, e.g. 0.65 for a 0.6 gate); off by default")
    p.add_argument("--stop-trigger", type=float, help="routine validation success that triggers a confirmation "
                   f"(default: the stop level minus {STOP_TRIGGER_MARGIN})")
    p.add_argument("--stop-confirm-episodes", type=int, default=STOP_CONFIRM_EPISODES)
    p.add_argument("--stop-retry-after", type=int, default=STOP_RETRY_AFTER,
                   help="routine evaluations before a failed confirmation is retried at a score that is no higher")
    args = p.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    if args.steps:
        cfg["total_steps"] = args.steps
    if args.n_envs:
        cfg["n_envs"] = args.n_envs
    if args.update_ratio:
        cfg["update_ratio"] = args.update_ratio
    torch.set_num_threads(args.threads)

    sps = None
    if not args.skip_benchmark:
        sps = measure_speed(cfg)
        print(f"measured {sps:.0f} SAC steps/s with {args.threads} thread(s); "
              f"{cfg['total_steps']:,} steps should take about {cfg['total_steps'] / sps / 3600:.1f} h", flush=True)

    run_dir = args.run_dir or REPO / "runs" / (args.name or f"{args.config.stem}_seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    early_stop = None
    if args.stop_at_success is not None:
        early_stop = EarlyStop(args.stop_at_success, args.stop_trigger, args.stop_confirm_episodes, args.stop_retry_after)
    (run_dir / "config.json").write_text(json.dumps(dict(
        cfg, seed=args.seed, measured_sps=sps, init_policy=str(args.init_policy) if args.init_policy else None,
        early_stop=early_stop.settings() if early_stop else None), indent=1))

    env = make_train_env(cfg, run_dir)
    if args.init_policy:
        model = load_model(cfg, env, args.seed, args.init_policy, run_dir / "tb")
    else:
        model = make_model(cfg, env, args.seed, run_dir / "tb")
    print(f"training {cfg['total_steps']:,} steps, seed {args.seed}, {n_envs(cfg)} environment(s), logging to {run_dir}"
          + (f", starting from {args.init_policy}" if args.init_policy else ""), flush=True)
    model.learn(cfg["total_steps"], callback=ValidationCallback(cfg, run_dir, args.checkpoint_every, early_stop), tb_log_name="sac")
    if early_stop:  # written before policy.zip, whose presence marks the run as finished
        report = early_stop.report(model.num_timesteps, cfg["total_steps"])
        (run_dir / "early_stop.json").write_text(json.dumps(report, indent=1))
        print(("stopped early: " if report["stopped_early"] else "not stopped early: ") + report["reason"], flush=True)
    model.save(run_dir / "policy")
    env.close()
    print(f"saved {run_dir / 'policy.zip'} (best validation policy: best_policy.zip)")


if __name__ == "__main__":
    main()
