"""Experiment runner: manual, one-shot, and iterative Gemini rewards on the push task.

    uv run python -m rocky.learn.experiment --config experiments/configs/experiment.yaml
    ... --write-only          write condition B's reward, print it, and stop before any training
    ... --gemini-mode auto    allow live Gemini calls (default: the mode in the Gemini config, replay)

Conditions
  A_manual         experiments/rewards/manual.py
  B_oneshot        Gemini writes one reward from the task description
  C_iter_numbers   starts from B's reward; after each short run Gemini sees its code and the numbers and revises
  D_iter_video     as C, plus a video of failed rollouts

C and D judge every reward (the starting one and each revision) on `judge_seeds` short runs, pick the
one with the best mean feedback-set success, and retrain it on all seeds at full budget. Every finished
piece is written to experiments/results/<name>/ and skipped on the next run, so it is resumable.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from rocky.learn import fingerprint as fp
from rocky.learn.evaluate import VALIDATION_SEED, evaluate, load_heldout, make_configs, sb3_policy
from rocky.learn.reward_io import load_reward
from rocky.learn.reward_loop import (failure_clips, feedback, format_feedback, oneshot_prompt, read_curve,
                                     revision_prompt, rollouts, write_reward)
from rocky.learn.train import env_kwargs

REPO = Path(__file__).resolve().parents[2]
MANUAL = "experiments/rewards/manual.py"
REVISION_SEED = 1000  # short judging runs use seeds 1000, 1001, ... so they never share a seed with final runs


def _rel(path: Path) -> str:
    """Path relative to the repo when inside it (so results are portable), absolute otherwise."""
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


class Experiment:
    def __init__(self, cfg: dict, client=None, results_root: Path | None = None, runs_root: Path | None = None):
        self.cfg = cfg
        self.base = yaml.safe_load((REPO / cfg["base_config"]).read_text())
        self.client = client
        self.out = (results_root or REPO / "experiments" / "results") / cfg["name"]
        self.runs = (runs_root or REPO / "runs") / cfg["name"]
        self.out.mkdir(parents=True, exist_ok=True)
        self.episode_steps = self.base.get("max_episode_steps", 100)
        self._feedback_configs = None

    # ---- training jobs ------------------------------------------------------------
    def _job(self, name: str, reward_file: str, steps: int, seed: int) -> dict:
        return dict(name=name, reward_file=reward_file, steps=steps, seed=seed, run_dir=self.runs / name)

    def train(self, jobs: list[dict]) -> None:
        """Run training jobs, `parallel` at a time. A job already finished with this reward and these settings is skipped."""
        for j in jobs:
            if not fp.finished(j["run_dir"], self._fingerprint(j), self.base):
                self._reuse(j)
        todo = [j for j in jobs if not (j["run_dir"] / "policy.zip").exists()]
        running: list[tuple[dict, subprocess.Popen]] = []
        while todo or running:
            while todo and len(running) < self.cfg["parallel"]:
                j = todo.pop(0)
                j["run_dir"].mkdir(parents=True, exist_ok=True)
                cfg_path = j["run_dir"] / "train_config.yaml"
                cfg_path.write_text(yaml.safe_dump(dict(self.base, reward_file=j["reward_file"], total_steps=j["steps"])))
                fp.write(j["run_dir"], self._fingerprint(j))
                log = (j["run_dir"] / "train.log").open("w")
                proc = subprocess.Popen(
                    [sys.executable, "-m", "rocky.learn.train", "--config", str(cfg_path), "--seed", str(j["seed"]),
                     "--run-dir", str(j["run_dir"]), "--skip-benchmark"],
                    cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
                running.append((j, proc))
                print(f"  started {j['name']} ({j['steps']:,} steps, seed {j['seed']})", flush=True)
            time.sleep(2)
            for j, proc in list(running):
                if proc.poll() is not None:
                    running.remove((j, proc))
                    if proc.returncode != 0 or not (j["run_dir"] / "policy.zip").exists():
                        raise RuntimeError(f"training job {j['name']} failed; see {j['run_dir'] / 'train.log'}")
                    print(f"  finished {j['name']}", flush=True)

    def _fingerprint(self, job: dict) -> str:
        return fp.fingerprint((REPO / job["reward_file"]).read_text(), self.base, job["steps"], job["seed"])

    def _reuse(self, job: dict) -> None:
        """Copy a finished run with the same reward source, settings, budget and seed instead of retraining.

        Training is deterministic given those, so the copy is what the job would have produced. This is
        what makes a condition that falls back to the one-shot reward cost nothing extra, and lets a new
        experiment start from an earlier one's runs (listed under `reuse_runs_from` in the config).
        """
        if (job["run_dir"] / "policy.zip").exists():
            return
        wanted = self._fingerprint(job)
        source = (REPO / job["reward_file"]).read_text()
        want = {k: v for k, v in self.base.items() if k not in ("reward_file", "total_steps")}
        roots = [self.runs] + [REPO / "runs" / name for name in self.cfg.get("reuse_runs_from", [])]
        for done in sorted(d for root in roots for d in root.glob("*/*") if (d / "policy.zip").exists()):
            try:
                have = json.loads((done / "config.json").read_text())
                train_cfg = yaml.safe_load((done / "train_config.yaml").read_text())
                same = (have["seed"] == job["seed"] and have["total_steps"] == job["steps"]
                        and {k: v for k, v in train_cfg.items() if k not in ("reward_file", "total_steps")} == want
                        and (REPO / have["reward_file"]).read_text() == source
                        and fp.read(done) in (None, wanted))  # the file may have been edited since that run
            except (OSError, KeyError, ValueError, TypeError, AttributeError):
                continue
            if same:
                shutil.copytree(done, job["run_dir"], dirs_exist_ok=True)
                (job["run_dir"] / "reused_from.txt").write_text(_rel(done) + "\n")
                print(f"  reused {_rel(done)} for {job['name']}", flush=True)
                return

    def _policy(self, run_dir: Path):
        from stable_baselines3 import SAC

        return sb3_policy(SAC.load(run_dir / "policy.zip", device="cpu"))

    # ---- scoring --------------------------------------------------------------------
    def score(self, job: dict) -> dict:
        """Held-out score of a finished final run (cached for as long as the run is the same one)."""
        path = self.out / job["condition"] / f"seed{job['seed']}.json"
        run_id = fp.read(job["run_dir"])
        if path.exists() and (cached := json.loads(path.read_text())).get("fingerprint") == run_id:
            return cached
        result = evaluate(self._policy(job["run_dir"]), load_heldout(), env_kwargs=env_kwargs(self.base))
        curve = read_curve(job["run_dir"])
        hit = [int(r["steps"]) for r in curve if r["success_rate"] >= self.cfg["success_threshold"]]
        out = dict(condition=job["condition"], seed=job["seed"], reward_file=job["reward_file"], steps=job["steps"],
                   heldout_success=result["success_rate"], heldout_mean_final_dist_m=result["mean_final_dist"],
                   steps_to_threshold=hit[0] if hit else None, curve=curve)
        if run_id:
            out["fingerprint"] = run_id
        _write_json(path, out)
        return out

    def final_runs(self, condition: str, reward_file: str) -> list[dict]:
        jobs = [dict(self._job(f"{condition}/seed{s}", reward_file, self.cfg["full_steps"], s), condition=condition)
                for s in self.cfg["seeds"]]
        self.train(jobs)
        return [self.score(j) for j in jobs]

    # ---- Gemini rewards -----------------------------------------------------------------
    def _save_reward(self, condition: str, index: int, written, extra: dict | None = None) -> str:
        d = self.out / condition / "rewards"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"reward_{index}.py").write_text(written.source)
        _write_json(d / f"reward_{index}.meta.json", dict(
            validation_failures=written.validation_failures, attempts=written.attempts, cost_usd=written.cost_usd,
            reasoning=written.reasoning, sandbox=written.sandbox.to_dict() if written.sandbox else None, **(extra or {})))
        return _rel(d / f"reward_{index}.py")

    def _reward_meta(self, condition: str, index: int) -> dict:
        return json.loads((self.out / condition / "rewards" / f"reward_{index}.meta.json").read_text())

    def oneshot_reward(self) -> str:
        """Condition B's reward; also the starting reward for C and D. Written once."""
        path = self.out / "B_oneshot" / "rewards" / "reward_0.py"
        if path.exists():
            return _rel(path)
        written = write_reward(self.client, oneshot_prompt(self.episode_steps), tag=f"{self.cfg['name']}/B_oneshot")
        if not written.ok:
            _write_json(self.out / "B_oneshot" / "rewards" / "failed.json", dict(attempts=written.attempts))
            raise RuntimeError("Gemini's one-shot reward failed validation on every attempt; see failed.json")
        return self._save_reward("B_oneshot", 0, written)

    def feedback_configs(self) -> list[dict]:
        if self._feedback_configs is None:
            self._feedback_configs = make_configs(self.cfg["feedback_episodes"], VALIDATION_SEED)
        return self._feedback_configs

    def judge(self, condition: str, index: int, reward_file: str, video: bool):
        """Short training runs for one reward (`judge_seeds` of them), then the feedback Gemini will see. Cached.

        One short run cannot rank rewards: the same reward's success at this budget varies by tens of
        points between seeds. The score is the mean over the judging seeds; the detailed numbers and
        the video come from the run with the median success, so Gemini studies a typical policy.
        """
        n = self.cfg.get("judge_seeds", 1)
        names = [f"{condition}/revision{index}" + (f"_s{k}" if n > 1 else "") for k in range(n)]
        seeds = [REVISION_SEED + k for k in range(n)] if n > 1 else [REVISION_SEED + index]
        jobs = [self._job(name, reward_file, self.cfg["revision_steps"], seed) for name, seed in zip(names, seeds)]
        self.train(jobs)
        fb_path = self.out / condition / "rewards" / f"feedback_{index}.json"
        clip_path = fb_path.with_name(f"clips_{index}.mp4")
        if fb_path.exists():
            fb = json.loads(fb_path.read_text())
        else:
            reward = load_reward(REPO / reward_file)
            per_run = []
            for job in jobs:
                episodes = rollouts(self._policy(job["run_dir"]), reward, self.feedback_configs(),
                                    env_kwargs(self.base), record=video)
                per_run.append((feedback(job["run_dir"], episodes), episodes))
            order = sorted(range(n), key=lambda k: (per_run[k][0]["success_rate"], -per_run[k][0]["mean_final_dist_cm"]))
            typical = order[len(order) // 2]
            fb, episodes = per_run[typical]
            fb = dict(fb, shown_seed=seeds[typical], runs=[
                dict(seed=seed, success_rate=r["success_rate"], mean_final_dist_cm=r["mean_final_dist_cm"])
                for seed, (r, _) in zip(seeds, per_run)])
            text = format_feedback(fb, self.cfg["revision_steps"], self.cfg["full_steps"])
            if n > 1:
                rates = ", ".join(f"{r['success_rate']:.0%}" for r in fb["runs"])
                dists = ", ".join(f"{r['mean_final_dist_cm']:.1f}" for r in fb["runs"])
                text = (f"This reward trained {n} policies from scratch with different random seeds. "
                        f"Success rates: {rates} (mean {np.mean([r['success_rate'] for r in fb['runs']]):.0%}). "
                        f"Mean final block-to-target distances in cm: {dists}. The same reward gives different "
                        "results from seed to seed; a difference between two rewards that is smaller than this "
                        "spread is noise, not evidence. The details below are from the run with the median "
                        f"success rate.\n\n{text}")
                fb["success_rate"] = float(np.mean([r["success_rate"] for r in fb["runs"]]))
                fb["mean_final_dist_cm"] = float(np.mean([r["mean_final_dist_cm"] for r in fb["runs"]]))
            fb["text"] = text
            if video:
                clip, n_clips = failure_clips(episodes)
                fb["n_clips"] = n_clips
                if clip:
                    clip_path.write_bytes(clip)
            _write_json(fb_path, fb)
        return fb, (clip_path.read_bytes() if video and clip_path.exists() else None)

    def iterate(self, condition: str, video: bool) -> tuple[str, dict]:
        """Revise the one-shot reward `revisions` times. Returns the chosen reward file and bookkeeping."""
        first = self.oneshot_reward()
        d = self.out / condition / "rewards"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "reward_0.py").exists():
            (d / "reward_0.py").write_text((REPO / first).read_text())
            _write_json(d / "reward_0.meta.json", dict(copied_from=first, validation_failures=0, cost_usd=0.0))
        files, history, scores, runs = [_rel(d / "reward_0.py")], [], [], []
        for i in range(self.cfg["revisions"] + 1):
            fb, clip = self.judge(condition, i, files[i], video)
            scores.append((fb["success_rate"], -fb["mean_final_dist_cm"]))
            runs.append(fb.get("runs"))
            history.append(dict(source=(REPO / files[i]).read_text(), feedback_text=fb["text"]))
            if i == self.cfg["revisions"]:
                break
            nxt = d / f"reward_{i + 1}.py"
            if not nxt.exists():
                prompt = revision_prompt(history, self.episode_steps, with_video=clip is not None,
                                         n_clips=fb.get("n_clips", 0))
                written = write_reward(self.client, prompt, tag=f"{self.cfg['name']}/{condition}/rev{i + 1}",
                                       nonce=f"{self.cfg.get('gemini_nonce', '')}{condition}/rev{i + 1}", video=clip)
                if not written.ok:  # keep the previous reward; the failed attempts still count
                    written.source = history[-1]["source"]
                self._save_reward(condition, i + 1, written, dict(kept_previous=not written.ok, saw_video=clip is not None))
            files.append(_rel(nxt))
        best = max(range(len(scores)), key=lambda i: (scores[i], -i))  # ties go to the earlier reward
        metas = [self._reward_meta(condition, i) for i in range(1, len(files))]
        info = dict(chosen_reward=files[best], chosen_index=best,
                    judged=[dict(reward=f, success_rate=s[0], mean_final_dist_cm=-s[1], runs=r)
                            for f, s, r in zip(files, scores, runs)],
                    revision_steps_spent=self.cfg["revision_steps"] * self.cfg.get("judge_seeds", 1) * len(files),
                    validation_failures=sum(m.get("validation_failures", 0) for m in metas),
                    gemini_cost_usd=sum(m.get("cost_usd", 0.0) for m in metas))
        _write_json(self.out / condition / "iteration.json", info)
        return files[best], info

    # ---- everything ----------------------------------------------------------------------
    def run_condition(self, condition: str) -> dict:
        print(f"== {condition}", flush=True)
        extra = dict(revision_steps_spent=0, validation_failures=0, gemini_cost_usd=0.0)
        if condition == "A_manual":
            reward_file = MANUAL
        elif condition == "B_oneshot":
            reward_file = self.oneshot_reward()
            meta = self._reward_meta("B_oneshot", 0)
            extra.update(validation_failures=meta["validation_failures"], gemini_cost_usd=meta["cost_usd"])
        elif condition in ("C_iter_numbers", "D_iter_video"):
            reward_file, info = self.iterate(condition, video=condition == "D_iter_video")
            b = self._reward_meta("B_oneshot", 0)  # the shared starting reward is part of this condition's cost
            extra.update(revision_steps_spent=info["revision_steps_spent"],
                         validation_failures=info["validation_failures"] + b["validation_failures"],
                         gemini_cost_usd=info["gemini_cost_usd"] + b["cost_usd"], judged=info["judged"],
                         chosen_index=info["chosen_index"])
        else:
            raise ValueError(f"unknown condition {condition!r}")
        seeds = self.final_runs(condition, reward_file)
        sr = np.array([s["heldout_success"] for s in seeds])
        hits = [s["steps_to_threshold"] for s in seeds if s["steps_to_threshold"] is not None]
        summary = dict(condition=condition, reward_file=reward_file, seeds=[s["seed"] for s in seeds],
                       heldout_success_per_seed=sr.tolist(), heldout_success_mean=float(sr.mean()),
                       heldout_success_std=float(sr.std()), heldout_success_min=float(sr.min()),
                       heldout_success_max=float(sr.max()),
                       steps_to_threshold_per_seed=[s["steps_to_threshold"] for s in seeds],
                       steps_to_threshold_median=float(np.median(hits)) if hits else None,
                       seeds_reaching_threshold=len(hits), full_steps=self.cfg["full_steps"],
                       human_fixes=0, **extra)
        _write_json(self.out / condition / "summary.json", summary)
        return summary

    def run(self) -> dict:
        summaries = [self.run_condition(c) for c in self.cfg["conditions"]]
        _write_json(self.out / "summary.json", dict(config=self.cfg, conditions=summaries))
        lines = ["| Condition | Held-out success (mean ± sd) | Per seed | Steps to threshold (median) | Revision steps | Validation failures | Gemini cost |",
                 "| --- | --- | --- | --- | --- | --- | --- |"]
        for s in summaries:
            stt = f"{s['steps_to_threshold_median']:,.0f} ({s['seeds_reaching_threshold']}/{len(s['seeds'])} seeds)" if s["steps_to_threshold_median"] else "never"
            lines.append(f"| {s['condition']} | {s['heldout_success_mean']:.0%} ± {s['heldout_success_std']:.0%} | "
                         f"{', '.join(f'{x:.0%}' for x in s['heldout_success_per_seed'])} | {stt} | "
                         f"{s['revision_steps_spent']:,} | {s['validation_failures']} | ${s['gemini_cost_usd']:.3f} |")
        (self.out / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return dict(conditions=summaries)


def train_and_score(reward_file: str, steps: int, seed: int = 0, name: str | None = None) -> dict:
    """One training job plus a held-out score. Used by the tool layer's train_skill."""
    base = "experiments/configs/push_manual.yaml"
    exp = Experiment(dict(name="skills", base_config=base, parallel=1, success_threshold=0.5))
    job = dict(exp._job(name or f"{Path(reward_file).stem}_{steps}_seed{seed}", reward_file, steps, seed), condition="skills")
    exp.train([job])
    result = evaluate(exp._policy(job["run_dir"]), load_heldout(), env_kwargs=env_kwargs(exp.base))
    return dict(policy=_rel(job["run_dir"] / "policy.zip"), steps=steps, seed=seed, reward_file=reward_file,
                heldout_success=result["success_rate"], heldout_mean_final_dist_m=result["mean_final_dist"],
                curve=read_curve(job["run_dir"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    p.add_argument("--write-only", action="store_true", help="write the one-shot reward, print it, and stop")
    p.add_argument("--conditions", nargs="*", help="run only these conditions")
    args = p.parse_args(argv)
    from rocky.brain.gemini import GeminiClient

    cfg = yaml.safe_load(args.config.read_text())
    if args.conditions:
        cfg["conditions"] = args.conditions
    exp = Experiment(cfg, GeminiClient.from_config(mode=args.gemini_mode))
    if args.write_only:
        path = exp.oneshot_reward()
        print(f"# {path}\n" + (REPO / path).read_text())
        return
    exp.run()


if __name__ == "__main__":
    main()
