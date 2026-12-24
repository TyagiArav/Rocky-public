"""What a training run was made from, so a finished run is reused only for the same job.

A run folder is named after its job, and a name does not change when the reward file or a setting is edited.
So each run keeps a fingerprint of the reward's code, the settings and the policy it started from. A finished
run with another fingerprint is moved aside (never deleted) and the job trains again.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

NAME = "fingerprint.json"
NOT_COMPARED = ("reward_file", "total_steps")  # the reward is compared by its code; the steps are passed apart


def _settings(cfg: dict) -> str:
    return json.dumps({k: v for k, v in cfg.items() if k not in NOT_COMPARED}, sort_keys=True, default=str)


def fingerprint(reward_source: str, cfg: dict, steps: int, seed: int, init_policy: Path | None = None, **extra) -> str:
    """One id for a job. `cfg` is the training config; `extra` is anything else that changes the policy."""
    start = hashlib.sha256(Path(init_policy).read_bytes()).hexdigest() if init_policy else None
    blob = json.dumps([reward_source, _settings(cfg), steps, seed, start, extra], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def read(run_dir: Path) -> str | None:
    path = run_dir / NAME
    return json.loads(path.read_text())["fingerprint"] if path.exists() else None


def write(run_dir: Path, value: str) -> None:
    (run_dir / NAME).write_text(json.dumps(dict(fingerprint=value)))


def finished(run_dir: Path, wanted: str, cfg: dict, log=print) -> bool:
    """Whether `run_dir` holds a finished run of this job. A finished run of another job is moved aside.

    A run from before fingerprints is judged by its saved training config alone, and the log says so: the
    reward's code as it was then is not on record.
    """
    if not (run_dir / "policy.zip").exists():
        return False
    have = read(run_dir)
    if have == wanted:
        return True
    old_cfg = run_dir / "train_config.yaml"
    if have is None and (not old_cfg.exists() or _settings(yaml.safe_load(old_cfg.read_text())) == _settings(cfg)):
        log(f"  reusing {run_dir.name}, made before runs recorded their reward's code: if the reward was edited "
            "since, move that folder away and run this again")
        return True
    k = 1
    while (aside := run_dir.with_name(f"{run_dir.name}.old{k}")).exists():
        k += 1
    run_dir.rename(aside)
    log(f"  {run_dir.name} was trained with another reward or other settings; kept as {aside.name}, training again")
    return False
