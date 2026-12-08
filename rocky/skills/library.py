"""Learned-skill library: trained policies on disk, each with the objects it covers.

    data/skills/library.json           one entry per learned skill
    data/skills/<name>/policy.zip      its Stable-Baselines3 policy (a learned push)

A learned pick-and-place has no policy file: what was learned is a set of numbers for the grasp routine
(rocky.skills.grasp), kept in its entry as `params`.

An entry covers an object when the shape matches and the object's bounding-box half-extents lie
inside the size range the policy was trained on. An object no entry covers is unfamiliar: that is
the curiosity loop's trigger.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LIBRARY_DIR = REPO / "data" / "skills"
TABLE_SLACK_M = 0.005  # a policy is used only on a table this close to the height it trained at
SIZE_SLACK_M = 0.001  # measurement noise allowed at the edge of a trained size range


class SkillLibrary:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else LIBRARY_DIR
        self.index = self.root / "library.json"

    def entries(self) -> list[dict]:
        return json.loads(self.index.read_text()) if self.index.exists() else []

    def get(self, name: str) -> dict:
        for e in self.entries():
            if e["name"] == name:
                return e
        raise KeyError(f"no learned skill named {name!r}")

    def policy_path(self, entry: dict) -> Path:
        return self.root / entry["name"] / "policy.zip"

    @staticmethod
    def covers(entry: dict, shape: str, half_extents) -> bool:
        h = np.asarray(half_extents, dtype=float)
        return (entry["shape"] == shape and bool(np.all(h >= np.asarray(entry["half_size_low"]) - SIZE_SLACK_M))
                and bool(np.all(h <= np.asarray(entry["half_size_high"]) + SIZE_SLACK_M)))

    def find(self, shape: str, half_extents, interaction: str = "push", table_z: float = 0.0) -> dict | None:
        """The covering skill with the best held-out score, or None if the object is unfamiliar.

        A skill counts only if it was trained with the table at this height (within TABLE_SLACK_M): the
        policy sees absolute heights, so one trained at another height is a different task."""
        hits = [e for e in self.entries() if e["interaction"] == interaction and self.covers(e, shape, half_extents)
                and abs(e.get("env_kwargs", {}).get("table_z", 0.0) - table_z) <= TABLE_SLACK_M]
        return max(hits, key=lambda e: e["heldout_success"]) if hits else None

    def unique_name(self, base: str) -> str:
        taken = {e["name"] for e in self.entries()}
        name, i = base, 2
        while name in taken:
            name, i = f"{base}_{i}", i + 1
        return name

    def add(self, name: str, policy: Path | None, shape: str, half_size_low, half_size_high, env_kwargs: dict,
            heldout_success: float, interaction: str = "push", **info) -> dict:
        """Copy a policy into the library and record what it covers. Extra keyword arguments are kept as notes."""
        if any(e["name"] == name for e in self.entries()):
            raise ValueError(f"the library already has a skill named {name!r}")
        entry = dict(name=name, interaction=interaction, shape=shape,
                     half_size_low=[float(v) for v in half_size_low], half_size_high=[float(v) for v in half_size_high],
                     env_kwargs=env_kwargs, heldout_success=float(heldout_success),
                     added=time.strftime("%Y-%m-%d %H:%M"), **info)
        self.root.mkdir(parents=True, exist_ok=True)
        if policy is not None:
            (self.root / name).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(policy, self.root / name / "policy.zip")
        self.index.write_text(json.dumps(self.entries() + [entry], indent=1))
        return entry
