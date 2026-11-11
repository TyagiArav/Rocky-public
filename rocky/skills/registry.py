"""Skill registry. Every skill has one signature: skill(robot, **args) -> SkillResult.

Arguments are checked against the skill's declared parameters before it runs, so
a caller (Gemini, Claude, the CLI) can only pass named, bounded values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class SkillResult:
    success: bool
    message: str = ""
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(success=self.success, message=self.message, **self.data)


@dataclass
class Skill:
    name: str
    fn: Callable[..., SkillResult]
    description: str
    params: dict[str, str]  # name -> human description; names ending in "?" are optional


SKILLS: dict[str, Skill] = {}


def skill(name: str, description: str, params: dict[str, str]):
    def wrap(fn):
        SKILLS[name] = Skill(name, fn, description, params)
        return fn
    return wrap


def run_skill(robot, name: str, args: dict[str, Any] | None = None) -> SkillResult:
    args = dict(args or {})
    if name not in SKILLS:
        return SkillResult(False, f"unknown skill {name!r}; available: {sorted(SKILLS)}")
    sk = SKILLS[name]
    allowed = {p.rstrip("?") for p in sk.params}
    required = {p for p in sk.params if not p.endswith("?")}
    if unknown := set(args) - allowed:
        return SkillResult(False, f"{name}: unknown argument(s) {sorted(unknown)}; takes {sorted(allowed)}")
    if missing := required - set(args):
        return SkillResult(False, f"{name}: missing argument(s) {sorted(missing)}")
    if robot.shim.stopped:
        return SkillResult(False, "robot is stopped; reset before running skills")
    try:
        return sk.fn(robot, **args)
    except (ValueError, KeyError) as exc:  # bad arguments, workspace violations, unknown objects
        return SkillResult(False, f"{name}: {exc.args[0] if exc.args else exc}")
