"""Reward sandbox: validate generated reward code before any training.

    result = validate_reward(source)
    if not result.ok: print(result.errors)

Checks, in order:
  1. it parses, defines `reward(state)`, and passes static rules: imports only from
     the allowlist (math, numpy), no dunder access, no banned names (open, eval, ...);
  2. in a separate Python process with a timeout, it runs on sample states without
     error and returns finite floats inside a sane range, quickly enough to train on.

Generated reward code only ever runs here and in sim. It never runs against the arm.
    uv run python -m rocky.learn.sandbox experiments/rewards/manual.py
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType

import numpy as np

from rocky.learn.reward_io import ALLOWED_IMPORTS
from rocky.sim.rewards import STATE_SHAPES

MAX_ABS_REWARD = 1000.0  # per step; a 100-step return stays within 1e5
MAX_SOURCE_CHARS = 20_000
MAX_SECONDS_PER_CALL = 0.002  # the env does ~5,000 steps/s; a slow reward would dominate training
TIMEOUT_S = 20.0
BANNED_NAMES = {
    "open", "eval", "exec", "compile", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "__import__", "breakpoint", "exit", "quit", "help", "memoryview", "type", "object", "super", "print",
}
BANNED_ATTRS = {  # numpy's file, process, and loader surface
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt", "fromfile", "tofile",
    "memmap", "lib", "ctypeslib", "testing", "f2py", "distutils", "DataSource", "show_config", "dump", "dumps",
    "os", "sys", "system", "popen", "fromregex", "open_memmap", "open", "eval", "exec", "getattr", "setattr", "delattr",
}
ALLOWED_SUBMODULES = {"linalg", "random"}  # the parts of numpy that are modules of their own and that rewards may use


def _is_banned_member(name: str) -> bool:
    """Whether reward code may not reach this name in numpy or math, as an attribute or by importing it.
    Any module inside numpy other than ALLOWED_SUBMODULES counts: modules lead on to files and to builtins."""
    if name in BANNED_ATTRS or name == "*":
        return True
    inside = any(isinstance(getattr(m, name, None), ModuleType) for m in (np, np.linalg, np.random, math))
    return inside and name not in ALLOWED_SUBMODULES


@dataclass
class SandboxResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)  # reward min/max/mean/std, components, seconds per call

    def to_dict(self) -> dict:
        return asdict(self)


def static_check(source: str) -> list[str]:
    """Problems found without running the code (empty list means it passed)."""
    if len(source) > MAX_SOURCE_CHARS:
        return [f"source is {len(source)} characters; the limit is {MAX_SOURCE_CHARS}"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error on line {exc.lineno}: {exc.msg}"]
    errors = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS or "." in alias.name:
                    errors.append(f"line {line}: import of {alias.name!r} is not allowed (only {', '.join(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "") not in ALLOWED_IMPORTS:
                errors.append(f"line {line}: import from {node.module!r} is not allowed (only {', '.join(ALLOWED_IMPORTS)})")
            for alias in node.names:
                if alias.name.startswith("_") or _is_banned_member(alias.name):
                    errors.append(f"line {line}: import of {alias.name!r} from {node.module!r} is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                errors.append(f"line {line}: access to private attribute {node.attr!r} is not allowed")
            elif _is_banned_member(node.attr):
                errors.append(f"line {line}: attribute {node.attr!r} is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or node.id.startswith("__"):
                errors.append(f"line {line}: name {node.id!r} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.ClassDef, ast.While,
                               ast.With, ast.Lambda, ast.Yield, ast.YieldFrom, ast.Await)):
            errors.append(f"line {line}: {type(node).__name__} statements are not allowed in reward code")
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "reward" not in funcs:
        errors.append("no top-level `def reward(state)` found")
    elif len(funcs["reward"].args.args) != 1:
        errors.append("`reward` must take exactly one argument, the state dict")
    if "components" in funcs and len(funcs["components"].args.args) != 1:
        errors.append("`components` must take exactly one argument, the state dict")
    return errors


def sample_states(n: int = 300, seed: int = 0) -> list[dict]:
    """Varied states for dry runs: random rollouts, plus blocks placed on and near the target."""
    import gymnasium as gym

    import rocky.sim  # noqa: F401

    env = gym.make("RockyPush-v0", reward_fn=lambda s: 0.0)
    u = env.unwrapped
    rng = np.random.default_rng(seed)
    states = []
    env.reset(seed=seed)
    while len(states) < n:
        action = rng.uniform(-1, 1, 5)
        _, _, _, truncated, _ = env.step(action)
        s = u.state(action)
        kind = len(states) % 4
        if kind == 1:  # block exactly on the target
            s["block_pos"] = s["target_pos"].copy()
        elif kind == 2:  # block near the target, gripper next to the block
            s["block_pos"] = s["target_pos"] + np.append(rng.normal(0, 0.01, 2), 0)
            s["ee_pos"] = s["block_pos"] + rng.normal(0, 0.03, 3)
        states.append(s)
        if truncated or rng.random() < 0.05:
            env.reset()
    env.close()
    return states


_RUNNER = r"""
import json, math, sys, time
import numpy as np
sys.path.insert(0, sys.argv[3])
from rocky.learn.reward_io import compile_reward

source = open(sys.argv[1]).read()
states = [{k: np.array(v, dtype=float) for k, v in s.items()} for s in json.load(open(sys.argv[2]))]
limit = float(sys.argv[4])
errors, values, comps = [], [], {}
try:
    mod = compile_reward(source)
except Exception as exc:
    print(json.dumps({"errors": [f"failed to load: {type(exc).__name__}: {exc}"], "stats": {}})); sys.exit(0)
start = time.perf_counter()
for i, s in enumerate(states):
    before = {k: v.copy() for k, v in s.items()}
    try:
        r = mod.reward(s)
    except Exception as exc:
        errors.append(f"reward raised {type(exc).__name__} on sample state {i}: {exc}"); break
    if isinstance(r, bool) or not isinstance(r, (int, float, np.floating, np.integer)):
        errors.append(f"reward returned {type(r).__name__} on sample state {i}; it must return a float"); break
    r = float(r)
    if not math.isfinite(r):
        errors.append(f"reward returned {r} on sample state {i}; it must be finite"); break
    if abs(r) > limit:
        errors.append(f"reward returned {r:.3g} on sample state {i}; per-step reward must stay within +/-{limit:g}"); break
    if any(not np.array_equal(before[k], s[k]) for k in before) or set(s) != set(before):
        errors.append("reward modified the state dict; it must only read it"); break
    values.append(r)
seconds = (time.perf_counter() - start) / max(1, len(values))
if not errors and mod.components is not None:
    for i, s in enumerate(states):
        try:
            c = mod.components(s)
            assert isinstance(c, dict) and c, "components must return a non-empty dict"
            for k, v in c.items():
                v = float(v)
                assert math.isfinite(v), f"component {k!r} is not finite"
                comps.setdefault(str(k), []).append(v)
        except Exception as exc:
            errors.append(f"components failed on sample state {i}: {type(exc).__name__}: {exc}"); break
stats = {}
if values:
    v = np.array(values)
    stats = dict(n=len(v), min=float(v.min()), max=float(v.max()), mean=float(v.mean()), std=float(v.std()),
                 seconds_per_call=seconds,
                 components={k: dict(mean=float(np.mean(x)), min=float(np.min(x)), max=float(np.max(x))) for k, x in comps.items()})
    if not errors and float(v.std()) < 1e-9:
        errors.append("reward is the same on every sample state; it gives no learning signal")
print(json.dumps({"errors": errors, "stats": stats}))
"""


def validate_reward(source: str, states: list[dict] | None = None, timeout: float = TIMEOUT_S) -> SandboxResult:
    errors = static_check(source)
    if errors:
        return SandboxResult(False, errors)
    states = states if states is not None else sample_states()
    for s in states:
        if set(s) != set(STATE_SHAPES):
            raise ValueError("sample states do not match the state spec")
    repo = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "reward_src.py").write_text(source)
        (tmp / "states.json").write_text(json.dumps([{k: np.asarray(v).tolist() for k, v in s.items()} for s in states]))
        (tmp / "runner.py").write_text(_RUNNER)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(tmp / "runner.py"), str(tmp / "reward_src.py"), str(tmp / "states.json"),
                 str(repo), str(MAX_ABS_REWARD)],
                capture_output=True, text=True, timeout=timeout, cwd=tmp, env={"PATH": "/usr/bin:/bin"},
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, [f"reward code did not finish within {timeout:g} s on {len(states)} sample states"])
    try:
        out = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return SandboxResult(False, [f"sandbox process failed (exit {proc.returncode}): {proc.stderr.strip()[-500:]}"])
    errors, stats = out["errors"], out["stats"]
    if not errors and stats.get("seconds_per_call", 0) > MAX_SECONDS_PER_CALL:
        errors.append(f"reward takes {stats['seconds_per_call'] * 1e3:.1f} ms per call; the limit is {MAX_SECONDS_PER_CALL * 1e3:g} ms")
    return SandboxResult(not errors, errors, stats)


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Validate a reward file")
    p.add_argument("path", type=Path)
    result = validate_reward(p.parse_args(argv).path.read_text())
    print(json.dumps(result.to_dict(), indent=1))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
