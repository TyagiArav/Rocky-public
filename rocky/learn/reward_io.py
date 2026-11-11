"""Load reward source into callables, with imports limited to math and numpy.

This is not the security boundary (the sandbox's static checks and subprocess run
are); it keeps the namespace small so reward code behaves the same in the sandbox
and in training.
"""

from __future__ import annotations

import builtins
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

ALLOWED_IMPORTS = ("math", "numpy")
_SAFE_BUILTINS = (
    "abs all any bool dict enumerate float int len list max min pow range round sorted sum tuple zip "
    "isinstance True False None ValueError ZeroDivisionError Exception"
).split()


def _limited_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"reward code may import only {ALLOWED_IMPORTS}, not {name!r}")
    return builtins.__import__(name, globals, locals, fromlist, level)


@dataclass
class Reward:
    source: str
    reward: Callable[[dict], float]
    components: Callable[[dict], dict] | None
    name: str = "reward"


def compile_reward(source: str, name: str = "reward") -> Reward:
    safe = {k: getattr(builtins, k) for k in _SAFE_BUILTINS if hasattr(builtins, k)}
    safe["__import__"] = _limited_import
    ns = {"__builtins__": safe, "__name__": "reward_module", "np": np, "numpy": np, "math": math}
    exec(compile(source, f"<{name}>", "exec"), ns)
    fn = ns.get("reward")
    if not callable(fn):
        raise ValueError("reward source must define `def reward(state)`")
    comp = ns.get("components")
    return Reward(source, fn, comp if callable(comp) else None, name)


def load_reward(path: str | Path) -> Reward:
    path = Path(path)
    return compile_reward(path.read_text(), path.stem)
