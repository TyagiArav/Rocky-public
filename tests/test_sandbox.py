from pathlib import Path

import numpy as np
import pytest

from rocky.learn.reward_io import compile_reward, load_reward
from rocky.learn.sandbox import sample_states, static_check, validate_reward
from rocky.sim.rewards import MANUAL_REWARD_PATH, STATE_SHAPES, STATE_SPEC, manual_push_reward

REPO = Path(__file__).resolve().parents[1]

GOOD = """
import numpy as np

def components(state):
    d = float(np.linalg.norm(state["block_pos"][:2] - state["target_pos"][:2]))
    return {"dist": -d, "bonus": 1.0 if d < 0.02 else 0.0}

def reward(state):
    return sum(components(state).values())
"""


@pytest.fixture(scope="module")
def states():
    return sample_states(60, seed=1)


def test_sample_states_match_the_spec(states):
    for s in states:
        assert {k: v.shape[0] for k, v in s.items()} == STATE_SHAPES
    assert all(k in STATE_SPEC for k in STATE_SHAPES)


def test_good_reward_passes_with_stats(states):
    r = validate_reward(GOOD, states)
    assert r.ok, r.errors
    assert r.stats["n"] == 60 and set(r.stats["components"]) == {"dist", "bonus"}
    assert r.stats["min"] <= r.stats["mean"] <= r.stats["max"]


def test_manual_reward_is_a_reward_file_that_passes(states):
    assert validate_reward(MANUAL_REWARD_PATH.read_text(), states).ok
    assert manual_push_reward(states[0]) == load_reward(MANUAL_REWARD_PATH).reward(states[0])


@pytest.mark.parametrize("src, why", [
    ("def reward(state:\n  return 0", "syntax"),
    ("x = 1", "no top-level"),
    ("def reward(state, extra):\n    return 0.0", "exactly one argument"),
    ("import os\ndef reward(state):\n    return 0.0", "import of 'os'"),
    ("import numpy.ctypeslib\ndef reward(state):\n    return 0.0", "not allowed"),
    ("from subprocess import run\ndef reward(state):\n    return 0.0", "import from"),
    ("def reward(state):\n    return float(open('/etc/passwd').read()[0])", "'open'"),
    ("def reward(state):\n    return eval('1')", "'eval'"),
    ("def reward(state):\n    return state.__class__.__name__", "private attribute"),
    ("import numpy as np\ndef reward(state):\n    np.save('x', state['ee_pos'])\n    return 0.0", "'save'"),
    ("def reward(state):\n    while True:\n        pass", "While"),
    ("def reward(state):\n    return __builtins__", "__builtins__"),
    ("from numpy import savetxt as s\ndef reward(state):\n    s('x', [1.0])\n    return 0.0", "import of 'savetxt'"),
    ("from numpy import load\ndef reward(state):\n    return 0.0", "import of 'load'"),
    ("from numpy import ma\ndef reward(state):\n    return 0.0", "import of 'ma'"),
    ("from numpy import _core\ndef reward(state):\n    return 0.0", "import of '_core'"),
    ("from numpy import *\ndef reward(state):\n    return 0.0", "import of '*'"),
    ("import numpy as np\ndef reward(state):\n    np.ma.core.builtins.open('x', 'w')\n    return 0.0", "'ma'"),
    ("import numpy as np\ndef reward(state):\n    np.fromregex('x', 'y', float)\n    return 0.0", "'fromregex'"),
])
def test_static_rules_reject(src, why):
    errors = static_check(src)
    assert errors and any(why in e for e in errors), errors
    assert not validate_reward(src, []).ok  # never reaches the subprocess


@pytest.mark.parametrize("body, why", [
    ("return state['no_such_key'][0]", "KeyError"),
    ("return float('nan')", "finite"),
    ("return float('inf')", "finite"),
    ("return 1e9 * state['ee_pos'][0]", "within"),
    ("return 'high'", "must return a float"),
    ("return None", "must return a float"),
    ("return state['ee_pos']", "must return a float"),
    ("return 1.0", "no learning signal"),
    ("state['block_pos'][0] = 0.0\n    return float(state['ee_pos'][0])", "modified the state"),
    ("return 1.0 / (state['action'][0] - state['action'][0])", "finite"),
])
def test_runtime_checks_reject(states, body, why):
    r = validate_reward(f"def reward(state):\n    {body}\n", states)
    assert not r.ok and any(why in e for e in r.errors), r.errors


def test_slow_or_hanging_reward_is_stopped(states):
    src = "def reward(state):\n    x = 0.0\n    for i in range(10**9):\n        x += i\n    return x\n"
    r = validate_reward(src, states, timeout=2.0)
    assert not r.ok and "did not finish" in r.errors[0]


def test_bad_components_reported(states):
    src = "def components(state):\n    return {'a': float('nan')}\ndef reward(state):\n    return float(state['ee_pos'][0])\n"
    r = validate_reward(src, states)
    assert not r.ok and "components failed" in r.errors[0]


def test_loader_blocks_imports_even_without_the_static_check():
    with pytest.raises(ImportError):
        compile_reward("import os\ndef reward(state):\n    return 0.0")
    with pytest.raises(ValueError):
        compile_reward("x = 1")
    assert compile_reward(GOOD).components is not None


def test_ordinary_numpy_imports_and_every_reward_in_the_repo_still_pass():
    ok = "from numpy import exp, clip, linalg\n"
    assert static_check(ok + "import numpy as np\ndef reward(state):\n    return float(np.linalg.norm(state['ee_pos']) + exp(0.0))") == []
    files = [p for d in ("experiments/rewards", "experiments/results") for p in (REPO / d).rglob("*.py")]
    assert len(files) > 10
    assert {str(p): e for p in files if (e := static_check(p.read_text()))} == {}
