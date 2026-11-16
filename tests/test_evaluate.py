import json

import numpy as np

from rocky.learn.evaluate import HELDOUT_PATH, HELDOUT_SEED, VALIDATION_SEED, evaluate, load_heldout, make_configs


def test_heldout_file_is_the_fixed_set():
    meta = json.loads(HELDOUT_PATH.read_text())
    configs = meta["configs"]
    assert len(configs) == 50 and meta["seed"] == HELDOUT_SEED
    # Regenerating gives the same file. Compared to 1e-12 because the last bit differs between
    # machines (Mac vs the Linux cluster); runs score on the file, never on a regenerated set.
    again = make_configs(50, HELDOUT_SEED)
    assert [list(c) for c in configs] == [list(c) for c in again]
    for a, b in zip(configs, again):
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-12)
    assert configs == load_heldout()


def test_heldout_and_validation_sets_differ():
    held = {tuple(c["block_xy"]) for c in load_heldout()}
    val = {tuple(c["block_xy"]) for c in make_configs(20, VALIDATION_SEED)}
    assert not held & val


def test_evaluate_is_deterministic_and_idle_policy_fails():
    configs = load_heldout()[:5]
    idle = lambda obs: np.zeros(5)
    a, b = evaluate(idle, configs), evaluate(idle, configs)
    assert a == b
    assert a["n"] == 5 and a["success_rate"] == 0.0
    # with the arm idle the block never moves, so final distance is the start-to-target distance
    for ep, cfg in zip(a["episodes"], configs):
        want = np.linalg.norm(np.subtract(cfg["target_xy"], cfg["block_xy"]))
        assert abs(ep["final_dist"] - want) < 2e-3
