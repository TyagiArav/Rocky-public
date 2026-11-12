from pathlib import Path

import pytest

from rocky.learn.plots import make_all

RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "results" / "push_rewards"


@pytest.mark.skipif(not (RESULTS / "summary.json").exists(), reason="no committed experiment results")
def test_figures_render_from_committed_results(tmp_path):
    paths = make_all(RESULTS, out=tmp_path)
    assert {p.name for p in paths} == {f"{n}.{e}" for n in ("learning_curves", "heldout", "judging") for e in ("png", "pdf")}
    assert all(p.stat().st_size > 5000 for p in paths)
