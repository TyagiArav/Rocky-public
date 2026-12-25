import json
from datetime import datetime

import pytest
import yaml

from rocky.brain.gemini import CONFIG_PATH, BudgetExceeded, GeminiClient, ReplayMiss

PRICING = {"cheap": {"input": 1.0, "output": 4.0}, "er": {"input": 2.0, "output": 10.0}}


class FakeTransport:
    def __init__(self):
        self.calls = []

    def __call__(self, model, system, prompt, media, options):
        self.calls.append((model, prompt, len(media)))
        return dict(text=f"reply to: {prompt}", input_tokens=1000, output_tokens=500, function_calls=[])


def make(tmp_path, mode="auto", limit=1.0, clock=None):
    t = FakeTransport()
    c = GeminiClient({"reward": "cheap", "spatial": "er"}, PRICING, limit, tmp_path, mode, transport=t,
                     clock=clock or (lambda: datetime(2026, 11, 11, 12, 0, 0)))
    return c, t


def test_call_logs_prompt_media_model_reply_and_cost(tmp_path):
    c, t = make(tmp_path)
    r = c.call("reward", "write a reward", images=[b"\x89PNG-one"], video=b"mp4-bytes", tag="pilot")
    assert r.text == "reply to: write a reward" and r.model == "cheap" and not r.replayed
    assert r.cost_usd == pytest.approx((1000 * 1.0 + 500 * 4.0) / 1e6)
    entry = next(tmp_path.glob("2026-11-11/*_reward_*"))
    req = json.loads((entry / "request.json").read_text())
    assert req["model"] == "cheap" and req["prompt"] == "write a reward" and req["tag"] == "pilot"
    assert [m["mime_type"] for m in req["media"]] == ["image/png", "video/mp4"]
    assert (entry / "media_0.png").read_bytes() == b"\x89PNG-one"
    assert (entry / "media_1.mp4").read_bytes() == b"mp4-bytes"
    assert json.loads((entry / "reply.json").read_text())["text"] == r.text
    assert t.calls == [("cheap", "write a reward", 2)]


def test_job_picks_the_model(tmp_path):
    c, t = make(tmp_path)
    c.call("spatial", "point at the block")
    assert t.calls[0][0] == "er"
    with pytest.raises(KeyError):
        c.call("poetry", "hi")


def test_replay_reads_the_log_and_makes_no_live_call(tmp_path):
    c, t = make(tmp_path)
    first = c.call("reward", "p", images=[b"img"])
    replay, t2 = make(tmp_path, mode="replay")
    again = replay.call("reward", "p", images=[b"img"])
    assert again.replayed and again.text == first.text and again.cost_usd == first.cost_usd
    assert t2.calls == []
    assert replay.spent_today() == pytest.approx(first.cost_usd)  # replays add nothing to the ledger


def test_replay_miss_raises_instead_of_calling(tmp_path):
    c, t = make(tmp_path, mode="replay")
    with pytest.raises(ReplayMiss):
        c.call("reward", "never asked before")
    assert t.calls == []
    c.call("reward", "never asked before", live=True)  # only when asked to
    assert len(t.calls) == 1


def test_different_prompt_media_or_nonce_is_a_different_call(tmp_path):
    c, t = make(tmp_path)
    c.call("reward", "p")
    c.call("reward", "p")  # identical: replayed in auto mode
    c.call("reward", "p", nonce="revision-2")
    c.call("reward", "p", images=[b"x"])
    c.call("reward", "q")
    assert len(t.calls) == 4


def test_daily_limit_refuses_further_live_calls(tmp_path):
    per_call = (1000 * 1.0 + 500 * 4.0) / 1e6
    c, t = make(tmp_path, limit=per_call * 2.5)
    for i in range(3):
        c.call("reward", f"p{i}")
    with pytest.raises(BudgetExceeded):
        c.call("reward", "p3")
    assert len(t.calls) == 3
    assert c.call("reward", "p0").replayed  # logged replies still work at the limit
    tomorrow, t2 = make(tmp_path, limit=per_call * 2.5, clock=lambda: datetime(2026, 11, 12, 9, 0, 0))
    tomorrow.call("reward", "p3")  # the limit is per day
    assert len(t2.calls) == 1


def test_model_without_a_price_is_refused_before_calling(tmp_path):
    t = FakeTransport()
    c = GeminiClient({"reward": "mystery"}, PRICING, 1.0, tmp_path, "live", transport=t)
    with pytest.raises(KeyError):
        c.call("reward", "p")
    assert t.calls == []


def test_repo_config_is_consistent_and_defaults_to_replay():
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    assert cfg["mode"] == "replay" and cfg["daily_limit_usd"] > 0
    assert set(cfg["jobs"]) >= {"reward", "spatial"}
    assert cfg["jobs"]["reward"] != cfg["jobs"]["spatial"]  # cheaper general model writes rewards
    assert "robotics-er" in cfg["jobs"]["spatial"]
    assert all(m in cfg["pricing"] for m in cfg["jobs"].values())


def test_network_errors_are_retried_and_other_errors_are_not(tmp_path):
    c, t = make(tmp_path)
    waits, failures = [], [ConnectionError("no route"), TimeoutError("slow")]

    def flaky(*args):
        if failures:
            raise failures.pop(0)
        return t(*args)

    c.transport, c.sleep = flaky, waits.append
    assert c.call("reward", "hello").text == "reply to: hello"
    assert waits == [5, 30] and len(t.calls) == 1

    def broken(*args):
        raise ValueError("bad request")

    c.transport = broken
    with pytest.raises(ValueError):
        c.call("reward", "another prompt")
    assert waits == [5, 30]


def test_network_retries_give_up(tmp_path):
    c, _ = make(tmp_path)
    waits = []

    def down(*args):
        try:
            raise OSError("dns")
        except OSError as inner:
            raise ConnectionError("unreachable") from inner

    c.transport, c.sleep = down, waits.append
    with pytest.raises(ConnectionError):
        c.call("reward", "hello")
    assert waits == [5, 30, 120, 300, 600]
    assert not list(tmp_path.glob("*/*_reward_*"))  # nothing logged or charged for a call that never returned


def test_a_powered_arm_does_not_wait_long_for_the_network(tmp_path):
    c, t = make(tmp_path)
    waits, timeouts = [], []

    def down(model, system, prompt, media, options):
        timeouts.append(options["timeout_ms"])
        raise ConnectionError("no network")

    c.transport, c.sleep = down, waits.append
    with pytest.raises(ConnectionError):
        c.for_powered_arm().call("reward", "p")
    assert waits == [2, 5] and sum(waits) + sum(timeouts) / 1000 < 200
