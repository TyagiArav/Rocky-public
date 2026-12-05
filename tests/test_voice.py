from datetime import datetime

import pytest

from rocky.brain import voice
from rocky.brain.gemini import GeminiClient
from rocky.io.backends import SimBackend
from rocky.tools.api import Rocky

PUSH = {"name": "push", "args": {"object": "block"}}


class Fake:
    """Fake Gemini: the transcribe model returns `heard`; the dispatch model calls push once, then finishes."""

    def __init__(self, heard):
        self.heard, self.seen = heard, []

    def __call__(self, model, system, prompt, media, options):
        self.seen.append(dict(model=model, prompt=prompt, media=[(m.mime_type, m.data) for m in media]))
        out = dict(input_tokens=100, output_tokens=10, function_calls=[], text="")
        if model == "flash":
            return {**out, "text": self.heard}
        if sum(s["model"] == "er" for s in self.seen) == 1:
            return {**out, "function_calls": [PUSH], "model_content": {"role": "model", "parts": [{"function_call": PUSH}]}}
        return {**out, "text": "Done."}


def client(tmp_path, heard):
    t = Fake(heard)
    prices = {"er": {"input": 1.0, "output": 5.0}, "flash": {"input": 0.75, "output": 3.75}}
    return GeminiClient({"dispatch": "er", "transcribe": "flash"}, prices, 5.0, tmp_path, "auto", transport=t,
                        clock=lambda: datetime(2026, 12, 5, 12)), t


def no_microphone(*a, **k):
    raise AssertionError("the microphone must not be used here")


def test_transcribe_sends_the_clip_as_audio_and_logs_it(tmp_path):
    c, t = client(tmp_path, '  "Push the red block\nto the target."  ')
    assert voice.transcribe(c, b"RIFFfake") == "Push the red block to the target."
    assert t.seen[0]["model"] == "flash" and t.seen[0]["media"] == [("audio/wav", b"RIFFfake")]
    assert [p.read_bytes() for p in tmp_path.glob("*/*_transcribe_*/media_0.wav")] == [b"RIFFfake"]
    assert voice.transcribe(c, b"RIFFfake") == "Push the red block to the target." and len(t.seen) == 1  # replayed
    voice.transcribe(c, b"RIFFother")
    assert len(t.seen) == 2  # a different clip is a different call


def test_audio_does_not_change_the_replay_key_of_calls_without_it(tmp_path):
    c, _ = client(tmp_path, "x")
    assert c.call("transcribe", "p").key == c.key("flash", None, "p", [], {}, "")
    assert c.call("transcribe", "p", audio=b"a").key != c.call("transcribe", "p").key


def test_heard_text_is_passed_to_run_command(tmp_path, monkeypatch):
    monkeypatch.setattr(voice, "record", lambda seconds: b"RIFFmic")
    rocky = Rocky(SimBackend())
    c, t = client(tmp_path, "push the block to the target")
    out = voice.listen_and_run(rocky, c, seconds=2)
    assert out["heard"] == out["command"] == "push the block to the target"
    assert out["success"] and out["calls"] == [PUSH]
    assert t.seen[0]["media"] == [("audio/wav", b"RIFFmic")]
    assert "User request: push the block to the target" in t.seen[1]["prompt"]


def test_dry_run_shows_the_calls_without_running_them(tmp_path, monkeypatch):
    monkeypatch.setattr(voice, "record", lambda seconds: b"RIFFmic")
    rocky = Rocky(SimBackend())
    before = rocky.robot.locate("block").copy()
    out = voice.listen_and_run(rocky, client(tmp_path, "push the block")[0], execute=False)
    assert out["calls"] == [PUSH] and out["results"] == [] and not out["success"]
    assert (rocky.robot.locate("block") == before).all()


def test_empty_transcription_runs_no_command(tmp_path, monkeypatch):
    monkeypatch.setattr(voice, "record", lambda seconds: b"RIFFmic")
    monkeypatch.setattr(voice, "run_command", lambda *a, **k: pytest.fail("run_command must not be called"))
    c, t = client(tmp_path, ' "" \n')
    out = voice.listen_and_run(object(), c)
    assert out["success"] is False and out["heard"] == "" and out["calls"] == [] and len(t.seen) == 1


def test_wav_file_is_used_instead_of_the_microphone(tmp_path, monkeypatch):
    monkeypatch.setattr(voice, "record", no_microphone)
    seen = []
    monkeypatch.setattr(voice, "run_command", lambda text, rocky, client, execute=True:
                        seen.append((text, execute)) or dict(command=text, success=True, calls=[]))
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFFfile")
    c, t = client(tmp_path / "logs", "touch the block")
    out = voice.listen_and_run(object(), c, wav_path=wav, execute=False)
    assert t.seen[0]["media"] == [("audio/wav", b"RIFFfile")]
    assert seen == [("touch the block", False)] and out["heard"] == "touch the block" and out["success"]
