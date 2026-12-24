"""The only path for any Gemini call.

    client = GeminiClient.from_config()                 # mode from config (replay by default)
    reply = client.call("reward", prompt, images=[png_bytes], tag="one_shot")
    reply.text, reply.cost_usd, reply.replayed

Every call is logged under data/gemini_logs/<date>/<time>_<job>_<key>/ with its
prompt, media, model ID, reply, token counts, and estimated cost. Replay mode
answers from those logs and makes no network call. Live calls are refused once
today's estimated spend reaches `daily_limit_usd`.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / "experiments" / "configs" / "gemini.yaml"
MODES = ("replay", "live", "auto")


class ReplayMiss(LookupError):
    """Replay mode was asked for a call that has no logged reply."""


class BudgetExceeded(RuntimeError):
    """Today's estimated Gemini spend has reached the daily limit."""


@dataclass
class Media:
    data: bytes
    mime_type: str  # image/png, video/mp4, audio/wav, ...

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.data).hexdigest()[:16]

    @property
    def ext(self) -> str:
        return self.mime_type.split("/")[1]


@dataclass
class Reply:
    text: str
    model: str
    job: str
    key: str
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens, which are billed as output
    cost_usd: float = 0.0
    replayed: bool = False
    log_dir: str = ""
    function_calls: list = field(default_factory=list)
    model_content: dict | None = None  # raw reply content, passed back in `turns` for multi-turn function calling


# transport(model, system, prompt, media, options) -> dict(text, input_tokens, output_tokens, function_calls)
Transport = Callable[[str, str | None, str, list[Media], dict], dict]


def _load_env_key() -> str:
    from dotenv import dotenv_values

    values = dotenv_values(REPO / ".env")
    key = os.environ.get("GEMINI_API_KEY") or values.get("GEMINI_API_KEY") or values.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("no GEMINI_API_KEY in .env; add a restricted key (unrestricted keys get a 403)")
    return key


NETWORK_RETRY_WAITS_S = (5, 30, 120, 300, 600)
# A request left open across a laptop sleep never returns on its own; time it out so it is retried.
REQUEST_TIMEOUT_MS = 600_000
# While the real arm is powered it holds its pose in the air until Gemini answers, so give up within minutes.
ARMED_RETRY_WAITS_S = (2, 5)
ARMED_TIMEOUT_MS = 60_000


def _is_network_error(exc: BaseException) -> bool:
    """True for connection failures and timeouts (no reply was received, so nothing was billed)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (ConnectionError, TimeoutError)) or type(exc).__name__ in (
                "ConnectError", "ConnectTimeout", "ReadTimeout", "ReadError", "RemoteProtocolError", "NetworkError"):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _find_function_calls(node, found=None) -> list:
    found = [] if found is None else found
    if isinstance(node, dict):
        if node.get("type") == "function_call" and node.get("name"):
            found.append(dict(name=node["name"], args=dict(node.get("arguments") or node.get("args") or {})))
        for v in node.values():
            _find_function_calls(v, found)
    elif isinstance(node, list):
        for v in node:
            _find_function_calls(v, found)
    return found


def _interactions_call(client, model, system, prompt, media, options) -> dict:
    """Interactions API: the only endpoint the Robotics-ER models are served on."""
    import base64

    kinds = {"image": "image", "video": "video", "audio": "audio"}
    content = [dict(type=kinds[m.mime_type.split("/")[0]], data=base64.b64encode(m.data).decode(), mime_type=m.mime_type)
               for m in media]
    content.append(dict(type="text", text=prompt))
    body = dict(model=model, input=content)
    if system:
        body["system_instruction"] = system
    gen = {k: options[k] for k in ("temperature", "thinking_level", "max_output_tokens") if options.get(k) is not None}
    if gen:
        body["generation_config"] = gen
    if options.get("tools"):
        body["tools"] = [dict(type="function", **t) for t in options["tools"]]
    resp = client.interactions.create(**body)
    usage = resp.usage
    out = (getattr(usage, "total_output_tokens", 0) or 0) + (getattr(usage, "total_thought_tokens", 0) or 0)
    return dict(text=getattr(resp, "output_text", None) or "", input_tokens=getattr(usage, "total_input_tokens", 0) or 0,
                output_tokens=out, function_calls=_find_function_calls(resp.model_dump(mode="json")))


def google_transport(model: str, system: str | None, prompt: str, media: list[Media], options: dict) -> dict:
    """Live call through the google-genai SDK. `options["tools"]` is a list of
    {name, description, parameters (JSON schema)} function declarations."""
    from google import genai
    from google.genai import types

    # Preview models (Robotics-ER among them) are served only on v1beta; the SDK's default is v1.
    client = genai.Client(api_key=_load_env_key(),
                          http_options=types.HttpOptions(api_version=options.get("api_version") or "v1beta",
                                                         timeout=options.get("timeout_ms") or REQUEST_TIMEOUT_MS))
    if options.get("api") == "interactions":
        return _interactions_call(client, model, system, prompt, media, options)
    parts = [types.Part.from_bytes(data=m.data, mime_type=m.mime_type) for m in media]
    parts.append(types.Part.from_text(text=prompt))
    cfg = {}
    if system:
        cfg["system_instruction"] = system
    for k in ("temperature", "max_output_tokens", "response_mime_type"):
        if options.get(k) is not None:
            cfg[k] = options[k]
    if options.get("tools"):
        cfg["tools"] = [dict(function_declarations=options["tools"])]
    if options.get("thinking_level"):
        cfg["thinking_config"] = types.ThinkingConfig(thinking_level=options["thinking_level"])
    contents = [types.Content(role="user", parts=parts)]
    for turn in options.get("turns") or []:  # earlier model replies and the results of the calls they made
        contents.append(types.Content.model_validate(turn["model_content"]))
        contents.append(types.Content(role="user", parts=[
            types.Part.from_function_response(name=r["name"], response=r["response"]) for r in turn["responses"]]))
    resp = client.models.generate_content(model=model, contents=contents, config=types.GenerateContentConfig(**cfg))
    usage = resp.usage_metadata
    out_tokens = (getattr(usage, "candidates_token_count", 0) or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
    calls = [dict(name=fc.name, args=dict(fc.args or {})) for fc in (resp.function_calls or [])]
    cand = resp.candidates[0].content if resp.candidates else None
    text = "".join(p.text for p in (cand.parts if cand and cand.parts else []) if p.text and not p.thought)
    # The raw model content (including thought signatures) must be sent back unchanged on the next turn.
    raw = cand.model_dump(mode="json", exclude_none=True) if cand else None
    return dict(text=text, input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                output_tokens=out_tokens, function_calls=calls, model_content=raw)


class GeminiClient:
    def __init__(self, jobs: dict, pricing: dict, daily_limit_usd: float, log_dir: Path, mode: str = "replay",
                 transport: Transport | None = None, clock: Callable[[], datetime] = datetime.now,
                 apis: dict | None = None, api_version: str = "v1beta"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.jobs, self.pricing = dict(jobs), dict(pricing)
        self.api_version = api_version
        self.apis = dict(apis or {})  # model -> "interactions" for models not served by generateContent
        self.daily_limit_usd = float(daily_limit_usd)
        self.log_dir = Path(log_dir)
        self.mode = mode
        self.transport = transport or google_transport
        self.clock = clock
        self.sleep = time.sleep  # replaced in tests
        self.retry_waits, self.timeout_ms = NETWORK_RETRY_WAITS_S, REQUEST_TIMEOUT_MS

    def for_powered_arm(self) -> "GeminiClient":
        """Short waits, for calls made while the arm is powered. An error then rests the arm (see the CLI)."""
        self.retry_waits, self.timeout_ms = ARMED_RETRY_WAITS_S, ARMED_TIMEOUT_MS
        return self

    @classmethod
    def from_config(cls, path: Path = CONFIG_PATH, mode: str | None = None, **kw) -> "GeminiClient":
        cfg = yaml.safe_load(Path(path).read_text())
        return cls(cfg["jobs"], cfg["pricing"], cfg["daily_limit_usd"], REPO / cfg["log_dir"],
                   mode or os.environ.get("ROCKY_GEMINI_MODE") or cfg.get("mode", "replay"),
                   apis=cfg.get("apis"), api_version=cfg.get("api_version", "v1beta"), **kw)

    # ---- cost -------------------------------------------------------------------
    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        if model not in self.pricing:
            raise KeyError(f"no pricing for model {model!r} in the Gemini config; add it before calling")
        p = self.pricing[model]
        return (input_tokens * p["input"] + output_tokens * p["output"]) / 1e6

    @property
    def ledger(self) -> Path:
        return self.log_dir / "ledger.jsonl"

    def spent_today(self) -> float:
        today = self.clock().strftime("%Y-%m-%d")
        if not self.ledger.exists():
            return 0.0
        rows = [json.loads(line) for line in self.ledger.read_text().splitlines() if line.strip()]
        return sum(r["cost_usd"] for r in rows if r["date"] == today)

    # ---- the call ---------------------------------------------------------------
    def key(self, model: str, system: str | None, prompt: str, media: list[Media], options: dict, nonce: str) -> str:
        blob = json.dumps([model, system, prompt, [m.sha for m in media],
                           {k: v for k, v in sorted(options.items()) if k != "tools"},
                           json.dumps(options.get("tools"), sort_keys=True, default=str), nonce])
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def find_logged(self, key: str) -> Path | None:
        hits = sorted(self.log_dir.glob(f"*/*_{key}/reply.json"))
        return hits[-1].parent if hits else None

    def call(self, job: str, prompt: str, images: list[bytes] = (), video: bytes | list[bytes] | None = None,
             system: str | None = None, tag: str = "", nonce: str = "", live: bool | None = None,
             audio: bytes | None = None, **options) -> Reply:
        """Ask Gemini. `job` picks the model. `nonce` separates deliberately repeated identical prompts.

        Options: temperature, thinking_level, max_output_tokens, response_mime_type, tools (function
        declarations), and turns: [{model_content, responses: [{name, response}]}] to continue a
        function-calling exchange after running the calls from an earlier reply.

        `live=True` forces a network call for this one call; otherwise the client's mode decides.
        `audio` is one WAV clip; it is logged and keyed like the other media.
        """
        if job not in self.jobs:
            raise KeyError(f"unknown job {job!r}; configured jobs: {sorted(self.jobs)}")
        model = self.jobs[job]
        if self.apis.get(model):
            options["api"] = self.apis[model]
        videos = [video] if isinstance(video, bytes) else list(video or [])
        media = [Media(b, "image/png") for b in images] + [Media(v, "video/mp4") for v in videos]
        if audio is not None:  # appended only when given, so calls without audio keep their replay keys
            media.append(Media(audio, "audio/wav"))
        key = self.key(model, system, prompt, media, options, nonce)

        transport_options = dict(options, api_version=self.api_version, timeout_ms=self.timeout_ms)  # not part of the replay key
        mode = "live" if live else self.mode
        logged = self.find_logged(key) if mode in ("replay", "auto") else None
        if logged is not None:
            r = json.loads((logged / "reply.json").read_text())
            return Reply(r["text"], model, job, key, r["input_tokens"], r["output_tokens"], r["cost_usd"],
                         replayed=True, log_dir=str(logged), function_calls=r.get("function_calls", []),
                         model_content=r.get("model_content"))
        if mode == "replay":
            raise ReplayMiss(f"no logged reply for job {job!r} (key {key}, tag {tag!r}); "
                             "rerun with mode 'auto' or 'live' to make the call")

        self.cost(model, 0, 0)  # fail before spending if the model has no price
        spent = self.spent_today()
        if spent >= self.daily_limit_usd:
            raise BudgetExceeded(f"Gemini spend today is ${spent:.2f}, at the daily limit of "
                                 f"${self.daily_limit_usd:.2f}; raise daily_limit_usd in the config to continue")

        t0 = time.time()
        for wait in (*self.retry_waits, None):  # a dropped connection should not end an hours-long run
            try:
                out = self.transport(model, system, prompt, media, transport_options)
                break
            except Exception as exc:
                if wait is None or not _is_network_error(exc):
                    raise
                print(f"Gemini call failed with a network error ({type(exc).__name__}); retrying in {wait}s", flush=True)
                self.sleep(wait)
        cost = self.cost(model, out["input_tokens"], out["output_tokens"])
        now = self.clock()
        entry = self.log_dir / now.strftime("%Y-%m-%d") / f"{now.strftime('%H%M%S')}_{job}_{key}"
        entry.mkdir(parents=True, exist_ok=True)
        media_names = []
        for i, m in enumerate(media):
            name = f"media_{i}.{m.ext}"
            (entry / name).write_bytes(m.data)
            media_names.append(dict(file=name, mime_type=m.mime_type, sha=m.sha))
        (entry / "prompt.txt").write_text(prompt)
        (entry / "request.json").write_text(json.dumps(dict(
            job=job, model=model, tag=tag, nonce=nonce, system=system, prompt=prompt, media=media_names,
            options={k: v for k, v in options.items() if k not in ("tools", "turns")}, turns=options.get("turns"),
            tools=json.loads(json.dumps(options.get("tools"), default=str)), time=now.isoformat()), indent=1))
        reply = Reply(out["text"], model, job, key, out["input_tokens"], out["output_tokens"], cost,
                      log_dir=str(entry), function_calls=out.get("function_calls", []),
                      model_content=out.get("model_content"))
        (entry / "reply.json").write_text(json.dumps(dict(asdict(reply), seconds=round(time.time() - t0, 2)), indent=1))
        with self.ledger.open("a") as f:
            f.write(json.dumps(dict(date=now.strftime("%Y-%m-%d"), time=now.isoformat(), job=job, model=model, tag=tag,
                                    key=key, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
                                    cost_usd=cost)) + "\n")
        return reply
