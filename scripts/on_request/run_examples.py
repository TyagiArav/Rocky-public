"""Run on-request examples: Gemini reads each command, writes and revises a plan in sim, and the result is scored.

    uv run python scripts/on_request/run_examples.py 01_pen_tap 03_can_crush     # or no names for all of them
    uv run python scripts/on_request/run_examples.py --summary                    # the table from the saved reports

Each example's report, video and frames go to experiments/results/on_request/examples/<name>/.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "experiments" / "configs" / "on_request_examples.json"
OUT = REPO / "experiments" / "results" / "on_request" / "examples"


def scene_png(objects, table_z) -> bytes:
    from PIL import Image

    from rocky.sim.task_env import TaskSim

    env = TaskSim([{k: v for k, v in o.items() if k != "label"} for o in objects], table_z=table_z)
    env.reset(env.nominal_config())
    buf = io.BytesIO()
    Image.fromarray(env.look("overhead")).save(buf, format="PNG")
    return buf.getvalue()


def summary() -> list[dict]:
    rows = []
    for d in sorted(OUT.glob("*/report.json")):
        r = json.loads(d.read_text())
        rows.append(dict(name=d.parent.name, command=r["command"], success=r.get("success"), passed=r.get("passed"), revisions=r.get("revisions"),
                         chosen=r.get("chosen_revision"), untuned=(r.get("heldout_untuned") or {}).get("success"), calls=r.get("gemini_calls"),
                         cost=r.get("gemini_cost_usd"), seconds=r.get("seconds"),
                         practice=[round(a["success"], 2) for a in r.get("attempts", [])]))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--gemini-mode", default="auto", choices=["replay", "live", "auto"])
    ap.add_argument("--max-revisions", type=int, default=4)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--refilm", action="store_true", help="record the videos again from the saved reports, no Gemini calls")
    a = ap.parse_args(argv)
    if a.summary:
        for r in summary():
            print(json.dumps(r))
        return 0
    from rocky.brain import author as A
    from rocky.brain.gemini import GeminiClient

    if a.refilm:
        for d in sorted(OUT.glob("*/report.json")):
            if (not a.names or d.parent.name in a.names) and "plan" in json.loads(d.read_text()):
                print(d.parent.name, A.refilm(d.parent)["video_shows"], flush=True)
        return 0

    cfg = json.loads(CONFIG.read_text())
    client = GeminiClient.from_config(mode=a.gemini_mode)
    for ex in cfg["examples"]:
        if a.names and ex["name"] not in a.names:
            continue
        objects = [dict(cfg["objects"][n]) for n in ex["objects"]]
        for o in objects:
            o.update(ex.get("place", {}).get(o["name"], {}))
        print(f"\n=== {ex['name']}: {ex['command']}", flush=True)
        try:
            A.author(ex["command"], objects, cfg["table_z"], client, scene_png(objects, cfg["table_z"]), marker=ex.get("marker"),
                     out_dir=OUT / (ex["name"] + a.suffix), name=ex["name"], max_revisions=a.max_revisions,
                     log=lambda m: print("  " + m, flush=True))
        except Exception as exc:  # one example failing must not stop the night's run
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
