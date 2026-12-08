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
    if getattr(env, "_renderer", None) is not None:
        env._renderer.close()  # here, in the main thread: a renderer freed later from a pool thread never returns
        env._renderer = None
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
    ap.add_argument("--seed-from", type=Path, help="a folder of earlier reports (one sub-folder per example): reuse each one's reading of the command "
                                                   "and start from its best plans, asking Gemini again only if they fall short here")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--experience", action="store_true", help="show Gemini the plans already in the library that handle the same objects")
    ap.add_argument("--to-library", action="store_true", help="put every example that passed into the plan library (data/skills/plans.json), no Gemini calls")
    ap.add_argument("--refilm", action="store_true", help="record the videos again from the saved reports, no Gemini calls")
    a = ap.parse_args(argv)
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` prints where every thread is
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

    if a.to_library:
        for d in sorted(OUT.glob("*/report.json")):
            r = json.loads(d.read_text())
            if r.get("passed") and (not a.names or d.parent.name in a.names):
                A.library_add(r)
                print(f"{d.parent.name}: {r['success']:.0%} -> library", flush=True)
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
        task, seeds, earlier = None, None, None
        prior = (a.seed_from / ex["name"] / "report.json") if a.seed_from else None
        if prior is not None and prior.exists():
            old = json.loads(prior.read_text())
            if old.get("plan"):
                task = dict(command=old["command"], understanding=old.get("understanding"), caveats=old.get("caveats"), goal=old["goal"],
                            beyond=old.get("beyond") or [], beyond_why=old.get("beyond_why") or [], objects=old["objects"], calls=[])
                ranked = sorted([x for x in old["attempts"] if x.get("plan")], key=lambda x: (-x["success"], -x["grade"]))
                seeds = [dict(steps=old["plan"]["steps"], idea=(ranked[0].get("idea") or "") + " (numbers tuned)")]
                seeds += [dict(steps=x["plan"]["steps"], idea=x.get("idea") or "") for x in ranked[:2] if x["plan"]["steps"] != old["plan"]["steps"]]
                earlier = dict(attempts=[dict(label=x.get("label", str(x["revision"] + 1)), success=x["success"], idea=x.get("idea")) for x in old["attempts"]],
                               success=old.get("success"), max_joint_speed=old["env_kwargs"]["max_joint_speed"], gemini_calls=len(old["calls"]),
                               gemini_cost_usd=old["gemini_cost_usd"], seconds=old["seconds"])
        try:
            report = A.author(ex["command"], objects, cfg["table_z"], client, scene_png(objects, cfg["table_z"]), marker=ex.get("marker"),
                              out_dir=OUT / (ex["name"] + a.suffix), name=ex["name"], max_revisions=a.max_revisions,
                              max_joint_speed=float(cfg.get("max_joint_speed", 1.0)), task=task, seed_plans=seeds,
                              experience=A.experience(ex["command"], objects) if a.experience else "",
                              log=lambda m: print("  " + m, flush=True))
            if earlier is not None:  # the first pass is part of this example's story and its cost
                report["earlier_pass"] = earlier
                (OUT / (ex["name"] + a.suffix) / "report.json").write_text(json.dumps(report, indent=2, default=float))
        except Exception as exc:  # one example failing must not stop the night's run
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
