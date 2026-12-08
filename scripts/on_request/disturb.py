"""Does check-and-retry help when the table changes under a running plan?

    uv run python scripts/on_request/disturb.py                 # every stored plan, 200 held-out setups, six conditions
    uv run python scripts/on_request/disturb.py --n 40 knock    # a quick look at the plans whose command contains "knock"
    uv run python scripts/on_request/disturb.py --film          # one nudged setup, without and with the checks, as videos

Each plan in the plan library (data/skills/plans.json) runs on the same held-out setups as when it was scored, at the
real arm's speed, in three worlds, each without and with check-and-retry (`run_plan(..., check=True)`):

  calm    nothing happens;
  nudge   the first object the plan handles is shifted 1 to 4 cm at a random moment before the arm first touches it;
  drop    the jaws let go of the object once while it is being carried (plans that carry something).

The moment of a disturbance is drawn per setup from that setup's own undisturbed run (when the arm first touches the
object, how long it carries it), so it is the same for both executors and the same every time this is run. The
simulator hides an object from the checks while the arm is between it and the overhead camera. Success is the plan's
fixed goal checks with no arm-table contact, as everywhere else; after a nudge the checks measure from where the nudge
left the object. Writes experiments/results/on_request/disturb.json. No Gemini calls.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = REPO / "experiments" / "results" / "on_request"
SPEED, DT = 0.4, 0.05
DISTURB_SEED = 80_000
KEEP = ("name", "shape", "size", "pos", "yaw", "mass", "friction")


def env_kwargs(entry: dict) -> dict:
    return dict(objects=[{k: o[k] for k in KEEP if k in o} for o in entry["objects"]], table_z=float(entry["table_z"]),
                marker=entry.get("marker"), max_joint_speed=SPEED, control_dt=DT, occlusion=True)


def disturbed(kind: str, configs: list[dict], calm: list[dict], target: str, kw: dict, seed: int) -> list[dict]:
    """The same setups, each with its own disturbance (or none, where the undisturbed run leaves no room for one)."""
    from rocky.brain import author as A

    env, out = A._env(kw), []
    for i, (c, e) in enumerate(zip(configs, calm)):
        rng = np.random.default_rng([seed, i])
        if kind == "nudge":
            name, window = target, e["timing"][target]["first_touch"]
        else:
            name = max(e["timing"], key=lambda n: e["timing"][n]["carried"])
            window = e["timing"][name]["carried"]
        d = env.sample_disturbance(rng, kind, name, window, config=c)
        out.append(dict(c, disturb=d) if d else c)
    return out


def stats(episodes: list[dict]) -> dict:
    n = len(episodes)
    applied = [e for e in episodes if (e.get("disturbance") or {}).get("applied")]
    kinds = Counter(ev["kind"] for e in episodes for ev in e["events"])
    return dict(n=n, success=round(sum(e["success"] for e in episodes) / n, 4),
                disturbed=len(applied), success_when_disturbed=round(sum(e["success"] for e in applied) / len(applied), 4) if applied else None,
                runs_with_arm_table_contact=sum(e["arm_table_contacts"] > 0 for e in episodes),
                mean_retries=round(float(np.mean([e["retries"] for e in episodes])), 3),
                runs_with_a_retry=sum(e["retries"] > 0 for e in episodes),
                gave_up=sum("gave up" in e["message"] for e in episodes),
                mean_seconds=round(float(np.mean([e["seconds"] for e in episodes])), 2),
                checks_fired=dict(kinds))


def film(entry: dict, out_dir: Path, tries: int = 40) -> None:
    """One nudged setup where the plan as written fails and the checked one passes, as two videos."""
    from rocky.brain import author as A
    from rocky.skills import plan as P

    kw = env_kwargs(entry)
    goal = (entry["goal"], tuple(entry.get("beyond") or []))
    target = P.first_object(entry["plan"], [o["name"] for o in entry["objects"]])
    configs = A.make_configs(tries, A.HELDOUT_SEED, kw)
    calm = A.practise(entry["plan"], goal, configs, kw, detail=False)
    nudged = disturbed("nudge", configs, calm, target, kw, DISTURB_SEED)
    for c in nudged:
        if "disturb" not in c or np.linalg.norm(c["disturb"]["shift"]) < 0.025:
            continue
        a, b = A.run_episode(entry["plan"], goal, c, kw, False), A.run_episode(entry["plan"], goal, c, kw, False, True)
        if a["success"] or not b["success"]:
            continue
        for label, check in (("nudged_as_written", False), ("nudged_with_checks", True)):
            env, frames = A._env(kw), []
            env.reset(c)
            env.on_frame = lambda: frames.append(env.frame(640, 480))
            try:
                P.run_plan(env, entry["plan"], check=check)
                env.settle(0.6)
            finally:
                env.on_frame = None
            A.save_video(frames[::2], out_dir / f"{label}.mp4", fps=int(round(1 / DT / 2)) * 2)
            print(f"{label}: {len(frames) * DT:.1f} s -> {out_dir / (label + '.mp4')}")
        print(f"nudge: {np.round(np.asarray(c['disturb']['shift']) * 100, 1).tolist()} cm at step {c['disturb']['at_step']}; checks fired: {[e['kind'] for e in b['events']]}")
        return
    print("no setup found where the checks turn a failure into a pass")


def table(path: Path) -> str:
    """The results as a markdown table: success as written -> with checks, per world."""
    data = json.loads(path.read_text())

    def pair(row, kind, key="success"):
        if kind not in row:
            return "–"
        p, c = row[kind]["plain"][key], row[kind]["checked"][key]
        return f"{p:.0%} → {c:.0%}" if key == "success" else f"{p:.0f} → {c:.0f}" if key == "mean_seconds" else f"{c:.2f}"

    lines = ["| Command | Calm | Nudged | Dropped | Arm-table contact runs, calm / nudged / dropped (as written → checks) | Retries per run, calm / nudged / dropped | Seconds per run, calm / nudged / dropped |",
             "|---|---|---|---|---|---|---|"]
    for r in data["rows"]:
        kinds = [k for k in ("calm", "nudge", "drop") if k in r]
        lines.append(f"| {r['command'][:58]} | {pair(r, 'calm')} | {pair(r, 'nudge')} | {pair(r, 'drop')} | "
                     + " / ".join(f"{r[k]['plain']['runs_with_arm_table_contact']} → {r[k]['checked']['runs_with_arm_table_contact']}" for k in kinds) + " | "
                     + " / ".join(pair(r, k, "mean_retries") for k in kinds) + " | " + " / ".join(pair(r, k, "mean_seconds") for k in kinds) + " |")
    mean = lambda kind, who: float(np.mean([r[kind][who]["success"] for r in data["rows"] if kind in r]))  # noqa: E731
    lines.append("| **Mean over the plans** | " + " | ".join(f"**{mean(k, 'plain'):.0%} → {mean(k, 'checked'):.0%}**" for k in ("calm", "nudge", "drop")) + " | | | |")
    return "\n".join(lines)


def main(argv=None) -> int:
    from rocky.brain import author as A
    from rocky.skills import plan as P

    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="only plans whose command contains one of these")
    ap.add_argument("--n", type=int, default=A.HELDOUT_N)
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--out", default=str(OUT / "disturb.json"))
    ap.add_argument("--table", action="store_true", help="print the saved results as a markdown table")
    a = ap.parse_args(argv)
    if a.table:
        print(table(Path(a.out)))
        return 0
    entries = [e for e in A.library_entries() if not a.names or any(n in e["command"].lower() for n in a.names)]
    if a.film:
        film(entries[0], OUT / "disturb")
        return 0
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 1)) as pool:
        for k, e in enumerate(entries):
            kw = env_kwargs(e)
            goal = (e["goal"], tuple(e.get("beyond") or []))
            plan = e["plan"]
            target = P.first_object(plan, [o["name"] for o in e["objects"]])
            configs = A.make_configs(a.n, A.HELDOUT_SEED, kw)
            calm = A.practise(plan, goal, configs, kw, pool, detail=False)
            row = dict(command=e["command"], nudged_object=target, calm=dict(plain=stats(calm)))
            row["calm"]["checked"] = stats(A.practise(plan, goal, configs, kw, pool, detail=False, check=True))
            worlds = ["nudge"] + (["drop"] if any(v["carried"] for c in calm for v in c["timing"].values()) else [])
            for kind in worlds:
                setups = disturbed(kind, configs, calm, target, kw, DISTURB_SEED + k)
                row[kind] = dict(plain=stats(A.practise(plan, goal, setups, kw, pool, detail=False)),
                                 checked=stats(A.practise(plan, goal, setups, kw, pool, detail=False, check=True)))
            rows.append(row)
            print(e["command"][:60])
            for kind in ["calm"] + worlds:
                p, c = row[kind]["plain"], row[kind]["checked"]
                print(f"   {kind:5s} as written {p['success']:.0%}, with checks {c['success']:.0%} | disturbed {c['disturbed']}/{c['n']} | "
                      f"contact runs {p['runs_with_arm_table_contact']}/{c['runs_with_arm_table_contact']} | retries {c['mean_retries']:.2f} | "
                      f"{p['mean_seconds']:.1f} s -> {c['mean_seconds']:.1f} s | {c['checks_fired']}", flush=True)
            Path(a.out).write_text(json.dumps(dict(n=a.n, speed_rad_s=SPEED, control_dt=DT, heldout_seed=A.HELDOUT_SEED, disturb_seed=DISTURB_SEED,
                                                   max_retries=P.MAX_RETRIES, rows=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
