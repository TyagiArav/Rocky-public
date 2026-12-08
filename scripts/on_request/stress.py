"""Height error and the stored plans. The real arm sags about 1 cm below its commands and the table's height is a
measurement, so a plan that only works when heights are exact will not work on the arm.

    uv run python scripts/on_request/stress.py              # each passed plan at fixed height errors, 100 setups each
    uv run python scripts/on_request/stress.py --retune     # also re-tune each plan's numbers with +-1 cm of height error
                                                            # in practice, and score both on 200 held-out setups with it

Writes experiments/results/on_request/stress.json. No Gemini calls."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = REPO / "experiments" / "results" / "on_request"
ERRORS_CM = (-1.0, -0.5, 0.0, 0.5, 1.0)  # positive: the table is higher than the robot thinks (the arm hangs low)
SPREAD_M = 0.01


def main(argv=None) -> int:
    from rocky.brain import author as A

    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--retune", action="store_true")
    ap.add_argument("--adopt", action="store_true", help="put each re-tuned plan that gained 3 points or more under height error into the plan library")
    a = ap.parse_args(argv)
    path = OUT / "stress.json"
    old = {r["name"]: r for r in json.loads(path.read_text())["rows"]} if path.exists() else {}
    if a.adopt:
        entries = A.library_entries()
        for e in entries:
            row = next((r for r in old.values() if r["command"] == e["command"]), None)
            if row and row.get("retuned_plan") and row["with_error_after"] - row["with_error_before"] >= 0.03:
                e.update(plan=row["retuned_plan"], heldout_success=row["retuned_exact"], with_height_error=row["with_error_after"], height_error_cm=row["spread_cm"])
                print(f"{row['name']}: {row['with_error_before']:.0%} -> {row['with_error_after']:.0%} with +-{row['spread_cm']:.0f} cm of height error; library updated")
        A.PLAN_LIBRARY.write_text(json.dumps(entries, indent=2))
        return 0
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 2)) as pool:
        for d in sorted((OUT / "examples").glob("*/report.json")):
            r = json.loads(d.read_text())
            name = d.parent.name
            if not r.get("passed") or (a.names and name not in a.names):
                if name in old:
                    rows.append(old[name])
                continue
            goal = (r["goal"], tuple(r.get("beyond") or []))
            row = dict(old.get(name) or dict(name=name, command=r["command"]))
            if "by_error_cm" not in row:
                row["by_error_cm"] = {}
                for e in ERRORS_CM:
                    kw = dict(r["env_kwargs"], height_error_m=e / 100.0)
                    configs = A.make_configs(100, A.HELDOUT_SEED, r["env_kwargs"])
                    row["by_error_cm"][f"{e:+.1f}"] = round(A.summarize(A.practise(r["plan"], goal, configs, kw, pool, detail=False))["success"], 3)
            print(name, row["by_error_cm"], flush=True)
            if a.retune:
                kw = dict(r["env_kwargs"], randomization=dict(height_error_m=SPREAD_M))
                heldout, val = A.make_configs(200, A.HELDOUT_SEED, kw), A.make_configs(60, A.TUNE_SEED - 1, kw)
                before = A.summarize(A.practise(r["plan"], goal, heldout, kw, pool, detail=False))
                cands = A.tune(A.explicit(r["plan"]), goal, kw, pool, log=lambda m: None)
                scored = [(A.summarize(A.practise(c, goal, val, kw, pool, detail=False)), c) for c in cands + [r["plan"]]]
                s, best = max(scored, key=lambda t: (t[0]["success"], t[0]["grade"]))
                after = A.summarize(A.practise(best, goal, heldout, kw, pool, detail=False)) if best is not r["plan"] else before
                exact = A.summarize(A.practise(best, goal, A.make_configs(200, A.HELDOUT_SEED, r["env_kwargs"]), r["env_kwargs"], pool, detail=False))
                row.update(spread_cm=SPREAD_M * 100, with_error_before=round(before["success"], 3), with_error_after=round(after["success"], 3),
                           retuned_exact=round(exact["success"], 3), retuned_plan=best, env_kwargs=kw)
                print(f"   with +-{SPREAD_M * 100:.1f} cm: as stored {before['success']:.0%}, re-tuned {after['success']:.0%} (re-tuned at exact heights {exact['success']:.0%})", flush=True)
            rows.append(row)
            path.write_text(json.dumps(dict(errors_cm=list(ERRORS_CM), n=100, rows=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
