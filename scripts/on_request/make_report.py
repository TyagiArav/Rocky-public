"""Build the on-request results table and the report page from the saved example reports.

    uv run python scripts/on_request/make_report.py

Writes experiments/results/on_request/examples/summary.json and summary.md, and a self-contained page
(index.html plus one video per example) in experiments/results/on_request/page/.
"""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "experiments" / "results" / "on_request"
EXAMPLES = RESULTS / "examples"
PAGE = RESULTS / "page"
CONFIG = REPO / "experiments" / "configs" / "on_request_examples.json"
NOTES = RESULTS / "notes.json"  # hand-written: page intro, findings, and a one-line reading of each example


def load() -> list[dict]:
    asked = {e["name"]: e for e in json.loads(CONFIG.read_text())["examples"]}
    rows = []
    for path in sorted(EXAMPLES.glob("*/report.json")):
        r = json.loads(path.read_text())
        name = path.parent.name
        if name not in asked or "success" not in r:
            continue
        e = r.get("earlier_pass") or {}
        rows.append(dict(r, name=name, source=asked[name].get("from", ""), dir=path.parent,
                         all_calls=len(r["calls"]) + e.get("gemini_calls", 0), all_cost=r["gemini_cost_usd"] + e.get("gemini_cost_usd", 0.0),
                         all_seconds=r["seconds"] + e.get("seconds", 0.0), all_plans=len(r["attempts"]) + len(e.get("attempts", [])) - (len(r["attempts"]) and bool(e) and sum(a["revision"] == 0 for a in r["attempts"])),
                         first_pass=e.get("success")))
    return rows


def check_text(c: dict) -> str:
    args = ", ".join(f"{k} {v}" for k, v in c.items() if k not in ("check", "object", "of"))
    return f"{c['check']}({c.get('object', '')}{' on ' + c['of'] if 'of' in c else ''}{', ' + args if args else ''})"


def table_md(rows) -> str:
    lines = ["| # | Command | From | Held-out success (arm at 0.4 rad/s) | Before number tuning | First pass (sim speed) | Plans Gemini wrote | Gemini cost | Time |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        first = "" if r["first_pass"] is None else f"{r['first_pass']:.0%}"
        lines.append(f"| {r['name'][:2]} | {r['command']} | {r['source']} | **{r['success']:.0%}** of {r['heldout_n']}{'' if r['passed'] else ' (below the 60% bar)'} | "
                     f"{r['heldout_untuned']['success']:.0%} | {first} | {r['all_plans']} | ${r['all_cost']:.2f} | {r['all_seconds'] / 60:.1f} min |")
    return "\n".join(lines)


CSS = """
:root{--ink:#1d2430;--soft:#566173;--line:#d9dee6;--paper:#f6f7f4;--card:#ffffff;--amber:#b86a00;--amber-soft:#f6e7cf;--good:#1f7a4d;--bad:#b3382c;--warn:#9a6a00;
--display:'Bricolage Grotesque','Helvetica Neue',Arial,sans-serif;--body:'IBM Plex Sans','Helvetica Neue',Arial,sans-serif;--mono:'IBM Plex Mono',Menlo,monospace}
/* layout: one reading column, 46rem; cards for the examples, each a two-column grid (video | facts) that stacks on phones */
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--ink:#e8ebf0;--soft:#a3adbd;--line:#333b48;--paper:#14181e;--card:#1c222b;--amber:#f0a646;--amber-soft:#3a2c14;--good:#5fc994;--bad:#f08a7e;--warn:#e3b55a;color-scheme:dark}}
:root[data-theme="dark"]{--ink:#e8ebf0;--soft:#a3adbd;--line:#333b48;--paper:#14181e;--card:#1c222b;--amber:#f0a646;--amber-soft:#3a2c14;--good:#5fc994;--bad:#f08a7e;--warn:#e3b55a;color-scheme:dark}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 var(--body)}
main{max-width:60rem;margin:0 auto;padding:2.5rem 1.1rem 4rem;display:flex;flex-direction:column;gap:2.2rem}
h1{font:700 2.3rem/1.1 var(--display);margin:0;text-wrap:balance;letter-spacing:-.01em}
h2{font:700 1.4rem/1.2 var(--display);margin:0 0 .7rem;text-wrap:balance}
h3{font:600 1.08rem/1.3 var(--display);margin:0}
p{margin:0 0 .8rem;max-width:68ch}p:last-child{margin-bottom:0}
.lede{font-size:1.12rem;color:var(--ink)}
.kicker{font:500 .8rem var(--mono);color:var(--amber);letter-spacing:.06em;text-transform:uppercase;margin-bottom:.5rem}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));gap:.8rem}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:.9rem 1rem}
.tile b{display:block;font:700 1.7rem/1.1 var(--display);font-variant-numeric:tabular-nums}
.tile span{color:var(--soft);font-size:.9rem}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.93rem;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:.5rem .6rem;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--soft);font-size:.8rem;text-transform:uppercase;letter-spacing:.04em}
td.num{white-space:nowrap}
.bar{display:inline-block;width:7rem;height:.55rem;background:var(--line);border-radius:99px;overflow:hidden;vertical-align:middle;margin-right:.5rem}
.bar i{display:block;height:100%;background:var(--good)}.bar.low i{background:var(--bad)}.bar.mid i{background:var(--warn)}
.pill{display:inline-block;font:500 .74rem var(--mono);padding:.1rem .5rem;border-radius:99px;border:1px solid var(--line);color:var(--soft);white-space:nowrap}
.pill.good{color:var(--good);border-color:var(--good)}.pill.bad{color:var(--bad);border-color:var(--bad)}.pill.amber{color:var(--amber);border-color:var(--amber)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:1.1rem;display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:1.1rem}
.card>*{min-width:0}
@media (max-width:720px){.card{grid-template-columns:1fr}h1{font-size:1.8rem}}
video{width:100%;border-radius:8px;background:#000;display:block}
.facts{display:flex;flex-direction:column;gap:.7rem}
.cmd{font:600 1.1rem/1.35 var(--display)}
.small{font-size:.9rem;color:var(--soft)}
ul{margin:0;padding-left:1.1rem}li{margin:.15rem 0}
.tries{display:flex;gap:.35rem;align-items:flex-end;height:3.2rem}
.tries div{flex:1;max-width:2.6rem;background:var(--amber-soft);border-radius:4px 4px 0 0;position:relative;min-height:3px;border-bottom:2px solid var(--amber)}
.tries div.best{background:var(--amber)}.tries div.early{background:var(--line);border-bottom-color:var(--soft)}
.tries span{position:absolute;top:-1.15rem;left:0;right:0;text-align:center;font:500 .7rem var(--mono);color:var(--soft)}
details{border-top:1px solid var(--line);padding-top:.5rem}summary{cursor:pointer;color:var(--amber);font-weight:500}
summary:focus-visible,a:focus-visible{outline:2px solid var(--amber);outline-offset:2px}
pre{font:.78rem/1.45 var(--mono);background:var(--paper);border:1px solid var(--line);border-radius:8px;padding:.7rem;overflow-x:auto;white-space:pre-wrap;word-break:break-word;margin:.5rem 0 0}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:.6rem;counter-reset:s}
.flow div{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--amber);border-radius:8px;padding:.7rem .8rem;font-size:.9rem}
.flow b{display:block;font-family:var(--display)}
.who{font:500 .7rem var(--mono);color:var(--amber);text-transform:uppercase;letter-spacing:.05em}
a{color:var(--amber)}
"""


def esc(s) -> str:
    return html.escape(str(s if s is not None else ""))


def bar(v: float) -> str:
    cls = "" if v >= 0.6 else (" mid" if v >= 0.3 else " low")
    return f'<span class="bar{cls}"><i style="width:{v * 100:.0f}%"></i></span>{v:.0%}'


def card(r: dict, note: str) -> str:
    early = "".join(f'<div class="early" style="height:{max(4, a["success"] * 100):.0f}%" title="first pass, plan {a.get("label")}: {a["success"]:.0%}">'
                    f'<span>{a["success"]:.0%}</span></div>' for a in (r.get("earlier_pass") or {}).get("attempts", []))
    tries = early + "".join(f'<div class="{"best" if a.get("kept") else ""}" style="height:{max(4, a["success"] * 100):.0f}%" '
                    f'title="plan {a.get("label", a["revision"] + 1)}: {a["success"]:.0%}"><span>{a["success"]:.0%}</span></div>' for a in r["attempts"])
    checks = "".join(f'<li>{esc(c["check"])}({esc(c["object"])}){"" if c.get("required", True) else " <span class=\"pill amber\">beyond the body</span>"}: '
                     f'passed {c["passed"]}/{c["of"]}, median {c["median"]:.1f} {esc(c["unit"])}'
                     f'{"" if c["limit"] is None else " (needs " + str(c["limit"]) + ")"}</li>' for c in r["heldout"]["checks"])
    best = next((a for a in r["attempts"] if a.get("kept")), r["attempts"][-1])
    rounds: dict = {}
    for a in r["attempts"]:
        rounds.setdefault(a["revision"], []).append(a)
    story = "".join(f'<li><b>Round {k + 1}.</b> ' + (f'<i>Gemini\'s reading of the last round:</i> {esc(v[0].get("diagnosis"))} ' if v[0].get("diagnosis") else "")
                    + " ".join(f'<b>Plan {esc(a.get("label"))}</b> ({a["success"]:.0%}): {esc(a.get("idea") or "")}' for a in v) + "</li>" for k, v in rounds.items())
    beyond = "".join(f"<li>{esc(check_text(b))}: {esc(w)}</li>" for b, w in zip(r.get("beyond") or [], r.get("beyond_why") or []))
    imagined = [o["name"] for o in r["objects"] if o.get("imagined")]
    status = '<span class="pill good">joined the library</span>' if r["passed"] else '<span class="pill bad">not reliable enough to run</span>'
    return f"""
<article class="card" id="ex-{esc(r['name'][:2])}">
  <div><video controls muted loop playsinline preload="metadata" src="videos/{esc(r['name'])}.mp4"></video>
  <p class="small" style="margin-top:.5rem">One held-out practice run of the final plan (a run that {'passed' if 'passed' in r.get('video_shows', '') else 'failed'}).</p></div>
  <div class="facts">
    <div><div class="who">{esc(r['name'][:2])} · asked by {esc(r['source'])}</div><div class="cmd">“{esc(r['command'])}”</div></div>
    <div>{bar(r['success'])} of {r['heldout_n']} held-out setups {status}</div>
    <p class="small">{esc(note)}</p>
    <div><div class="small">Gemini's goal, as fixed checks{(' (it imagined: ' + esc(', '.join(imagined)) + ')') if imagined else ''}:</div>
      <ul class="small">{checks}</ul></div>
    {('<div><div class="small">What Gemini said the body cannot do:</div><ul class="small">' + beyond + '</ul></div>') if beyond else ''}
    <div><div class="small">Practice success of each plan{' (grey: first pass at simulator speed; amber: at the real arm&#39;s speed, starting from the best of the first pass)' if early else ''}. Dark = the one kept:</div><div class="tries" style="margin-top:1.3rem">{tries}</div></div>
    <p class="small"><b>The method it settled on:</b> {esc(best.get('idea'))}</p>
    <details><summary>How it got there, and the final plan</summary>
      <ul class="small">{story}</ul>
      <pre>{esc(json.dumps(r['plan'], indent=1))}</pre>
      <p class="small" style="margin-top:.5rem">{r['all_calls']} Gemini calls, ${r['all_cost']:.2f}, {r['all_seconds'] / 60:.1f} min in all. As Gemini wrote it the plan scored {r['heldout_untuned']['success']:.0%}; {'number tuning raised it to ' + format(r['success'], '.0%') if (r.get('tuned') or {}).get('kept') else 'number tuning did not improve it'}.</p>
    </details>
  </div>
</article>"""


def page(rows, notes) -> str:
    passed = sum(r["passed"] for r in rows)
    cost = sum(r["all_cost"] for r in rows)
    body_rows = "".join(f'<tr><td class="num">{esc(r["name"][:2])}</td><td><a href="#ex-{esc(r["name"][:2])}">{esc(r["command"])}</a></td><td class="num">{bar(r["success"])}</td>'
                        f'<td class="num">{r["heldout_untuned"]["success"]:.0%}</td><td class="num">{"" if r["first_pass"] is None else format(r["first_pass"], ".0%")}</td>'
                        f'<td class="num">{r["all_plans"]}</td><td class="num">${r["all_cost"]:.2f}</td>'
                        f'<td class="num">{r["all_seconds"] / 60:.1f} min</td></tr>' for r in rows)
    findings = "".join(f"<li>{f}</li>" for f in notes.get("findings", []))
    limits = "".join(f"<li>{f}</li>" for f in notes.get("limits", []))
    morning = "".join(f"<li>{f}</li>" for f in notes.get("morning", []))
    cards = "".join(card(r, notes.get("examples", {}).get(r["name"], "")) for r in rows)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rocky Learns On Request</title>
<meta name="claude:search" content="Overnight results for Rocky, an SO-101 robot arm that works out new tasks from a typed command. Gemini writes each skill as a step plan, a physics simulator practises it, and fixed checks score it. The page has a results table, a video and revision history for each example command, findings, limits and a plan for real-arm trials.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body><main>
<header><div class="kicker">Rocky · overnight run · {esc(notes.get('date', ''))}</div>
<h1>Tell the arm what to do. It works out how.</h1>
<p class="lede" style="margin-top:.9rem">{notes.get('lede', '')}</p></header>
<section class="tiles">
  <div class="tile"><b>{passed} of {len(rows)}</b><span>commands ended with a plan reliable enough to run (60% or more of 200 held-out setups)</span></div>
  <div class="tile"><b>{sum(r['success'] for r in rows) / len(rows):.0%}</b><span>mean held-out success across all {len(rows)} commands</span></div>
  <div class="tile"><b>${cost:.2f}</b><span>Gemini cost for all of them, {sum(r['all_calls'] for r in rows)} calls</span></div>
  <div class="tile"><b>{sum(r['all_seconds'] for r in rows) / len(rows) / 60:.1f} min</b><span>mean time from command to scored plan</span></div>
</section>
<section><h2>How a command becomes a skill</h2>
<div class="flow">
 <div><span class="who">Gemini</span><b>1. Read the command</b>Writes the goal as fixed checks, imagines missing objects, estimates weight and friction, says what the body cannot do.</div>
 <div><span class="who">Gemini</span><b>2. Write the method</b>A plan of steps from a small vocabulary: posture, open, move, close, squeeze, release, push.</div>
 <div><span class="who">Sim</span><b>3. Practise</b>24 randomized copies of the scene. Every contact and blocked move is recorded by step.</div>
 <div><span class="who">Gemini</span><b>4. Revise</b>Sees the numbers, what touched what, one failed run step by step, and frames. Rewrites the plan. Up to 4 times.</div>
 <div><span class="who">Search</span><b>5. Tune</b>Nudges the plan's numbers. The steps stay Gemini's.</div>
 <div><span class="who">Fixed checks</span><b>6. Score</b>200 held-out setups decide. 60% or more joins the library.</div>
</div>
<p class="small" style="margin-top:.8rem">{notes.get('how', '')}</p></section>
<section><h2>Results</h2><div class="scroll"><table>
<thead><tr><th>#</th><th>Command</th><th>Held-out success</th><th>Before number tuning</th><th>First pass (sim speed)</th><th>Plans written</th><th>Gemini cost</th><th>Time</th></tr></thead>
<tbody>{body_rows}</tbody></table></div>
<p class="small" style="margin-top:.6rem">Success is the share of 200 held-out randomized setups in which every required check passed and no part of the arm touched the table. All of this is simulation; nothing has run on the real arm yet.</p></section>
<section><h2>What I found</h2><ul>{findings}</ul></section>
<section><h2>The examples</h2><div style="display:flex;flex-direction:column;gap:1rem">{cards}</div></section>
<section><h2>Limits, stated plainly</h2><ul>{limits}</ul></section>
<section><h2>For the morning</h2><ul>{morning}</ul></section>
</main></body></html>"""


def main() -> int:
    rows = load()
    notes = json.loads(NOTES.read_text()) if NOTES.exists() else {}
    summary = [dict(name=r["name"], command=r["command"], source=r["source"], success=r["success"], passed=r["passed"], heldout_n=r["heldout_n"],
                    untuned=r["heldout_untuned"]["success"], practice=[a["success"] for a in r["attempts"]], chosen_revision=r.get("chosen_revision"),
                    goal=r["goal"], beyond=r.get("beyond"), checks=r["heldout"]["checks"], gemini_calls=len(r["calls"]),
                    gemini_cost_usd=r["all_cost"], seconds=r["all_seconds"], first_pass_success=r["first_pass"], plans_written=r["all_plans"]) for r in rows]
    (EXAMPLES / "summary.json").write_text(json.dumps(summary, indent=1))
    (EXAMPLES / "summary.md").write_text(table_md(rows) + "\n")
    (PAGE / "videos").mkdir(parents=True, exist_ok=True)
    for r in rows:
        if (r["dir"] / "run.mp4").exists():
            shutil.copy(r["dir"] / "run.mp4", PAGE / "videos" / f"{r['name']}.mp4")
    (PAGE / "index.html").write_text(page(rows, notes))
    print(table_md(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
