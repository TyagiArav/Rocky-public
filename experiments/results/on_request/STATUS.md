# Overnight work status (handoff notes between sessions)

Last updated: 2026-12-08 02:50 EST by the first session. Update this line whenever you change the file.

**State at 02:50: every deliverable is done, committed and pushed.** All twelve examples pass at the real arm's speed; REPORT.md, the page (https://claude.ai/artifact/GADKKRjsoVpgBEQgrryi6H), videos, stress test and plan library exist. A later session should only verify (`uv run pytest -q`, read REPORT.md) and may try further sim improvements. Gemini: about $2.75 of the $5 daily limit is spent in this worktree's ledger; spend at most $0.70 more before Arav wakes (he needs $1.50 for the real-arm trials). Never run the real arm.

## What Arav asked for (2026-12-07, before going to bed)

Goal: he types what the arm should do and the arm can do it, for the most part. Gemini should be the
one that writes how to do it; Claude builds the machinery around it. Inspired by Rocky from Project Hail Mary.

By the time he wakes up (assume 07:30 EST on 2026-12-08):

1. Test these three phrases, in sim:
   - "Imagine there's a pen on the desk. Pick up the pen and tap it on the table."
   - "move the charging block to the right 3 centimeters."
   - "crush the soda can and move it to the right 5 centimeters."
2. Then think of more examples: 10 examples in total, each with a video of its simulation, a success
   rate and other metrics useful for the EC518 report (due Dec 10).
3. A report for him to read to get caught up on the findings.
4. Some will be tried on the real arm in the morning, with him there. Do NOT run the real arm overnight:
   another session ("Sideways camera repositioning") has been using it, and he said morning.
5. If the objectives are done, keep improving toward the goal.

He gave full autonomy on his computer, all cores (12), best judgement.

## Where the work is

- Branch `learn-on-request`, in the worktree `/Users/aravtyagi/Documents/Rocky/.claude/worktrees/learn-on-request`.
  Do all work there. Never touch `/Users/aravtyagi/Documents/Rocky` itself: another session has uncommitted
  work in it. Commit and push to `origin learn-on-request` as you go.
- `.env` in the worktree is a symlink to the main checkout's (Gemini key). Gemini daily limit is $5
  (`experiments/configs/gemini.yaml`); calls are logged in `data/gemini_logs/`.
- Read `CLAUDE.md` first (project rules). Tests: `uv run pytest -q` (all must pass before a commit).

## Design decided

Gemini writes each skill as a plan: a JSON list of steps from a small fixed vocabulary (move the grip
point relative to an object or goal with a tilt, open or close the jaws, repeat), interpreted by tested
code that sends every command through the safety shim. The goal of a request is a list of fixed checks
(moved to, lifted, tapped, standing, squeezed with a force, ...) chosen from the request. The sim runs
the plan on randomized copies of the scene, the checks score it, Gemini sees the failures and rewrites
the plan, and a numeric search fine-tunes the plan's numbers. A plan that passes held-out setups joins
the library. Nothing Gemini writes is code, so CLAUDE.md rule 4 holds.

Already built and committed before this (see git log): the grasp contact model for pick scenes
(`rocky/sim/scene.py`), a fixed pick-and-place routine with searched numbers (`rocky/skills/grasp.py`,
`rocky/learn/grasp_search.py`, `rocky/brain/learn.py`), `say --learn`, 18 tests in `tests/test_grasp.py`.
That routine was written by Claude, which is what Arav objected to; the plan design replaces it as the main path.

## Progress log (newest last)

- 23:40 Starting the plan design. Nothing of it exists yet.

## Deliverables checklist

- [x] Plan interpreter, goal checks, multi-object sim task, Gemini plan/revise loop
- [x] The three given phrases run in sim, with results
- [x] Seven more examples
- [x] A video per example (`experiments/results/on_request/videos/`)
- [x] Metrics table (success rate on held-out setups, revisions, Gemini cost, time)
- [x] Report for Arav (`experiments/results/on_request/REPORT.md`, and published as an artifact page)
- [x] Tests pass, CLAUDE.md updated, committed and pushed

- 00:20 (Dec 8) Built and committed: `rocky/skills/plan.py` (step plans + interpreter), `rocky/sim/checks.py` (fixed goal checks),
  `rocky/sim/task_env.py` (multi-object randomized sim with per-step contact record), `rocky/brain/author.py` (Gemini task -> plan ->
  practice -> revise -> tune -> held-out; plan library; `do`), `rocky do` in the CLI, `scripts/on_request/run_examples.py`,
  12 examples in `experiments/configs/on_request_examples.json`, `tests/test_plan.py` (8 tests).
  Findings so far: side grip of the soda can works only just under the rim (wrist camera bracket blocks the middle); Gemini found that
  itself from the feedback. The can's success is capped near 70% by friction (scissor jaws squeeze it out below about 0.36).
  Gemini judged "crush" beyond the body (needs ~120 N, the gripper has 15-45 N) and the system reports that instead of pretending.
  First full run of all 12 examples started 00:10; log in the session scratchpad (run_all.log), results under examples/.
  Next: read results, fix what blocks Gemini, rerun weak ones, write REPORT.md + publish the page, full test suite, commit, push.
- 00:46 First pass of 12 examples done at sim speed (arm capped at 1.0 rad/s): results in `examples_sim_speed/`, log `pass1_sim_speed.log`.
  9 of 12 at 60% or more (pen 87, charger 99, stack 86, knock can 95, block to marker 86, box next to can 76, touch cup 100,
  tap block on charger 82, two moves 89); can crush-and-move 54, lift can and put back 14; ball crashed on a bug (fixed).
  Found: plans practised at sim speed do not carry over to the real arm's 0.4 rad/s (can: 59% -> 36%), so a second pass is running
  with `max_joint_speed` 0.4 (set in `experiments/configs/on_request_examples.json`), seeded with the first pass's plans
  (`run_examples.py --seed-from experiments/results/on_request/examples_sim_speed`), two candidate methods per Gemini round.
  Its results go to `examples/`; log in the session scratchpad (run_pass2.log). Gemini spend today before pass 2: $1.82 of the $5
  daily limit (this worktree's ledger). Leave at least $1.50 for the morning's real-arm trials.
  After pass 2: `uv run python scripts/on_request/make_report.py` (needs `notes.json` written by hand), write REPORT.md, publish the
  page from `experiments/results/on_request/page/` (artifact, publish_files), full tests, commit, push.

## 01:45 — pass 2 done, report written
- Pass 2 (arm speed 0.4 rad/s) finished for all twelve: ten pass, 10 (59%) and 12 (51%) fall short.
- The random stall was a MuJoCo renderer freed by the garbage collector from a pool helper thread; fixed with `_sweep()` in
  `rocky/brain/author.py` and an explicit close in `scripts/on_request/run_examples.py`.
- Report: `REPORT.md`; page published at https://claude.ai/artifact/GADKKRjsoVpgBEQgrryi6H (slug 7ac25d1d-15ed-4ea5-a7d2-5c408e09a2a6).
- Gemini ledger: about $2.54 spent, keep at least $1.50 for the morning.

## 01:55 — all twelve pass
- Examples 10 and 12 relearned with `--experience` (library plans for the same objects shown to Gemini): 88% and 70%.
  From-scratch attempts kept in `examples_no_experience/`.
- All twelve plans are in `data/skills/plans.json` (copy: `plans_library.json`). Report, page and summary rebuilt and republished.
- Gemini ledger: about $2.75 spent; keep at least $1.50 for the morning, so at most about $0.70 more tonight.

## 02:25 — height-error stress test (done, see next entry)
- `scripts/on_request/stress.py` scores each stored plan with the table a fixed 0.5 / 1.0 cm higher or lower than the robot
  is told, then (`--retune`) re-tunes each plan's numbers with +-1 cm of height error in practice (randomization key
  `height_error_m`, per setup), no Gemini. Results go to `stress.json`; log in the scratchpad (`stress2.log`).
- An earlier version of this test had a bug and showed most plans collapsing at +0.5 cm. That was wrong: checked directly,
  the stacking plan passes 37 of 40 setups spread over +-1 cm.
- Next: add the table to REPORT.md, adopt re-tuned plans where they help, commit. Gemini: at most $0.70 more tonight.

## 02:40 — stress test done
- Results in `stress.json` and REPORT.md ("Which plans should survive the real arm"). Six re-tuned plans adopted into the library.
- `rocky do` on the real arm now practises (learning and recheck) with +-0.5 cm of height error (`REAL_HEIGHT_ERROR_M`).
- Possible next steps, none started: Gemini revision under height error for the fragile plans (two moves, block to marker);
  more example commands. Gemini: about $2.75 spent; keep $1.50 for the morning.
