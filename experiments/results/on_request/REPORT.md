# Rocky learns on request — overnight report, 8 Dec 2026

**The short version.** You type a command; Gemini works out what it means, writes how to do it, practises it in the
simulator and fixes its own method from what went wrong. Twelve commands were tried. **Ten pass at the real arm's speed**
(75–98% on 200 setups the method never practised on), two fall short (59% and 51%). Nothing ran on the real arm overnight.
Videos of all twelve are in [page/videos](page/videos) and on the report page ([page/index.html](page/index.html)).

## Results

Every number is simulation, with the arm capped at the real arm's 0.4 rad/s. "Held-out" means 200 randomized setups
(object position, size, weight, friction, camera error) that neither Gemini nor the number tuning ever saw. A run counts only
if every required check passes **and** the arm never touches the table.

| # | Command | From | Held-out success | Gemini's plan before tuning | Plans written | Gemini cost |
|---|---|---|---|---|---|---|
| 01 | Imagine there's a pen on the desk. Pick up the pen and tap it on the table. | Arav | **98%** | 98% | 7 | $0.20 |
| 02 | Move the charging block to the right 3 centimeters. | Arav | **98%** | 98% | 1 | $0.02 |
| 03 | Crush the soda can and move it to the right 5 centimeters. | Arav | **75%** (move only; crush is beyond the body) | 60% | 13 | $0.27 |
| 04 | Pick up the red block and put it on top of the charging block. | Claude | **91%** | 90% | 7 | $0.20 |
| 05 | Knock the soda can over. | Claude | **98%** | 98% | 5 | $0.16 |
| 06 | Pick up the red block and set it down on the marker. | Claude | **88%** | 87% | 4 | $0.15 |
| 07 | Slide the cardboard box next to the soda can without knocking the can over. | Claude | **82%** | 76% | 11 | $0.26 |
| 08 | Pick up the ball and hold it up in the air. | Claude | **97%** | 97% | 2 | $0.02 |
| 09 | Touch the top of the cup but don't move it. | Claude | **98%** | 98% | 1 | $0.02 |
| 10 | Pick up the red block, tap it twice on the charging block, put it back down. | Claude | 59% — below the 60% bar | 62% | 12 | $0.32 |
| 11 | Move the cup 6 cm away from you and the red block 4 cm to the left. | Claude | **86%** | 88% | 5 | $0.16 |
| 12 | Lift the soda can up and put it back down where it was. | Claude | 51% — below the bar | 8% | 13 | $0.33 |

Costs and plan counts cover both passes (first at simulator speed, then again at arm speed). Total Gemini spend for all
twelve: about $2.10. Per-example detail (every plan Gemini wrote, each check's pass count and median, the failed run it was
shown) is in `examples/<name>/report.json`.

## How it works

```mermaid
flowchart LR
    A[You: a command] -->|read by Gemini| B[Goal: fixed checks]
    B -->|Gemini writes| C[Plan: steps as data]
    C -->|run on 24 random setups| D[Practice in sim]
    D -->|what failed, step by step, with pictures| C
    D -->|best plan| E[Tune its numbers]
    E -->|200 unseen setups| F{60% or better?}
    F -->|yes| G[Plan library]
    F -->|no| H[Reported as not learned]
    G -->|rehearse from the arm's joints, then run through the shim| I[Arm]
```

Read it left to right. The loop in the middle (plan → practice → feedback → plan) is where the learning happens, and it is
Gemini doing the rewriting, not me.

One example all the way through, **"crush the soda can and move it to the right 5 centimeters"**:

1. **Goal.** Gemini wrote two checks: the can ends 5 cm to the right (required), and the can is squeezed with 150 N. It put
   the second one under *beyond the body*, with its reason: the gripper manages about 45 N, a can needs about 150 N. That
   check is still measured (39 N) but does not decide success. So the honest answer to "crush" is "I can't, here is why",
   and the arm still does the part it can.
2. **Plan.** Gemini's steps come from a fixed list: `posture`, `open`, `move`, `close`, `squeeze`, `release`, `push`, `look`,
   `wait`, `repeat`. It writes no code, so nothing it writes can skip the safety shim.
3. **Practice and feedback.** Its plans scored 50% → 0% → 25% → 58% → 75% over five rounds. Because it is told what touched
   what at each step, it worked out that the wrist camera's bracket was hitting the top of the can, and moved the grip to
   just under the rim with the jaws turned sideways. Its last change was dropping the squeeze step, which was knocking the
   can out of the jaws.
4. **Tuning.** A search then adjusts only the plan's numbers (heights, insets, clearances): 60% → 75% on held-out setups.
5. **Verdict.** 75% of 200 passes the 60% bar, so the plan is stored. The next time the command is given it costs nothing.

## What I learned

| Finding | Evidence | Kind |
|---|---|---|
| Gemini can author methods, but only with detailed feedback | First plans were often below 50%; the can and the box each needed 4–5 rounds | Measured |
| Speed changes which methods work | Plans practised at 1.0 rad/s lost up to 23 points at 0.4 rad/s (tap-on-charger 82% → 59%; the can plan 59% → 36% before it was re-learned) | Measured |
| Gemini recognises a limit of the body | It classed "crush" as beyond the body on its own, citing gripper force | Observed once |
| Tuning numbers helps when the method is right, not otherwise | Can +15 points, box +6; most others within ±2 | Measured |
| This gripper struggles with the can | Scissor jaws squeeze a 6.6 cm cylinder outwards when friction is below about 0.36 | Measured in sim; friction of the real jaws is unknown |
| The pen tap was Gemini's idea | Pick from above, turn the wrist so the pen stands on end, tap the end | Observed |

## What does not work yet

- **Tap the block twice on the charger (59%).** Both taps register in 127 of 200 runs. The block shifts in the jaws at the
  first contact, so the second tap misses or the block is dropped. It passed at 82% at simulator speed.
- **Lift the can and put it back (51%).** The lift works in 132 of 200 runs; the put-back lands a median 0.9 cm from where
  it started against a 1 cm limit. Example 03's grip (under the rim) does better; Gemini did not find it again here because
  each command is learned from scratch. Letting it read methods already in the library for the same object is the obvious
  next step.
- **Everything is simulation.** The real arm sags about 1 cm below its commands, sees objects only from the overhead camera,
  and its jaw friction is unknown. Expect lower numbers on hardware, most of all for grasps.
- **`rocky do` has never run on the real arm.** The path is written (scan the mat, rehearse in sim from the arm's current
  joints, run through the shim only if the rehearsal passes), and tested in sim only.
- **The pen is imagined.** An imagined object never moves the real arm. A real pen has to be on the mat and found by the scan.
- **A bug cost an hour.** Runs froze at random because a simulator renderer was freed from a helper thread. Fixed; each
  example now also runs in its own process.

## For the morning

Recommended order, safest first. Each command scans the mat, rechecks the stored plan on the scene it sees, rehearses, and
only then moves.

```bash
uv run rocky --backend real do "move the charging block to the right 3 centimeters" --gemini-mode auto --arm --max-speed 0.4
```

1. **Charger 3 cm right.** One step, and it is the scripted push that already works on the arm. Add `--dry-run` first to
   see the plan without moving.
2. **Touch the top of the cup**, then **knock the can over.** No grasp needed.
3. **Red block onto the marker or the charger.** First real grasp from a plan.
4. **Move the can 5 cm right.** Likeliest to fail; worth watching closely.

What would change this order: if the scan gives poor object heights (plans use the object's top), start with the push and
the knock-over only, and fix heights before any grasp.

Gemini budget: about $2.45 of the $5 daily limit is left in this worktree's ledger. Reusing a stored plan is free; a new
command costs roughly $0.05–0.17.

## Where things are

| What | Where |
|---|---|
| Report page with videos | `experiments/results/on_request/page/index.html` |
| Per-example reports, videos, film strips | `experiments/results/on_request/examples/<name>/` |
| First pass (simulator speed) | `experiments/results/on_request/examples_sim_speed/` |
| Step vocabulary and runner | `rocky/skills/plan.py` |
| Fixed success checks | `rocky/sim/checks.py` |
| Authoring loop (read, plan, practise, revise, tune, judge) | `rocky/brain/author.py` |
| The twelve commands | `experiments/configs/on_request_examples.json` |
| Run them again | `uv run python scripts/on_request/run_examples.py <name> --gemini-mode live` |
