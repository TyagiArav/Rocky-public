# Check-and-retry when the table changes under a running plan

**Answer.** With check-and-retry on, the twelve stored plans pass **74%** of runs in which the object is nudged
before the arm reaches it, against **35%** as written (+39 points), and **57%** of runs in which a carried object is
dropped, against **24%** (+33 points, eight plans). When nothing is disturbed the checks cost no success (**90% → 91%**;
the worst single plan loses half a point) and about **2 seconds per run** (19 s → 21.5 s on average), almost all of it one
extra look at the end of plans that put something down.

All of this is simulation at the real arm's speed (0.4 rad/s), 200 held-out setups per plan and condition, no Gemini
calls. Nothing here has run on the real arm.

## What was added

A plan as written only reacts to the table where Gemini happened to write a `look` step. Check-and-retry leaves the
plan untouched and wraps its execution (`run_plan(robot, plan, check=True)` in `rocky/skills/plan.py`, off by default):

```mermaid
flowchart TD
    S[run the next step of the plan] --> W{while it runs: anything off?}
    W -- "no" --> S
    W -- "moved: an object not yet handled is seen elsewhere,<br/>gripper well away from it" --> R
    W -- "empty: jaws closed around an object, stopped on nothing" --> R
    W -- "dropped: jaws holding something reached their command" --> L{swing aside and look:<br/>has it landed on the table?}
    L -- "no: still held, loosely" --> S
    L -- "yes" --> R
    W -- "misplaced: a put-down or pushed object<br/>is not where it was being put" --> R
    R[open jaws, get clear of the camera, look again] --> C{fewer than 3 retries,<br/>object within reach?}
    C -- "yes" --> B[go back to the object's 'open' step<br/>and the posture before it] --> S
    C -- "no" --> G[stop and say why]
```

How to read it: the left loop is the plan running normally; each labelled arrow is one of four generic checks, and
all four lead to the same recovery. None of the checks knows which command is running.

Two rules keep a retry meaningful:

- **Only what the real arm could sense is used.** Object positions come from `locate`, and only for objects the
  overhead camera has a clear line to (`TaskSim(occlusion=True)` casts rays from the simulated camera; an object under
  the arm is not seen). The gripper checks use the jaw's own angle reading against its command.
- **Places stay where the plan meant them.** A point like "5 cm right of the block" is measured from where the block
  is now until the plan has picked it up, and from where it was after that. So a dropped block is fetched from where
  it fell but still carried to the place the plan intended, and redoing steps does not move things twice.

## How it was tested

`scripts/on_request/disturb.py` runs each stored plan on its 200 held-out setups in three worlds, each as written
and with checks:

| World | What happens | When |
|---|---|---|
| Calm | nothing | – |
| Nudged | the first object the plan handles jumps 1 to 4 cm in a random direction | a random moment before the arm first touches it in that setup's undisturbed run |
| Dropped | the jaws go slack for 0.3 s and let go | a random moment in the middle 70% of the time the object is carried in that setup's undisturbed run |

The disturbance is part of the setup (`config["disturb"]`, drawn from a per-setup seed), so both executors face the
same one and a rerun reproduces it. A nudge was applied in 2,325 of 2,400 runs and a drop in 1,515 of 1,600 (the rest
had no room for one; they are still counted in the rates below). Success is the plan's fixed goal checks with zero
arm-table contact, as everywhere else.

One judgement call: **after a nudge the goal checks measure from where the nudge left the object.** "Move the
charger 3 cm right" then means 3 cm right of its new place, and "touch the cup without moving it" is not failed by the
nudge itself. This applies to both executors. Without it three of the goals could not be met by any executor.

## Results

Each cell is *as written → with checks*, 200 setups.

| Command | Calm | Nudged | Dropped | Arm-table contact runs, calm / nudged / dropped | Retries per run with checks, calm / nudged / dropped | Seconds per run, calm / nudged / dropped |
|---|---|---|---|---|---|---|
| Pick up the pen and tap it on the table | 98% → 98% | 48% → 84% | 24% → 40% | 0 → 0 / 0 → 0 / 0 → 31 | 0.00 / 0.84 / 1.08 | 30 → 30 / 29 → 34 / 29 → 44 |
| Move the charger right 3 cm (push) | 96% → 96% | 19% → 71% | – | 0 → 0 / 3 → 0 | 0.00 / 0.61 | 9 → 9 / 18 → 13 |
| Crush the can and move it right 5 cm | 83% → 84% | 18% → 46% | 39% → 44% | 0 → 0 / 0 → 0 / 0 → 0 | 0.23 / 1.39 / 1.08 | 27 → 29 / 32 → 40 / 27 → 37 |
| Put the block on top of the charger | 94% → 98% | 24% → 96% | 25% → 76% | 0 → 0 / 1 → 2 / 0 → 2 | 0.08 / 0.92 / 1.10 | 16 → 20 / 17 → 27 / 17 → 35 |
| Knock the can over | 97% → 97% | 82% → 90% | – | 0 → 0 / 0 → 0 | 0.00 / 0.55 | 9 → 9 / 9 → 9 |
| Set the block down on the marker | 90% → 90% | 20% → 88% | 2% → 53% | 2 → 2 / 6 → 4 / 2 → 9 | 0.13 / 0.93 / 1.17 | 24 → 29 / 25 → 34 / 24 → 46 |
| Slide the box next to the can (push) | 82% → 81% | 62% → 60% | – | 4 → 6 / 16 → 13 | 0.07 / 0.44 | 16 → 20 / 23 → 26 |
| Pick up the ball and hold it up | 99% → 99% | 24% → 96% | 0% → 64% | 0 → 0 / 1 → 1 / 0 → 0 | 0.00 / 0.76 / 0.67 | 10 → 10 / 11 → 17 / 10 → 16 |
| Touch the top of the cup | 98% → 98% | 74% → 82% | – | 0 → 0 / 0 → 0 | 0.00 / 0.43 | 7 → 7 / 6 → 8 |
| Move the cup away 6 cm and the block left 4 cm | 84% → 87% | 22% → 61% | 41% → 65% | 2 → 2 / 3 → 4 / 2 → 2 | 0.21 / 0.91 / 1.46 | 25 → 29 / 26 → 34 / 27 → 38 |
| Tap the block twice on the charger | 92% → 96% | 23% → 92% | 55% → 69% | 5 → 3 / 13 → 3 / 12 → 9 | 0.13 / 0.88 / 0.73 | 32 → 35 / 30 → 41 / 32 → 47 |
| Lift the can and put it back | 69% → 71% | 3% → 24% | 2% → 44% | 0 → 0 / 0 → 0 / 0 → 0 | 0.58 / 1.61 / 1.70 | 25 → 33 / 27 → 42 / 25 → 44 |
| **Mean over the plans** | **90% → 91%** | **35% → 74%** | **24% → 57%** | 13 → 13 / 43 → 27 / 16 → 53 (totals) | 0.12 / 0.86 / 1.12 | 19 → 22 / 21 → 27 / 24 → 38 |

Numbers per plan and condition, with how often each check fired, are in `disturb.json`. Videos of one nudged run of
"put the block on the charger" are in `disturb/` (`nudged_as_written.mp4` closes on thin air and carries nothing;
`nudged_with_checks.mp4` sees the block move, re-aims and stacks it).

With 200 setups a rate near 50% has a sampling error of about ±7 points and one near 95% about ±3, so differences of
a point or two between cells are noise.

### What the calm column says

Facts: no plan loses more than half a point with checks on; four gain 2 to 5 points because a grasp that misses in a
calm run (the jaws close on nothing) is now tried again. The time cost is zero for plans that put nothing down
(pen, ball, knock, touch) and 2 to 8 seconds for those that do: at the end the arm swings aside so the camera can confirm
the object is where it was put. The can plans also pay for looks when the can hangs loosely by its rim, which the
gripper's reading cannot tell from an empty hand (the "still held, loosely" branch in the diagram).

## What it fixes and what it cannot

Which checks did the work (all twelve plans, with checks on):

| Check | Times fired, nudged runs | Times fired, dropped runs |
|---|---|---|
| moved (seen from afar, re-aimed before contact) | 957 | 2 |
| empty (jaws closed on nothing) | 939 | 563 |
| dropped (confirmed on the table) | 186 | 1,264 |
| misplaced | 60 | 133 |
| held loosely (looked, carried on) | 30 | 147 |

**Fixed well** (facts):
- A nudge the camera can see while the arm is still away: the plan re-aims before touching anything.
- A nudge that happens under the arm on a grasp plan: the jaws close on nothing, the arm looks and goes again.
  The block and ball plans go from about 20–25% to 88–96%.
- A dropped block or ball: 53–76% pass, from 0–55%.

**Not fixed** (facts, with my reading of why marked as such):
- **A late nudge on a plan that never grasps.** Pushing, touching and knocking give no "empty jaws" signal, and the
  object is hidden under the arm in the last part of the approach. Push-the-charger stops at 71% and touch-the-cup
  at 82% for this reason.
- **Sliding the box next to the can** gains nothing (62% → 60%). My reading, not verified in detail: the push
  target was tuned for one direction of approach, and a nudged box is pushed from another angle and ends too far from
  or against the can. That is a limit of the plan's numbers, not of noticing the nudge (the nudge was noticed 70 times).
- **The soda can.** The two can plans stay under 50% in every disturbed case. The can is light and held just under
  its rim; when it is knocked or dropped it usually ends on its side, and the executor has no way to see that (the
  camera gives a position, not which way up). It then closes on nothing until the retry limit. The can-lift plan is
  also the weakest when calm (69%).
- **A dropped pen.** 24% → 40%, and 31 of 200 runs touch the table with checks on (none as written). The pen
  falls somewhere new, often further out, and the re-grasp there is at the edge of the arm's reach.
- **Retries are motion nobody rehearsed.** Arm-table contacts fall under nudges (43 → 27 runs of 2,400) but rise
  under drops (16 → 53 of 1,600), because the object is picked up from a place the plan was never practised at.
  Those runs count as failures in the table.
- Giving up: with checks on, the retry limit was reached in 88 nudged and 164 dropped runs; the arm stops with its
  jaws open and a message naming the last failed check.

## What the real arm would need

1. **A `can_see` on the real backend.** The tracker already marks an object `hidden` when the arm covers it
   (`rocky/perception/tracker.py`); exposing that as `can_see(name)` is what the "moved" check needs. I did not add
   it because it cannot be tested without the rig. Without it, on the real arm today only the gripper checks and the
   look after `_clear_view` work.
2. **A look costs arm travel there.** In sim the arm lifts and swings aside at the shoulder (3 to 5 s at 0.4 rad/s).
   On the real arm `_clear_view` folds back over the rest spot, which is a longer trip, and each `locate` waits for a
   camera frame newer than the last command. I have not measured the feed's frame rate, so the real cost per look is
   unknown; the watching-while-moving check would be limited by it.
3. **The overhead camera loses objects under the arm.** Everything in the last few centimetres of an approach is
   invisible, which is exactly where the unfixed cases above come from. The wrist camera could cover that gap; it is
   not modelled in sim.
4. **Rehearse each retry.** `rocky do` rehearses a plan in sim from the arm's current joints before it moves. A retry
   starts from a new scene, so the same rule should apply before each one: re-scan, rehearse the remaining steps,
   and go only on zero contacts. The drop column shows why.
5. **The slack-jaw reading.** The "dropped" check assumes a jaw holding something stays short of its command. That
   holds in sim; the real gripper runs at half torque with soft gains, so the threshold (0.006 rad) needs checking on
   the arm, with nothing in reach, before it is trusted.
6. **Which way up.** A can on its side defeats the retries. The scan's outline could tell a lying can from a standing
   one (a 12 × 6.6 cm blob instead of a 6.6 cm circle); that would let the executor stop at once instead of trying
   three times.

## Reproduce

```
uv run python scripts/on_request/disturb.py            # about half an hour on 11 cores
uv run python scripts/on_request/disturb.py --table    # this table from disturb.json
uv run python scripts/on_request/disturb.py --film "top of the charging"
```

The plan library is `data/skills/plans.json` (copied from `plans_library.json` here). Check-and-retry is not yet
wired into `rocky do`; that, and the real-arm items above, are the next steps.
