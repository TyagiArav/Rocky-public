# Rocky learns on request — overnight report, 8 Dec 2026

**The short version.** You type a command; Gemini works out what it means, writes how to do it, practises it in the
simulator and fixes its own method from what went wrong. Twelve commands were tried. **All twelve now pass at the real
arm's speed** (70–98% on 200 setups the method never practised on). Ten passed when learned from scratch; the other two
(59% and 51%) passed only after Gemini was also shown the methods the robot had already learned for the same objects.
Nothing ran on the real arm overnight.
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
| 10 | Pick up the red block, tap it twice on the charging block, put it back down. | Claude | **88%** (59% from scratch; second attempt, with the library shown) | 86% | 15 | $0.35 |
| 11 | Move the cup 6 cm away from you and the red block 4 cm to the left. | Claude | **86%** | 88% | 5 | $0.16 |
| 12 | Lift the soda can up and put it back down where it was. | Claude | **70%** (51% from scratch; second attempt, with the library shown) | 24% | 24 | $0.51 |

Costs and plan counts cover both passes (first at simulator speed, then again at arm speed). Total Gemini spend for all
twelve: about $2.31. Per-example detail (every plan Gemini wrote, each check's pass count and median, the failed run it was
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
    G -.->|shown as worked examples for new commands| C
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
| Earlier methods help with new commands | Two commands failed from scratch (59%, 51%). With the library's plans for the same objects in the prompt, the double tap's first plan passed 24 of 24 practice runs (88% held-out) and the can lift reached 70% | One trial each: a lead, not a proof |
| The pen tap was Gemini's idea | Pick from above, turn the wrist so the pen stands on end, tap the end | Observed |

## Which plans should survive the real arm

The real arm hangs about 1 cm below its commands, and the table's height is a measurement. So each stored plan was run
again with the table a fixed amount higher or lower than the robot is told (100 setups each), and then on 200 held-out
setups with the error spread anywhere within ±1 cm. No Gemini calls; only the plans' numbers were re-tuned.

| # | Command | Table 1 cm lower | Exact | Table 0.5 cm higher | Table 1 cm higher | Spread ±1 cm, as stored | Spread ±1 cm, re-tuned |
|---|---|---|---|---|---|---|---|
| 05 | Knock the can over | 99% | 97% | 96% | 94% | 98% | 98% |
| 08 | Hold the ball up | 89% | 97% | 93% | 94% | 96% | **99%** |
| 04 | Block onto the charger | 91% | 96% | 92% | 84% | 90% | 90% |
| 09 | Touch the cup | 13% | 99% | 97% | 93% | 84% | **96%** |
| 03 | Can 5 cm right | 55% | 78% | 74% | 60% | 72% | **84%** |
| 02 | Charger 3 cm right (push) | 98% | 97% | 19% | 21% | 78% | 76% |
| 10 | Tap block twice on charger | 91% | 95% | 85% | 0% | 70% | **74%** |
| 06 | Block to the marker | 91% | 90% | 90% | 0% | 68% | 69% |
| 07 | Box next to the can (push) | 71% | 80% | 38% | 48% | 68% | 66% |
| 12 | Lift the can, put it back | 30% | 73% | 63% | 40% | 60% | **65%** |
| 01 | Pen tap (imagined pen) | 0% | 97% | 100% | 1% | 45% | **60%** |
| 11 | Cup away, block left | 77% | 90% | 1% | 0% | 54% | 55% |

How to read it: "table higher" is the arm hanging low. A plan that stays high in that column should cope with sag.
Bold means the re-tuned plan gained 3 points or more and replaced the stored one in the library.

What it shows:

- **Knock the can, hold the ball, block onto the charger and touch the cup barely care about height.** These are the best
  bets for the morning.
- **The failures with the table higher are mostly the jaw tips grazing the table, not the task failing.** A graze counts as
  failure here. In the sim, both push plans graze when the arm is 0.5 cm low. The scripted push has worked on the real arm
  anyway, because straight moves there lean against the sag using the joint readings; the sim stress test has no such help,
  so it is harsher than the arm for anything built on straight moves. That is an assumption, not a measurement.
- **Thin objects are the hard case.** The pen is 0.8 cm thick; 1 cm of height error either misses it or hits the table.
- **From now on `rocky do` on the real arm practises with ±0.5 cm of height error**, so a newly learned plan has to tolerate
  it before it is stored.

## On the real arm (8 December, morning)

Eight typed commands went to the real arm at 0.4 rad/s. Four did what was asked, two failed on the arm (both the can), one failed
before the fixes below, and one was refused in sim so the arm never moved.

| # | Command | Plan Gemini chose | What happened on the arm |
|---|---|---|---|
| 1 | move the charging block to the right 3 centimeters | grasp and carry (9 steps) | **Failed.** Jaws closed on nothing; the charger ended tipped on its edge against the jaw. The command still said "success". |
| 2 | same, after fixes | built-in push (1 step) | **Worked.** 0.5 cm from the asked spot (limit 1.2 cm), measured by a scan afterwards. |
| 3 | move the soda can to the left 8 centimeters | side grip near the rim, carry | **Failed.** Gripped (jaws stopped 5.2 cm apart), carried and set down; the can fell over when the jaws opened and rolled off the mat. The command reported the failure. |
| 4 | touch the top of the charging block without moving it | closed jaws straight down | **Worked.** Side camera shows the touch; overhead camera measured 0.0 cm of movement. |
| 5 | pick up the charging block and hold it up | none good enough | **Refused.** Best plan passed 42% of 200 held-out sim runs (needs 60%), so the arm did not move. |
| 6 | move the charging block to the right 3 centimeters (again) | stored push, reused | **Worked.** 0.75 cm from the asked spot, confirmed by the command's own camera check. |
| 7 | move the charging block to the left 4 centimeters, then touch its top | push, look, touch (7 steps) | **Worked.** 1.4 cm from the asked spot (limit 1.6 cm, so only just), then the side camera shows the touch. |

| 8 | crush the soda can and move it to the right 5 centimeters | stored side grip near the rim, with check-and-retry | **Failed.** The scan read the can as 12 cm tall (it is nearer 15), so the open jaws came down onto its top and knocked it over. Check-and-retry saw the can was not where it was being put, went back three times, closed on nothing each time and gave up; the command reported the failure. |

The can's height is the open problem. Gemini's number flips between 12 and 14.5 cm from one scan to the next even
with the side camera's frame (nine scans of one scene: six said 14 to 14.5, three said 12), and taking the middle of
three readings still came out at 12 in the run that mattered. Two tries at computing it from the overhead picture
(the lid's lean against the can's body, and against Gemini's box) disagreed with each other by centimetres. What is
left is to measure it: touch the top with the closed jaws and read the height from the joints. That is not built.

A push "away from you 4 centimeters" was planned (76% held-out) but not run: the charger would have stopped about
1 cm from the pen, which the tracker cannot see and the rehearsal does not know about.

![The charger push, before and after](real/charger_right.jpg)

![Move left, then touch](real/left_then_touch.jpg)

![The can: gripped, carried, set down, and falling as the jaws open](real/can_left.jpg)

![The touch](real/touch.jpg)

### What the real arm showed, and what changed because of it

- **A plan that ran is not a goal that was met.** Trial 1 reported success with the charger on its side. After a real
  run the arm now folds away, the overhead camera measures where things ended up, and the command fails unless the
  goal's position checks are confirmed. A newly written plan that fails this is dropped from the library. Lifts,
  taps and tilts cannot be measured from above and are listed as not measured.
- **The dry run did not predict the real run.** Each scan names objects afresh ("charger_adapter", then
  "charger_block"), so the stored plan was not found and Gemini wrote a different one. Stored plans are now matched by
  shape and size, and an object the plan never names no longer has to match.
- **A short plan beats a long one when scores are close.** The 9-step grasp had beaten the 1-step push by one point of
  24 practice runs. Within 5 points the plan with fewer steps is now kept.
- **Practice started from a pose the real arm is never in.** Practice starts with the arm raised above the tallest
  object; the real arm starts folded at rest and could not rise past a 14 cm can. A `ready` move now takes the arm
  from rest to the practice start pose, in the rehearsal and on the arm.
- **Rest left the jaws open, hiding objects from the camera.** Rest now closes them.
- **The scan dropped an object resting beside the folded arm**, because it touched the safety margin drawn round the
  arm. A scan now keeps a blob with under 15% of its area inside that margin.
- **Heights now come from the side camera** (Arav's suggestion). Its frame goes to Gemini with the overhead one. The can
  read 14 to 15 cm with it against 12 cm without, where 12 was also the old cap; objects may now be up to 18 cm tall.
  The height matters twice for a tall object: for the grip, and because the overhead camera sits only 43.5 cm up, so a
  tall object's top appears far from its base. Four scans gave 15, 14, 12 and 14.5 cm, so it is still a guess, not a
  measurement; the side camera is not calibrated to the table.
- **The "touched" check was wrong for a command with two parts.** It measured how far the object ended from where the
  episode began, so "move it 4 cm, then touch it" could never pass: six plans scored 0% and 24 cents were spent
  before I saw why. It now measures from where the object was when the last touch began; the same command then
  passed 98% of 200 held-out setups with Gemini's first plan.
- **A dark can shows the overhead camera only its lid.** Its radius came out 2.0 cm; Gemini's wider box is now used
  for a standing cylinder when larger (2.9 cm).

### Height by touch (8 December, midday)

A tall object's height is no longer Gemini's guess. Before a command runs, the arm rises above the tallest thing the
sim lab allows (18 cm), brings its closed jaws down the line along which the overhead camera sees the object's top
(the top is somewhere on that line whatever its height), and stops when the tip no longer follows its commands down.
The joints then give the height, measured to the jaws' lowest point.

| Where | True height | Told beforehand | Read by touch |
|---|---|---|---|
| sim | 15.6 cm | 12.0 | 15.7 |
| sim | 12.2 cm | 14.5 | 12.3 |
| sim | 9.0 cm | 12.0 | 9.1 |
| sim | 17.5 cm | 12.0 | 18.0 |
| real can | not measured by ruler | 14.5 (Gemini, this scan) | 14.2 |

On the real can the probe left it standing and shifted it about 0.7 cm (frames in `runs/real_trials/probe1/`). The lid
is recessed a few millimetres inside its rim, so 14.2 cm may be that much short. Two scan faults were found on the
way and fixed: the lid's bright rim and bright middle were counted as two objects, and a dark can, whose lid is all
the camera sees, was stood half a lean away from its lid instead of a whole one (about 1.5 cm out for this can).
A can standing where the arm unfolds from rest (about 16 cm in front of the base) is knocked by `ready` in sim; not fixed.

**Trial 9, the can command with the height felt for first** (`runs/real_trials/t11_can_probe/`). The probe read 14.9 cm
and the stored side-grip plan passed its rehearsal (0 refused commands, 0 arm-table contacts). On the arm the open jaws
came down either side of the lid without touching it, which is what the height reading was for. But they stopped about
2 cm short of the can and 1 cm to its right, so closing them pushed the can out from between the tips. Arav then put
the can back between the jaws by hand, so everything after that (a 4.2 cm grip, a tilted lift, two more empty closes)
says nothing about the plan. The command reported failure: the can ended 6.5 cm from the asked spot.

The can is where the scan puts it: its base, drawn on the overhead picture from the lid and the felt height, lands on
the bottom of the can in the picture. So the 2 cm is the arm's: at 14 cm above the table, with the jaws level, the
gripper is not where the arm model says. The joint-zero corrections were measured from touches on the table, with the
jaws pointing down, and nothing has checked them this high. Not measured yet, so the cause is a guess.

### What is still wrong

- **The gripper is about 2 cm off at can height** (trial 9). Next: hold the closed tip at known points 10 to 15 cm up,
  compare where the overhead camera sees it with where the model draws it, and correct the difference.

- **Setting a tall, empty can down.** The plan releases it about 0.6 cm above the table with the jaws at full speed,
  which passes in sim (92% held-out, and upright in a rehearsal across can weights 15 to 100 g and friction 0.3 to 0.9)
  and failed the one time it was tried. Why it fell is not known from one run: the can may have been tilted in the
  grip, or the opening jaw may have flicked it. A set-down that lowers until the arm feels the table and opens slowly
  is the likely fix; it is not built.
- **A missed grasp does not stop a plan** (trial 1). The check-and-retry work is in another branch.
- **The pen cannot be followed**: it is too thin and too dark for the overhead tracker.
- **Cost of a new command varies a lot**: 2 cents when the first plan works, 16 to 18 cents when four revisions are
  needed. The morning used about $1.10 of Gemini.

## What does not work yet

- **Two scores are second attempts.** The double tap (88%) and the can lift (70%) failed from scratch and were learned
  again with the library shown to Gemini. Each is the better of two attempts on the same 200 setups, so they flatter a
  little. The from-scratch attempts are kept in `examples_no_experience/`.
- **The can lift leans on the number search.** Gemini's plan as written scored 24%; tuning its heights and inset took it to
  70%. The method is right but touchy, which usually transfers badly to hardware.
- **Everything is simulation.** The real arm sags about 1 cm below its commands, sees objects only from the overhead camera,
  and its jaw friction is unknown. Expect lower numbers on hardware, most of all for grasps.
- **On the real arm an object's height is Gemini's guess from the overhead picture.** Plans aim at an object's top or
  centre, so a height guess that is 1–2 cm off moves the grip by that much. Practice covers about 6% error in size. Check
  the heights `rocky --backend real scan` reports before trying a grasp, the can most of all.
- **`rocky do` has never run on the real arm.** The path is written (scan the mat, rehearse in sim from the arm's current
  joints, run through the shim only if the rehearsal passes), and tested in sim only.
- **The pen is imagined.** An imagined object never moves the real arm. A real pen has to be on the mat and found by the scan.
- **A bug cost an hour.** Runs froze at random because a simulator renderer was freed from a helper thread. Fixed; each
  example now also runs in its own process.

## For the morning

Run these from this worktree (`.claude/worktrees/learn-on-request`): the branch is not merged, and the plan library
(`data/skills/plans.json`, not tracked by git; a copy is in `plans_library.json` here) lives in it.

Recommended order, safest first. Each command scans the mat, rechecks the stored plan on the scene it sees, rehearses, and
only then moves.

```bash
uv run rocky --backend real do "move the charging block to the right 3 centimeters" --gemini-mode auto --arm --max-speed 0.4
```

1. **Charger 3 cm right.** One step, and it is the scripted push that already works on the arm. Add `--dry-run` first to
   see the plan without moving.
2. **Knock the can over**, then **touch the top of the cup.** No grasp needed, and the least sensitive to height error.
3. **Red block onto the charger.** First real grasp from a plan; held up at every height error tested.
4. **Move the can 5 cm right.** Likeliest to fail; worth watching closely.

What would change this order: if the scan gives poor object heights (plans use the object's top), start with the push and
the knock-over only, and fix heights before any grasp.

Gemini budget: about $2.25 of the $5 daily limit is left in this worktree's ledger. All twelve plans are in the library
(`data/skills/plans.json`), so reusing one is free; a new command costs roughly $0.05–0.17.

## Where things are

| What | Where |
|---|---|
| Report page with videos | `experiments/results/on_request/page/index.html` |
| Per-example reports, videos, film strips | `experiments/results/on_request/examples/<name>/` |
| First pass (simulator speed) | `experiments/results/on_request/examples_sim_speed/` |
| From-scratch attempts at 10 and 12 | `experiments/results/on_request/examples_no_experience/` |
| Step vocabulary and runner | `rocky/skills/plan.py` |
| Fixed success checks | `rocky/sim/checks.py` |
| Authoring loop (read, plan, practise, revise, tune, judge) | `rocky/brain/author.py` |
| The twelve commands | `experiments/configs/on_request_examples.json` |
| Run them again | `uv run python scripts/on_request/run_examples.py <name> --gemini-mode live` |
