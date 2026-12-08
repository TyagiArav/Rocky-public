# A learned correction on top of a plan: first test (sim only)

**Answer.** On the one plan where check-and-retry gained nothing, a small learned policy that shifts the gripper tip
while the plan runs lifts the nudged pass rate from 62% to 82.5% on the 200 held-out setups, and the calm pass rate from
81.5% to 86.5%. It took 35 minutes to train on this laptop. One plan, one training seed, simulation only.

Command: "slide the cardboard box over next to the soda can without knocking the can over." The plan is one `push` step.

| 200 held-out setups, 0.4 rad/s | Calm | Nudged 1-4 cm before first touch | Arm-table contact runs (calm / nudged) | Seconds per run (calm / nudged) |
|---|---|---|---|---|
| Plan as written | 81.5% | 62.0% | 4 / 16 | 16.2 / 23.1 |
| Plan with check-and-retry | 81.0% | 60.5% | 6 / 13 | 19.5 / 26.4 |
| Plan + learned correction | **86.5%** | **82.5%** | 3 / 17 | 15.1 / 21.7 |

Same setups, nudges and seeds as `disturb.json`. Success is the plan's fixed goal checks with no arm-table contact.
With the correction forced to zero the run is the plan's own, step for step (81.5% / 62.0%, checked).

## What was built

- The plan runs unchanged. Between it and the robot sits a wrapper (`rocky/learn/residual.py`). Four times a second a
  small network sees what the arm can sense and answers with a change to a sideways shift of the tip: at most 0.4 cm per
  decision, never more than 2.5 cm from where the plan wants the tip. Every shifted command still goes through the safety shim (0 refused commands in the scored runs).
- It sees only what the real arm would have: the tip's place from the joints, the overhead camera's view of the box and
  the can while the arm is not covering them, where the plan last looked, and what the plan is asking for.
- Training (`scripts/on_request/residual.py train slide`): 600 runs of the plan as written go into the learner's memory
  first (the demonstrations, 65% of them passes). Then SAC learns for 600,000 decisions on practice setups, 80% of them nudged.
  The only reward is at the end of a run: the fixed checks' verdict plus half their grade.
- The policy was picked on 200 separate validation setups (61.5% as written, 84% best). The held-out setups were used once, to score.

## What is fact and what is a guess

- Fact: the numbers above. The gain under nudges is 41 more passes out of 200.
- Fact: the plan's main failure is the box bumping the can (57 of its 76 nudged failures). The policy lowers that.
- Guess: how it does so. I have not looked at what the policy does differently; most likely it steers the push line and
  eases off near the can.
- Not improved: arm-table contact under nudges (16 runs before, 17 after). A sideways shift can lower the tip by about
  half a centimetre, and the reward did not train that away.
- Unknown: whether it repeats with another training seed, on other plans (a grasp needs more than a sideways shift),
  and on the real arm. The real arm cannot yet tell when the camera's view of an object is blocked, and a policy's motion cannot be
  rehearsed step for step the way a plan's is.

## Files

`residual/slide/policy.zip` (the policy), `training.json` (validation curve), `score.json` (the table's numbers).
