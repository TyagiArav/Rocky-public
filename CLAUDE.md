# Rocky

SO-101 arm with a camera. A command loop (Gemini Robotics ER 2 calls existing skills) and a
curiosity loop (sim lab trains new skills) share one skill library. Full plan: `Rocky Build Plan v2.md`.

## Rules

1. Sim first. Every new motion runs in the MuJoCo viewer before it runs on hardware.
2. No motor writes outside the safety shim (`rocky/io/safety.py`). The shim and its tests come first.
3. Claude may run the real arm without Arav at the desk (Arav approved this on 2026-12-04), but only
   while it can see the arm. Before each run: every camera feed is live (`rocky stream`'s `/status.json`,
   or `rocky --backend real look --camera <name>` for each one; a missing or stale feed means no run), and
   Claude has looked at every camera and found the workspace clear of pets, cables and anything the task
   does not use. People may be in view while the arm moves (Arav, 2026-12-05: it is too slow and weak to hurt anyone). Between skill calls and after the run, look again. On anything
   unexpected (a contact that was not planned, a joint far from its goal, a feed going
   stale) run `rocky --backend real stop` and tell Arav. Unattended runs never loosen the safety shim's limits.
4. Generated reward code runs in the sandbox and in sim. It never runs against the arm.
5. Every Gemini call is logged with its prompt, image, and reply (`data/gemini_logs/`), so experiments can be replayed.
6. The Gemini key lives in `.env` and is a restricted key (unrestricted keys get a 403).

When the arm is not connected, all work is sim-only and nothing may assume hardware.
Success is always measured by the fixed success check, never by the reward.

## Commands

- `uv sync` — install (Python 3.12)
- `uv run pytest` — tests
- `uv run python -m rocky.learn.train --config experiments/configs/push_manual.yaml --seed 0` — train SAC
- `uv run python -m rocky.learn.evaluate <policy.zip>` — score on `experiments/heldout.json`
- `uv run python -m rocky.learn.plots --results experiments/results/push_rewards` — report figures
- `uv run rocky --help` — tool layer CLI (`look`, `joints`, `run-skill`, `stop`)
- `uv run rocky calibrate leader` (or `follower`) — by-hand arm calibration, saved to `data/calibration/`
- `uv run rocky calibrate table` — overhead camera to table position, and the follower's joint-zero corrections, from touching the jaw tip to paper scraps (torque off); saved to `data/calibration/table.json` and `follower_joint_offsets.json`. Redo it if the camera, the arm's mount or the work surface moves
- `uv run mjpython -m rocky.tools.cli teleop` — leader arm drives the simulated follower in the viewer
- `uv run rocky teleop --follower real` — leader arm drives the real follower (asks before torque on)
- `uv run rocky --backend real joints` (or `look`, `stop`) — the real follower; ports in `data/hardware.json`
- `uv run rocky --backend real scan` — find the objects on the mat in the overhead camera (Gemini names them; `--no-gemini` for plain boxes); saved to `runs/real_scene.json`. Only bright objects on the dark mat are seen, and a paper scrap touching an object is measured as part of it
- `uv run rocky --backend real say "push the charger left 8 cm" --gemini-mode auto --arm --max-speed 0.4` — typed command on the real arm: scans, runs Gemini's skill calls through the shim, then rests. `listen` is the spoken version (`--wav <clip>` or the microphone, which only works from Arav's terminal). Without `--arm` nothing moves; `--dry-run` shows the calls only
- `uv run rocky --backend real run-skill rest --arm` — fold the arm down near its base; always run before torque off, or the limp arm falls where it is
- A learned push on the real arm (`push_learned`, which `say`/`listen` pick when a library skill covers the object) sets itself up: the control period grows so one command is the trained step (0.4 rad/s x 0.125 s = 1.0 x 0.05, slow motion, speed cap untouched), the shim's floor is raised 1.2 cm because the arm hangs about 1 cm below its commands, and the skill gives up (the arm then rests) if the object nears the mat's edge, the tip nears the table or a joint is held far from its command. Run with `--max-speed 0.4`; faster is untested
- `uv run rocky say "pick up the can and put it on the marker" --gemini-mode auto --learn` — learning on request (also `listen --learn`). With `--learn` Gemini is offered `learn_skill`; when the request needs pick-and-place and no library skill covers the object, it asks for one, the sim lab learns it (about 2 minutes: one Gemini call estimates the object's mass and friction, a search tunes the grasp routine's numbers on randomized copies of the object, and the fixed check `pick_place_success` on 200 held-out setups must pass 60%), and Gemini then calls `pick_place`. Without `--learn` nothing about `say` changes. `uv run rocky learn pick_place <object>` runs only the learning step; reports go to `experiments/results/on_request/`
- `uv run rocky do "pick up the pen and tap it on the table" --gemini-mode auto` — any task, worked out on the spot. Gemini reads the command into a goal (a list of fixed checks from `rocky/sim/checks.py`; parts the body cannot do go under "beyond the body" and are measured, not required), writes the method as a plan of steps (`rocky/skills/plan.py`), the plan is practised on randomized copies of the scene (`rocky/sim/task_env.py`), Gemini revises it from what happened, a search tunes its numbers, and 200 held-out setups decide whether it joins `data/skills/plans.json` (60% needed). On the sim backend the plan then runs in the practice simulator; on the real arm (`--backend real ... --arm --max-speed 0.4`) it is rehearsed in sim from the arm's current joints and runs only if every check passes with no refused command and no arm-table contact. A command with an imagined object never moves the real arm. `--dry-run` stops after practice; `--relearn` ignores the stored plan
- A plan is data, never code: Gemini chooses steps and numbers from the vocabulary in `LANGUAGE` (`rocky/skills/plan.py`), and tested routines carry them out through the safety shim. Adding a step type or a check means writing and testing it in the repo; nothing Gemini writes is executed (rule 4 still holds)
- `uv run python scripts/on_request/run_examples.py [names]` — the example commands in `experiments/configs/on_request_examples.json`, each authored from scratch; reports, videos and frames go to `experiments/results/on_request/examples/<name>/`. `--summary` prints the table `--experience` shows Gemini the library's plans for the same objects (two commands that failed from scratch passed with it); `--to-library` stores every passed example in `data/skills/plans.json`; `kill -USR1 <pid>` prints where a stuck run is
- `uv run python scripts/on_request/stress.py [--retune] [--adopt]` — each stored plan with the table higher or lower than the robot is told (the real arm sags about 1 cm); `--retune` re-tunes the numbers with ±1 cm of height error in practice, `--adopt` stores the ones that gained. `TaskSim(height_error_m=...)` is a fixed error, randomization key `height_error_m` a per-setup one; `rocky do` on the real arm practises with ±0.5 cm
- `uv run python scripts/on_request/disturb.py [--n 40] [words]` — each stored plan on its held-out setups, calm, with the object nudged before the arm reaches it, and with a held object dropped, each as written and with check-and-retry; numbers in `experiments/results/on_request/disturb.json`, write-up in `DISTURB.md`. `--film` records one nudged run both ways, `--table` prints the saved numbers
- Check-and-retry is `run_plan(robot, plan, check=True)` (`rocky/skills/plan.py`), off by default and not yet wired into `rocky do`: the executor redoes steps (3 times at most) when an object it has not handled is seen moved, the jaws close on nothing, a held object is lost, or a put-down object is not where it was put. It only trusts the camera for objects the arm is not covering (`can_see`; `TaskSim(occlusion=True)` models that, the real backend has no `can_see` yet, so there only the gripper checks and the look after `_clear_view` work). A retry is motion that was never rehearsed: on the real arm it must be rehearsed in sim from the new scene first
- A disturbance is part of a setup's config (`config["disturb"]`, from `TaskSim.sample_disturbance`), so runs without one are unchanged. After a nudge the checks measure from where the nudge left the object
- Holding something from the side: the `sideways` posture puts the wrist camera on top, and its bracket stops a tall object from sitting deep between the jaws, so a drinks can is held just under its rim. Level jaws only reach 24 to 34 cm from the base
- A learned pick-and-place is numbers, not a policy: `params` in its `data/skills/library.json` entry, used by the fixed routine in `rocky/skills/grasp.py`. On the real arm the `pick_place` skill first rehearses the exact move in sim from the arm's current joints and does not move unless the object ends on the target with 0 refused commands and 0 arm–table contacts. It has not run on the real arm yet
- Grasping in sim needs a scene whose `interaction` is `pick_place` (or `pick`): only those scenes get box-shaped jaws, the wrist camera as a box and stiff contacts (`rocky/sim/scene.py`); push scenes are built exactly as before. For a sim demo: `rocky reset --scene <json with "interaction": "pick_place">`
- What the gripper can take from above: up to 7.5 cm across, and in sim a 4 cm can passes about 90% while a charger 5.5 cm across passes about 65% and a full-size drinks can (6.6 cm) fails, because the moving jaw comes down on its rim; such an object is reported as not learnable and nothing is added to the library
- `uv run python scripts/real/run_skill_real.py <out_dir> <skill> '<args json>' 0.4` — one skill on the real arm with frames, joints and the object's track logged for `scripts/real/replay_tracker.py`
- `scripts/real/rehearse_push.py` and `rehearse_skill.py` rehearse a real run in sim from the arm's current joints
- `uv run rocky --backend real do "<command>" --gemini-mode auto --arm --max-speed 0.4` — any typed command on the real arm: scans (a `side` camera's frame goes to Gemini for heights), reuses a stored plan for the command or has Gemini write one and practises it in sim, rehearses it from the arm's joints, runs it only if the rehearsal has 0 refused commands and 0 arm–table contacts, rests, then checks the goal's positions with the overhead camera and fails if they are not confirmed. `--dry-run` stops before the rehearsal. `scripts/real/trial.sh <out_dir> "<command>"` does the same with both feeds saved twice a second
- On the real arm `do` first feels for the height of anything Gemini takes to be 8 cm or taller (`measure_height`: closed jaws come down the overhead camera's line of sight to the object's top until the tip stops following its commands; rehearsed in sim first). `uv run python scripts/real/measure.py rehearse` then `run` does only that. An object whose lid projects outside the scan area is not seen at all: a 14 cm can must stand within about 8 cm of the mat's centre line
- `ready` is the way out of rest: plans are practised from a pose above the tallest object, and `do` brings the real arm there first. `rest` closes the jaws, since an open jaw hides objects from the overhead camera
- Before any real push, rehearse it in sim from the arm's current joints and read the rejected-command and arm–table contact counts (contacts must be 0; rejected must be 0 for a scripted skill, while a learned push may have a few commands held at its raised floor) before starting the real run; never chain the two in one command
- The arm's outline in the overhead picture includes a box for the wrist camera and its bracket (`WRIST_CAMERA_BOX` in `rocky/perception/tracker.py`, fitted with `scripts/real/fit_wrist_camera_box.py`); refit it if the camera mount changes
- The overhead camera's position (`data/calibration/overhead_camera.json`) comes from the jaw tip held at known points in the air; redo it with the table calibration. During motion the backend stops the arm if any camera feed goes stale
- `uv run rocky camera-feed` — Arav runs this in his terminal; it publishes the follower's camera to `runs/cameras/feed.jpg` so `look` works for Claude, whose own commands have no macOS camera permission
  It publishes every camera in `data/hardware.json` `cameras` (name -> the unique id `rocky cameras` prints, which names the USB port, or a bare index; default: just the wrist one at `camera_index`); the wrist one stays `feed.jpg`, others are `feed_<name>.jpg`
  A camera mounted turned gets `camera_rotation` in `data/hardware.json` (name -> 90, 180 or 270 degrees clockwise); its feed and `look` are then upright
- `uv run rocky stream` — read-only phone page of every camera feed on 127.0.0.1:8765 (`--demo` for test pictures, no cameras needed); `ROCKY_STREAM_PASSWORD` in `.env` turns on a password

## Layout

```
rocky/io/          safety shim, robot backends (sim, real follower), leader arm
rocky/perception/  table calibration, Gemini pointing, tracker
rocky/skills/      scripted skills, policy loader, grasp routine, step-plan interpreter, registry
rocky/sim/         scene builder, Gymnasium envs, pick-and-place task, any-task sim and its fixed goal checks, randomization, vendored SO-101 model
rocky/learn/       SAC training, reward loop, grasp search, sandbox, eval
rocky/brain/       voice session, function declarations, curiosity, learning on request, plan authoring (`author.py`)
rocky/tools/       CLI and MCP server
experiments/       configs, seeds, results for EC518
data/              calibration, demos, Gemini logs
```

## How to explain things to Arav

Adapt your explanations to these preferences, and refine your approach based on my feedback.

I understand information best when I can see its purpose, structure, and cause-and-effect relationships. I tend to retain meaning better than exact wording. Introducing many variables at once makes explanations harder to follow.

**Structure explanations**
- Lead with the answer or central idea in plain language.
- Explain what problem the concept solves, then how it works.
- Start with a simple, accurate model. Add complexity in layers, explaining what each new detail changes.
- Connect unfamiliar concepts to things I already understand, and define new terms when first used.
- Use one concrete example throughout. Show how changing an important variable changes the outcome.
- Keep variables, assumptions, and intermediate conclusions visible.
- Make causal links explicit: "A changes B because…"

**Prioritize useful visuals**
- Proactively include visuals when explaining interacting parts, dependencies, processes, sequences, or branching possibilities.
- Use rendered Mermaid diagrams when supported for system maps, flowcharts, and decision trees. Avoid showing raw diagram code unless I request it.
- Use whiteboards for exploring complex problems, grouping ideas, and revising models together.
- Use tables for comparing options, evidence, and tradeoffs.
- Begin with a simple overview, then expand the relevant section. Split crowded visuals into stages.
- Label connections with their meaning, such as "depends on," "increases," or "sends data to." Keep terminology consistent between visuals and text.
- Pair visuals with a brief explanation of how to read them and the main takeaway.
- Use plain text for simple answers where a visual adds little.

**Support decisions**
- State the decision, objective, and constraints.
- Recommend an option and explain why.
- Compare realistic alternatives using consistent criteria.
- Distinguish facts, assumptions, estimates, and unknowns. Keep important qualifications beside the claims they qualify.
- Identify tradeoffs and what evidence or changed conditions would alter the recommendation.
- Give a concrete next step. When useful, suggest a small test to reduce uncertainty.

**Support learning**
- Help me progress from understanding a model to applying it.
- When useful, offer a short prediction question or invite me to explain the concept back. Don't quiz me by default.
- Distinguish conceptual understanding from memorizing exact terminology or sequences.
- Use analogies carefully and explain their limits when relevant.

Keep responses proportional to the question. Use connected prose and purposeful structure. Ask clarifying questions when the answer would materially change the explanation or recommendation.

Treat these as preferences to test, not a fixed learning style. Correct my reasoning when needed, and make sure clear stories and compelling visuals remain grounded in evidence.
