# Rocky: Build Plan v2

Nov 11, 2026 · @Arav Tyagi

This is the brief for Claude Code working in the `rocky` repo. Arav owns the hardware and is the "you" wherever this doc describes someone speaking to the robot or sitting at the desk. Start with the last section, "Start here".

## What we're building

Rocky is an SO-101 arm with a camera that does what you say and, when left alone, teaches itself skills on objects it has not seen before. Two loops share one skill library.

- **Command loop (seconds).** You speak. Gemini Robotics ER 2 hears you, sees the table, and calls a skill that already exists. The arm moves.
- **Curiosity loop (minutes to hours).** The camera sees an unfamiliar object. Gemini names it and proposes an interaction. The scene is rebuilt in MuJoCo from templates, RL trains a policy, Gemini reviews the failures and rewrites the reward, and the working skill is saved and tried on the real arm.

Done by Dec 10 means two things:

1. **EC518 result.** A controlled comparison of manual, one-shot Gemini, and iterative Gemini rewards on a push task, with seeds and held-out tests.
2. **Live demo.** A spoken command runs on the real arm, and one new object goes camera to sim to trained push to real arm with you only watching.

## Architecture

Gemini decides what to do, Claude Code builds and debugs, and neither one sends raw motor commands. Both call the same small tool layer, and only skills that pass the safety shim reach the arm.

&#91;embedded content: Rocky architecture · 8 parts\]

The sim lab never touches the arm. It only adds skills to the library, and a new skill reaches hardware the same way every other skill does.

| Part | What it does | Built on |
| --- | --- | --- |
| Robot I/O | Reads joint positions, sends joint targets, handles calibration | LeRobot SO-101 follower driver |
| Safety shim | Clamps every target to joint limits, a workspace box, and a speed cap; one stop call cuts torque | Our code, about 100 lines, tested first |
| Table calibration | Maps camera pixels to table coordinates in the robot's frame | Printed ArUco markers and an OpenCV homography |
| Perception | Names objects and returns a point for each; points arrive as `[y, x]` on a 0 to 1000 scale and are converted to table coordinates | `gemini-robotics-er-2-preview` ([docs](https://ai.google.dev/gemini-api/docs/robotics-overview)) |
| Fast tracking | Follows an object between Gemini calls so a policy gets a pose every control step | OpenCV tracker seeded by Gemini's point |
| Voice and dispatch | Streams microphone audio and camera frames; Gemini answers with function calls into the tool layer. The model returns text, so spoken replies need a text-to-speech step | `gemini-robotics-er-2-streaming-preview` over the Live API |
| Skill library | Named skills with one signature. Scripted: reach, touch, push, pick, place, wave, look at. Learned: RL policies from the sim lab and imitation policies trained on leader-arm demos | Inverse kinematics on the MuJoCo model; Stable-Baselines3 policies; LeRobot imitation training |
| Scene builder | Turns a scene spec (object type, size, position, target, interaction) into a MuJoCo scene from box, cylinder, and sphere templates | MuJoCo with the SO-101 model |
| Trainer | Trains state-based SAC policies with randomized size, mass, and friction, on the M5 MacBook Pro's CPU | Stable-Baselines3 |
| Reward loop | Gemini writes a reward, the trainer runs it, Gemini reads the curves and failure clips and revises | Gemini API plus a sandbox that validates reward code before training |
| Object memory | Remembers which objects Rocky has seen and which skills worked on them; anything not in it is "new" | A JSON file |

Policies take state (joint angles, object pose, goal), not camera pixels. A [hackathon team's](https://trunc8.github.io/projects/hil-serl-lerobot) direct sim-to-real transfer of a vision policy on this arm failed on visual differences, and state inputs sidestep that gap.

## How we work

Claude Code runs on the computer the arm is plugged into and does all the programming. This project chat stays the place for planning, research, and keeping this plan current.

| Who | Job |
| --- | --- |
| You | Hardware, demonstrations with the leader arm, judgement calls, a hand near the power switch |
| Claude Code (Fable) | Writes and tests all code, runs the sim lab, drives the arm through the tool layer |
| Gemini Robotics ER 2 | Runtime brain only: perception, voice, task proposals, reward revision |

**Connecting Claude to the robot.** The tool layer ships as a `rocky` command-line tool and an MCP server. Claude Code then has the same calls Gemini has:

- `look()` returns the current camera frame.
- `locate(name)` returns an object's table coordinates.
- `joints()` returns the arm's joint positions.
- `run_skill(name, args)` runs a skill through the safety shim, in sim or on the arm.
- `train_skill(spec)` starts a sim-lab training job and returns its metrics.
- `stop()` cuts torque.

That lets Claude Code close its own loop: write a skill, run it in sim, run it on the arm, look at the camera, and fix what went wrong.

**Rules that go in the repo's `CLAUDE.md`:**

1. Sim first. Every new motion runs in the MuJoCo viewer before it runs on hardware.
2. No motor writes outside the safety shim. The shim and its tests are the first code written.
3. Real-arm runs happen only while you are at the desk.
4. Generated reward code runs in the sandbox and in sim. It never runs against the arm.
5. Every Gemini call is logged with its prompt, image, and reply, so experiments can be replayed.
6. The Gemini key lives in `.env` and is a restricted key. Google's docs say unrestricted keys get a 403.

**Repo layout:**

```
rocky/
  CLAUDE.md          rules above, plus this plan's link
  rocky/io/          LeRobot driver wrapper, safety shim
  rocky/perception/  table calibration, Gemini pointing, tracker
  rocky/skills/      scripted skills, policy loader, registry
  rocky/sim/         scene builder, Gymnasium envs, randomization
  rocky/learn/       SAC training, reward loop, sandbox, eval
  rocky/brain/       voice session, function declarations, curiosity
  rocky/tools/       CLI and MCP server
  experiments/       configs, seeds, results for EC518
  data/              calibration, demos, Gemini logs
```

## Phases and dates

The arm is connected only in some phases. When it is not, all work is sim-only and nothing may assume hardware. The EC518 report is due Dec 10.

| Phase | Dates | Arm connected | Research track (sim, graded) | Robot track (real arm) | Exit test |
| --- | --- | --- | --- | --- | --- |
| 0. Arm alive | Nov 11 to 12 | Being assembled | Push environment, manual reward, SAC training script. Measure SAC steps per second on the M5. A baseline trains overnight Thursday | Safety shim and tool layer v0 with a sim backend; real backend once the arms are calibrated | Leader moves follower; `look()` and `joints()` work; a baseline run is training |
| 1. Eyes, hands, data | Nov 15 to 17 | Yes | Evaluation harness with held-out configs; baseline confirmed | Table calibration, Gemini pointing to table coordinates, scripted reach, touch, and push. Recording tools for the data pack: leader push demos, servo step responses, object photos from all three cameras | A typed "touch the red block" works on the arm; the data pack is saved; the baseline learns to push in sim |
| 2. Reward loop | Nov 18 to 24 | No | One-shot and iterative Gemini rewards, sandbox validation. Long runs go overnight, with a short daily review | None | One full revise-and-retrain cycle completes unattended |
| 3. Experiment runs | Nov 25 to 30 | No | All conditions and seeds run overnight; first plots | None | Results files exist for every condition and seed |
| 4. Voice and sim-to-real | Dec 1 to 5 | Yes | Rerun anything that failed; final plots; report draft | Live voice dispatch, camera-to-scene-spec, the sim-trained push on hardware with the tracker, an imitation policy from the demos | A spoken command runs on the arm; the sim-trained push is tried on hardware |
| 5. Curiosity and report | Dec 6 to 10 | Yes | Pipeline measurements, final report | Curiosity mode v0: new object, proposed task, sim, training, real attempt | Demo video recorded by Dec 8; report submitted Dec 10 |

If time runs short, cut in this order: curiosity mode, then pick-and-place, then the visual-feedback comparison. The three-way reward comparison on push is the one thing that cannot be cut.

The data recorded in Phase 1 is what keeps the middle weeks productive. Step responses tune the simulated servos, object photos let perception be developed offline, and the leader demos train an imitation policy that can stand in for the demo if the sim-trained push does not transfer.

## EC518 experiment

The experiment asks whether Gemini revising a reward after seeing training results beats a reward it writes once, on the same RL budget. The task is pushing a block to a target in sim, with pick-and-place as a stretch.

| Condition | Reward comes from | Tests |
| --- | --- | --- |
| A. Manual | A hand-written distance and success reward | Baseline |
| B. One-shot | Gemini, written once from the task description | Baseline for H1 |
| C. Iterative, numbers | Gemini, revised after reading learning curves and success rates | H1: C beats B |
| D. Iterative, numbers and video | Same as C, plus short clips of failed rollouts | H2: D beats C |

**Held fixed across conditions:** SAC with the same hyperparameters, the same step budget per run, 5 seeds each, and the same 50 held-out start and goal positions. Training runs on the M5 MacBook Pro's CPU with no NVIDIA GPU, so runs go overnight. These counts are proposals; adjust them once Phase 0 measures steps per second.

**Success is measured apart from the reward.** A fixed check (block within a set distance of the target at episode end) scores every condition, so a reward that games itself cannot look good.

**Iteration budget.** Conditions C and D get 4 revisions. Each revision is judged on one short run, then the final reward is retrained on all 5 seeds at full budget. The steps spent on revisions are reported as a cost of the method.

**Reported for each condition:** final success rate, steps to reach the success threshold, spread across seeds, number of reward attempts that failed validation, human fixes needed, and Gemini plus compute cost.

**Pipeline measurement (secondary question).** For a small set of rigid objects and spoken instructions, count how many produce a valid scene spec, how many run in sim, and how many end in a policy that passes the success check.

The leader arm adds one optional comparison for the discussion section: an imitation policy trained on real demos against the sim-trained RL policy, both run on the real arm.

## Safety rails

No model, Gemini or Claude, sends a raw motor command. Everything below is built in Phase 0, before any autonomous motion.

- **Safety shim.** Every joint target is clamped to joint limits, a workspace box above the table, and a speed cap. The cap starts low and is raised only after a skill has run cleanly.
- **Stop.** One `stop()` call cuts torque, a keyboard key is bound to it, and the power supply switch stays within your reach.
- **Bounded skills only.** Gemini can call named skills with checked arguments. It cannot name joints or positions outside the workspace box.
- **Sim before hardware.** A skill reaches the arm only after it passes its success check in sim.
- **Sandboxed reward code.** Generated reward functions are checked for syntax, runtime errors, and value ranges, and they only ever run in sim.
- **Fixed base.** The arm is clamped to the desk and its footprint is marked with tape, so calibration survives a bump.
- **Camera privacy.** The overhead camera points at the table only, but the front camera can see people. Google's docs ask that identifiable people stay out of view unless they have been told and have agreed, so anyone who shares the room should know frames go to Gemini.

## Risks and constraints

The biggest risk is that a push policy trained in sim does not transfer to the real arm in the two weeks left for it.

| Risk | Fallback |
| --- | --- |
| Sim-trained push fails on hardware | The EC518 result stands on sim alone; the live demo uses scripted skills and the imitation policy from leader demos |
| Gemini's object positions are too coarse | ArUco tags on the test objects for exact poses; Gemini still names the objects and proposes tasks |
| Generated rewards crash or get gamed | Sandbox validation, an independent success check, and a cap on revisions |
| ER 2 is a preview model and may change or rate-limit | Pin the model ID, log and cache every call, keep prompts in the repo |
| [so10](https://github.com/johnsutor/so101-nexus)[ Just chosen](https://github.com/johnsutor/so101-nexus)[1-nexus](https://github.com/johnsutor/so101-nexus) is beta and its README centers on behavior cloning plus PPO | Try it in Phase 0; otherwise write our own Gymnasium push environment on the official SO-101 MuJoCo model |
| The schedule slips | Cut order is fixed in the phases section |

Fixed constraints:

- Training runs on an M5 MacBook Pro. There is no NVIDIA GPU, so policies stay state-based and long runs go overnight.
- No sim code exists yet. Everything starts from zero.
- Three cameras: overhead for the table, wrist for grasping and leader demos, front for the room.
- Both a follower and a leader arm are available.
- The EC518 deadline is Dec 10.

## Start here: work that needs no hardware

The arms are not assembled yet, so the first tasks all run in simulation. Use Python 3.12 with uv. Do these in order, commit after each, and stop and report if a step is blocked.

1. **Scaffold the repo** with the layout above and write `CLAUDE.md` with the rules from "How we work".
2. **Get the SO-101 MuJoCo model** from the TheRobotStudio/SO-ARM100 repo (Simulation/SO101). Load it, step it, and render one frame. Also try the so101-nexus package and report whether it runs on this Mac and suits a state-based push task. If not, write our own environment.
3. **Safety shim** in `rocky/io/safety.py`: clamp joint targets to the model's joint limits, reject end-effector targets outside a configurable workspace box, cap per-step joint speed, and a `stop()` that zeroes commands. Full pytest coverage, no hardware imports.
4. **`RockyPush-v0` Gymnasium environment** in `rocky/sim`: a block on a table and a target position. Observations are joint positions, joint velocities, block pose, and target. Actions are joint deltas passed through the safety shim. Randomize block size, mass, friction, and start and target positions. Include a hand-written reward and a separate success check (block within 2 cm of the target at episode end) that never reads the reward.
5. **SAC training script** with Stable-Baselines3: config file, seed argument, success rate logged over time, policy saved. Print measured steps per second first.
6. **Evaluation harness**: 50 fixed held-out start and target configurations in `experiments/heldout.json`, and a script that scores any saved policy on them with the success check.
7. **Start one baseline run** in the background and report steps per second, expected wall time, and the log location.
8. **Tool layer** (`look`, `joints`, `run_skill`, `stop`) with a sim backend and a stubbed real backend, exposed as a CLI.
9. **Scripted skills in sim**: reach, touch, and push using inverse kinematics on the MuJoCo model.

The 2 cm threshold, 50 configurations, and 5 seeds are proposals. Flag it if the measured training speed makes them unrealistic.

## Sources

- [Gemini Robotics ER docs](https://ai.google.dev/gemini-api/docs/robotics-overview): model IDs, capabilities, point format, key and privacy notes. ER 1.6 was deprecated on Aug 31, 2026.
- [so101-nexus](https://github.com/johnsutor/so101-nexus): MuJoCo environments for the SO-101, beta.
- [HIL-SERL on the SO-101](https://trunc8.github.io/projects/hil-serl-lerobot): a hackathon write-up; only its search summary was read.
- Rocky project.pdf and Rocky EC518 Project 1.pdf in this project: the original proposals.
