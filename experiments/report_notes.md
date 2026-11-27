# EC518 report notes (bullets, not prose)

Written 2026-11-23 from the repo at commit 0f9ee41. Every number has its source file next to it.
"stats" = `experiments/results/push_rewards_stats/summary.json|md`.
"rescore" = `experiments/results/push_rewards_rescore/summary.json|md`.
"DERIVED" = computed for these notes from committed files; not yet in a committed results file (see Open items).
Report due Dec 10.

## 1. Question and claim

- Question: on a fixed RL budget, does a reward that Gemini revises after seeing training results beat a reward Gemini writes once? Hand-written reward as a baseline. (`Rocky Build Plan v2.md`, "EC518 experiment")
- Planned hypotheses: H1 = C (iterative, numbers) beats B (one-shot); H2 = D (numbers + video) beats C. (`Rocky Build Plan v2.md`)
- What the data supports (claim to make):
  - Gemini one-shot rewards beat the hand-written reward on the success check: 79.0% vs 66.8%, n=10 each, Welch p=0.003. (stats)
  - One revised reward (video loop, repeat 1, revision 4) scored highest: 87.0%, n=10. It beats the one-shot reward used in the experiment (oneshot_0, 79.0%, p=0.024) but not the best fresh one-shot sample (oneshot_3, 82.8%, p=0.456, seeds 0-4). (stats)
  - The iteration loop itself is not shown to help. Its pick was made by a noisy judge. The three other loop endpoints (revision 4s the judge discarded) are not distinguishable from oneshot_0 (p 0.315 to 0.543). (stats)
  - One-shot rewards vary from sample to sample: five samples range 70.8% to 82.8% on seeds 0-4; ANOVA F=2.80, p=0.054. (stats)
  - H1 not supported. H2 not tested cleanly: one D repeat beat B, the other did not.
- Weak spot to state plainly: the "revised beats one-shot" gap rests on one reward chosen by a judge that cannot separate rewards, and (DERIVED, section 5) disappears if tipped blocks are not counted as successes.

## 2. Task and environment

- Env `RockyPush-v0`, MuJoCo, vendored SO-101 model, registered with 100 steps per episode. (`rocky/sim/__init__.py`)
- Control step 0.05 s, so an episode is 5 s. (`rocky/sim/push_env.py`, `control_dt`)
- Task: push a block so its centre ends within 2 cm of a target. Gripper stays closed. (`rocky/sim/push_env.py`)
- Observation, 32 floats: joint positions (6), joint velocities (6), gripper tip position (3), block position (3), block quaternion (4), target xy (2), plus three relative vectors scaled by 10: gripper-to-block (3), block-to-target xy (2), block half-extents (3). (`rocky/sim/push_env.py` docstring)
  - Relative vectors were added because SAC could not reach the block without them. (`rocky/sim/push_env.py`; commit 2a84b53)
- Action, 5 floats in [-1, 1]: per-step deltas for the five arm joints, scaled to the speed cap (cap x dt per step), passed through the safety shim. (`rocky/sim/push_env.py`, `step`)
- Randomization each reset (`DEFAULT_RANDOMIZATION`, `rocky/sim/push_env.py`):
  - block half-extents 1.25 to 2.5 cm, each axis independent;
  - mass 20 to 150 g; friction 0.3 to 1.0; yaw uniform over a full turn;
  - block x 0.16 to 0.30 m, y -0.12 to 0.12 m; target x 0.14 to 0.32 m, y -0.14 to 0.14 m;
  - start-to-target distance 5 to 15 cm; arm start noise +/-0.05 rad per joint.
- Safety shim, the only write to the actuators, also in sim (`rocky/io/safety.py`; `push_env.py` line "the only write to the motors"):
  - rejects non-finite or wrongly shaped targets; clamps to joint limits;
  - caps per-step joint motion (speed cap) and how far the command may lead the measured position (0.35 rad);
  - keeps the gripper tip inside a workspace box, x 0.04 to 0.42 m, y -0.28 to 0.28 m, z 0.005 to 0.35 m (`WORKSPACE_LOW/HIGH`, `push_env.py`); motion that would leave it slides along the wall;
  - latching `stop()`.
- Speed cap in the EC518 experiment: 1.5 rad/s (env default `max_joint_speed=1.5`, `push_env.py`; `evidence/README.md` "1.5 rad/s speed cap").
  - The curiosity work uses the robot's start cap, 1.0 rad/s, with 150-step episodes (`rocky/io/backends.py` `START_SPEED_CAP`; `rocky/brain/curiosity.py` `EPISODE_STEPS`). Do not compare curiosity numbers with EC518 numbers directly.
- Success check: `push_success`, block centre within 2 cm of the target on the table plane, on the last step. Reads positions only, never the reward. (`rocky/sim/rewards.py`)
  - It ignores orientation: a block lying on its side within 2 cm counts. (rescore, "Tipping")

## 3. Method

### Conditions
- A manual: `experiments/rewards/manual.py`. Terms: -10 x block-to-target distance, -2 x distance from gripper to a point behind the block, +1 inside 2 cm.
- B one-shot: Gemini writes one reward from the task description. `experiments/results/push_rewards_3seed/B_oneshot/rewards/reward_0.py`.
  - Terms: reach behind block (exp), push shaping (exp of distance), step progress, +5 success bonus, small action penalty. (same file)
  - All B/C/D starting rewards are byte-identical (same md5) to the pilot's one-shot reward: the call was replayed from the Gemini log, not re-asked. (`pilot/B_oneshot/rewards/reward_0.py` and every `*/B_oneshot/rewards/reward_0.py`; `reward_0.meta.json` "replayed": true)
- C iterative, numbers: starts from B's reward; 4 revisions; after each, Gemini sees all earlier rewards with their training numbers. (`rocky/learn/experiment.py`, `reward_loop.py` `revision_prompt`)
- D iterative, numbers + video: as C, plus one MP4 of up to 3 failed episodes. (`reward_loop.py` `failure_clips`)
  - Video: front camera, 160x120, every 2nd control step, 10 fps, white flash between episodes. (`reward_loop.py`)
- Extra groups added later (firm-up): four fresh one-shot samples oneshot_1..4 (same prompt, new nonce) and the revision-4 rewards the judge discarded. (`rocky/learn/confirm.py` `write_oneshots`; `rocky/learn/stats.py` `GROUPS`)

### Reward interface
- Python source with `reward(state) -> float` and optional `components(state) -> dict`; reward must equal the sum of components. (`rocky/sim/rewards.py`; `reward_loop.py` TASK)
- `state` keys: joint_pos, joint_vel, ee_pos, block_pos, block_quat, block_size, target_pos, prev_block_pos, action. (`rocky/sim/rewards.py`)
- Prompt rules: import only math and numpy; no file/network access, classes, lambdas, while loops, global state; per-step reward within about +/-10. (`reward_loop.py` TASK)
- The prompt tells Gemini the success check is separate and fixed. (`reward_loop.py` TASK)

### Sandbox validation (`rocky/learn/sandbox.py`)
- Static: parses; defines `reward(state)`; imports only math/numpy; no dunder or private attribute access; banned names (open, eval, exec, getattr, ...); banned numpy file/process attributes; source under 20,000 characters.
- Dynamic, in a separate process with a 20 s timeout and a bare environment: runs on 300 sample states (random rollouts plus states with the block on or near the target); must return finite floats within +/-1000 per step, not modify `state`, and take under 2 ms per call.
- If rejected, the errors go back to Gemini; up to 3 attempts. (`reward_loop.py` `MAX_WRITE_ATTEMPTS`)
- Result: 0 validation failures in every condition and run; 0 human fixes. (`push_rewards*/summary.json`, `validation_failures`, `human_fixes`; all `reward_*.meta.json`; `push_rewards_resample/rewards/oneshot_*.meta.json`)

### Gemini model, prompting, logging, replay
- Reward job model: `gemini-3.8-flash`, same in every condition; API v1beta. Prices used: $0.75 in / $3.75 out per 1M tokens, read from Google docs on 2026-11-11. (`experiments/configs/gemini.yaml`)
- No temperature or thinking level set for reward calls (API defaults). (`reward_loop.py` `write_reward` passes no options)
- System prompt: "RL engineer... one fenced python block, then at most three sentences." (`reward_loop.py` SYSTEM)
- Every call logged with prompt, media, model ID, reply, tokens and cost under `data/gemini_logs/<date>/<time>_<job>_<key>/`; spend ledger `data/gemini_logs/ledger.jsonl`. (`rocky/brain/gemini.py`)
- Replay: key = sha256 of model, system, prompt, media, options and nonce. Replay mode answers from logs with no network call; repeat 2 uses nonce "r2/" so its revisions are new calls. (`rocky/brain/gemini.py`; `experiments/configs/experiment_3seed_r2.yaml`)
- Daily spend cap $5; 10-minute request timeout with retry on network errors. (`gemini.yaml`; commit b8a408e)

### Judging procedure (C and D)
- Each reward (the starting one and each revision) is judged on short 300k-step SAC runs. (`experiments/configs/experiment_3seed.yaml`)
- First full run (`push_rewards`): one judging run per reward, seed 1000 + revision index. The same reward scored "anywhere from 10% to 65%" by seed, so judging could not tell rewards apart. (`experiment_3seed.yaml` header comment; `push_rewards/*/iteration.json`)
- Rerun (`push_rewards_3seed`, `push_rewards_3seed_r2`): 3 judging runs per reward, seeds 1000, 1001, 1002. (`experiment_3seed.yaml`)
- Score = mean success over the judging runs on 20 fixed feedback setups (`make_configs(20, VALIDATION_SEED=9999)`), tie-break by mean final distance, ties go to the earlier reward. (`experiment.py` `judge`, `iterate`)
  - The feedback setups are the same 20 as the training validation set; disjoint from the held-out set. (`train.py` `ValidationCallback`; `tests/test_evaluate.py` `test_heldout_and_validation_sets_differ`)
- Gemini sees the run with the median success (numbers and, for D, video), plus all three success rates and a warning that differences smaller than the seed spread are noise. (`experiment.py` `judge`; example `push_rewards_3seed/D_iter_video/rewards/feedback_0.json`)
- Feedback numbers: validation learning curve, success, start/final distance, block travel, closest gripper-block gap, return, per-component stats. (`reward_loop.py` `feedback`, `format_feedback`)
- Winner retrained on all final seeds at full budget. (`experiment.py`)
- Judge decisions (`*/iteration.json`, success = mean over judging runs on 20 setups):

| Loop | rev0 (one-shot) | rev1 | rev2 | rev3 | rev4 | Chosen |
| --- | --- | --- | --- | --- | --- | --- |
| push_rewards C (1 run each) | 65% | 55% | 35% | 15% | 25% | rev0 |
| push_rewards D (1 run each) | 65% | 20% | 30% | 25% | 40% | rev0 |
| 3seed C (repeat 1) | 41.7% | 13.3% | 36.7% | 28.3% | 28.3% | rev0 |
| 3seed D (repeat 1) | 41.7% | 28.3% | 23.3% | 28.3% | 43.3% | rev4 |
| 3seed_r2 C (repeat 2) | 41.7% | 35.0% | 31.7% | 38.3% | 41.7% (lost tie on distance, 4.22 vs 3.49 cm) | rev0 |
| 3seed_r2 D (repeat 2) | 41.7% | 25.0% | 25.0% | 23.3% | 30.0% | rev0 |

- Video repeat 1 rev4 won by 1.7 points = 1 episode out of 60. Its three runs: 40%, 35%, 55%; the one-shot's: 65%, 40%, 20%. (`push_rewards_3seed/D_iter_video/iteration.json`)
- Revision steps spent per loop: 1.5M (single-run judging), 4.5M (3-run judging) = 5 rewards x 3 runs x 300k. (`push_rewards*/summary.json`, `revision_steps_spent`)
- Pilot (150k final, 75k judging, 2 revisions, seed 0): all conditions 8% held-out; both loops kept rev0. Led to 300k judging runs. (`experiments/results/pilot/summary.md`; commit 1b408b3)

### Training and scoring protocol
- SAC (Stable-Baselines3), same hyperparameters everywhere: lr 3e-4, buffer 1M, learning_starts 5000, batch 256, gamma 0.98, tau 0.005, train_freq 1, gradient_steps 1, MLP [256, 256], CPU, 1 torch thread. (`experiments/configs/push_manual.yaml`; `rocky/learn/train.py`)
- Final budget 1M steps per run. (`experiments/configs/experiment*.yaml`)
- Validation every 25k steps on 20 fixed setups (seed 9999), deterministic policy; logged to `progress.csv`. (`push_manual.yaml`; `train.py`)
- Scored policy = final `policy.zip`, not the best-validation checkpoint. (`experiment.py` `_policy`, `score`)
- Held-out set: 50 fixed setups, `experiments/heldout.json`, seed 5182026, threshold 0.02 m; fully pins block, target, size, mass, friction, yaw and arm start noise. Never used for training, validation or judging. (`experiments/heldout.json`; `rocky/learn/evaluate.py`)
- 200-setup rescore: `make_configs(200, 5182026)`; the first 50 equal `heldout.json`. Rescorer reproduced all 25 stored 50-setup scores exactly before writing. (rescore)
- "Steps to threshold" = first validation point at or above 50% on the 20 validation setups. (`experiment.yaml` `success_threshold: 0.5`)
- Identical runs (same reward source, settings, budget, seed) are copied, not retrained, because training is deterministic on one machine. (`experiment.py` `_reuse`)
- Reproducibility check: one-shot seed 0 retrained on 2026-11-23 at current code gives 78%, same as the original. (`experiments/results/push_rewards_repro/summary.md`)

### Seeds
- Final runs: seeds 0-4 (Mac); seeds 5-9 for manual and oneshot_0 and video_r1_rev4. (stats)
- Judging runs: 1000 + revision index (first run); 1000, 1001, 1002 (3-seed reruns). Never shared with final runs. (`experiment.py` `REVISION_SEED`)
- Where each group was trained (`experiments/scc/firmup_tasks.txt`, 40 lines; `push_rewards_confirm`; `stats.py` `GROUPS`):

| Group | Seeds | Machine |
| --- | --- | --- |
| manual | 0-4 | Mac (`push_rewards_3seed/A_manual`) |
| manual | 5-9 | SCC Linux (`push_rewards_firmup_manual`) |
| oneshot_0 | 0-4 | Mac (`push_rewards_3seed/B_oneshot`) |
| oneshot_0 | 5-9 | Mac (`push_rewards_confirm/oneshot`) |
| video_r1_rev4 | 0-4, 5-9 | Mac (`push_rewards_3seed/D_iter_video`, `push_rewards_confirm/video_rev4`) |
| oneshot_1..4, video_r2_rev4, numbers_r1_rev4, numbers_r2_rev4 | 0-4 | SCC Linux (`push_rewards_firmup_*`) |

### Statistics used (`rocky/learn/stats.py`, `rocky/learn/rescore.py`)
- Unit of analysis = one trained policy (seed). n = 5 or 10 per group.
- Spread: sample SD (n-1). Interval: 95% t interval on the mean.
- Comparisons: Welch two-sided t-test, unequal variances. Comparisons restricted to seeds 0-4 when one side has only those.
- One-shot resampling: one-way ANOVA over the five one-shot rewards on seeds 0-4.
- No correction for multiple comparisons (6 tests in stats, 4 in rescore).

## 4. Results

### 4a. 50 held-out setups, all 10 groups (stats)

| Group | Seeds (n) | Mean | Sample SD (pts) | 95% CI | Per seed |
| --- | --- | --- | --- | --- | --- |
| manual | 0-9 (10) | 66.8% | 6.8 | 61.9 to 71.7% | 72, 68, 58, 68, 72, 58, 80, 66, 62, 64 |
| oneshot_0 (used by experiment) | 0-9 (10) | 79.0% | 8.9 | 72.7 to 85.3% | 78, 80, 72, 70, 68, 96, 88, 84, 72, 82 |
| oneshot_1 | 0-4 (5) | 78.4% | 9.6 | 66.4 to 90.4% | 66, 86, 90, 74, 76 |
| oneshot_2 | 0-4 (5) | 70.8% | 4.1 | 65.7 to 75.9% | 68, 76, 66, 70, 74 |
| oneshot_3 | 0-4 (5) | 82.8% | 5.8 | 75.6 to 90.0% | 82, 92, 82, 82, 76 |
| oneshot_4 | 0-4 (5) | 72.8% | 6.4 | 64.8 to 80.8% | 64, 78, 68, 78, 76 |
| video_r1_rev4 (judge-selected) | 0-9 (10) | 87.0% | 4.5 | 83.7 to 90.3% | 94, 82, 80, 84, 88, 94, 86, 88, 86, 88 |
| video_r2_rev4 (discarded) | 0-4 (5) | 75.6% | 4.3 | 70.2 to 81.0% | 68, 78, 78, 76, 78 |
| numbers_r1_rev4 (discarded) | 0-4 (5) | 78.4% | 8.4 | 68.0 to 88.8% | 70, 72, 90, 84, 76 |
| numbers_r2_rev4 (discarded) | 0-4 (5) | 75.6% | 4.8 | 69.7 to 81.5% | 72, 78, 82, 76, 70 |

| Welch comparison (stats) | Seeds (n) | Diff (pts) | t | df | p |
| --- | --- | --- | --- | --- | --- |
| oneshot_0 vs manual | all (10, 10) | +12.2 | 3.45 | 16.9 | 0.003 |
| video_r1_rev4 vs oneshot_0 | all (10, 10) | +8.0 | 2.54 | 13.4 | 0.024 |
| video_r1_rev4 vs oneshot_3 | 0-4 (5, 5) | +2.8 | 0.78 | 8.0 | 0.456 |
| video_r2_rev4 vs oneshot_0 | 0-4 (5, 5) | +2.0 | 0.66 | 7.8 | 0.527 |
| numbers_r1_rev4 vs oneshot_0 | 0-4 (5, 5) | +4.8 | 1.09 | 6.6 | 0.315 |
| numbers_r2_rev4 vs oneshot_0 | 0-4 (5, 5) | +2.0 | 0.64 | 7.9 | 0.543 |

- One-shot rewards on seeds 0-4: oneshot_0 73.6%, oneshot_1 78.4%, oneshot_2 70.8%, oneshot_3 82.8%, oneshot_4 72.8%. Between-reward SD 4.9 pts; ANOVA F=2.80, p=0.054. video_r1_rev4 on the same seeds: 85.6%. (stats JSON `oneshot_resampling`)
- oneshot_0 seeds 0-4 mean 73.6% vs seeds 5-9 mean 84.4%: a large seed-block difference for one reward. (`push_rewards_3seed/summary.md`; `push_rewards_confirm/summary.md`)
- Note on multiple tests: with 6 tests, Bonferroni alpha = 0.0083. Only oneshot_0 vs manual (p=0.003) passes.

### 4b. Original condition table, 5 seeds, 50 setups (`push_rewards_3seed/summary.md`)

| Condition | Mean (pop. SD) | Steps to 50% validation (median) | Revision steps | Validation failures | Gemini cost |
| --- | --- | --- | --- | --- | --- |
| A manual | 68% +/- 5% | 325,000 (5/5) | 0 | 0 | $0.000 |
| B one-shot | 74% +/- 5% | 450,000 (5/5) | 0 | 0 | $0.000 (replayed; first call cost $0.0087) |
| C iterative, numbers | 74% +/- 5% (kept one-shot) | 450,000 (5/5) | 4,500,000 | 0 | $0.311 |
| D iterative, video | 86% +/- 5% (rev4) | 275,000 (5/5) | 4,500,000 | 0 | $0.350 |

- Repeat 2 (`push_rewards_3seed_r2/summary.md`): C and D both kept the one-shot reward, 74%; costs $0.369 and $0.333.
- First full run (`push_rewards/summary.md`): C and D both kept the one-shot reward with single-run judging; A 68%, B/C/D 74%.
- The SD in these summary.md tables is population SD (np.std, ddof 0) (`experiment.py` `run_condition`); the stats tables use sample SD. Use the stats tables in the report.

### 4c. 200 held-out setups, 25 Mac policies (rescore)
- Covers manual seeds 0-4, oneshot_0 seeds 0-9, video_r1_rev4 seeds 0-9 only. The 40 SCC policies are not in it yet (PENDING, below).

| Reward | n | Mean (200) | SD (pts) | 95% CI | Mean on first 50 | Mean final dist (cm) |
| --- | --- | --- | --- | --- | --- | --- |
| manual | 5 | 70.9% | 4.9 | 64.8 to 77.0% | 67.6% | 2.29 |
| oneshot (= oneshot_0) | 10 | 80.7% | 6.0 | 76.4 to 84.9% | 79.0% | 2.03 |
| video_rev4 (= video_r1_rev4) | 10 | 86.9% | 3.5 | 84.5 to 89.4% | 87.0% | 1.82 |

| Welch comparison (rescore) | Scores | Seeds (n) | Diff (pts) | t | df | p |
| --- | --- | --- | --- | --- | --- | --- |
| video_rev4 vs oneshot | 200 setups | all (10, 10) | +6.3 | 2.87 | 14.4 | 0.012 |
| video_rev4 vs oneshot | first 50 | all (10, 10) | +8.0 | 2.54 | 13.4 | 0.024 |
| oneshot vs manual | 200 setups | 0-4 (5, 5) | +7.0 | 2.43 | 7.8 | 0.042 |
| oneshot vs manual | first 50 | 0-4 (5, 5) | +6.0 | 1.74 | 7.9 | 0.121 |

- Per-policy shifts from 50 to 200 setups are large: video seed 0 94.0% -> 85.0%; oneshot seed 4 68.0% -> 79.0%; manual seed 2 58.0% -> 64.5%. (rescore, "Per policy")
### 4d. 200 held-out setups, all 10 groups, 65 policies (`experiments/results/push_rewards_rescore_firmup/combined.md|json`)
- Added 2026-11-23. The 40 SCC policies were scored on the SCC; the 25 Mac policies on the Mac. All 65 reproduce their stored 50-setup scores exactly.
- Use this table as the main results table.

| Group | n | Mean (200) | Sample SD (pts) | 95% CI | Mean on first 50 | Upright-only success (200), 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| manual | 10 | 71.0% | 5.6 | 67.0 to 75.1% | 66.8% | 63.8% (60.0 to 67.5) |
| oneshot_0 | 10 | 80.7% | 6.0 | 76.4 to 84.9% | 79.0% | 69.0% (66.3 to 71.8) |
| oneshot_1 | 5 | 79.9% | 2.9 | 76.3 to 83.5% | 78.4% | 69.3% (66.6 to 72.0) |
| oneshot_2 | 5 | 73.5% | 2.4 | 70.6 to 76.4% | 70.8% | 66.8% (65.2 to 68.4) |
| oneshot_3 | 5 | 81.0% | 2.6 | 77.7 to 84.3% | 82.8% | 67.9% (64.7 to 71.1) |
| oneshot_4 | 5 | 73.1% | 9.2 | 61.6 to 84.6% | 72.8% | 64.2% (55.3 to 73.1) |
| video_r1_rev4 (judge-selected) | 10 | 86.9% | 3.5 | 84.5 to 89.4% | 87.0% | 68.5% (65.5 to 71.4) |
| video_r2_rev4 (discarded) | 5 | 77.7% | 5.3 | 71.1 to 84.3% | 75.6% | 64.8% (62.5 to 67.1) |
| numbers_r1_rev4 (discarded) | 5 | 81.9% | 4.5 | 76.3 to 87.5% | 78.4% | 68.6% (67.5 to 69.7) |
| numbers_r2_rev4 (discarded) | 5 | 79.2% | 2.7 | 75.9 to 82.5% | 75.6% | 70.2% (65.9 to 74.5) |

- Upright-only column is DERIVED (success and not `ended_tipped`, from both `episodes.json` files); not yet in a committed results file.

| Welch comparison (combined) | Seeds | Diff on 200 (pts) | p on 200 | Diff, p on 50 |
| --- | --- | --- | --- | --- |
| oneshot_0 vs manual | all (10, 10) | +9.6 | 0.002 | +12.2, 0.003 |
| video_r1_rev4 vs oneshot_0 | all (10, 10) | +6.3 | 0.012 | +8.0, 0.024 |
| video_r1_rev4 vs oneshot_3 | 0-4 (5, 5) | +5.2 | 0.030 | +2.8, 0.456 |
| video_r2_rev4 vs oneshot_0 | 0-4 (5, 5) | -0.2 | 0.95 | +2.0, 0.527 |
| numbers_r1_rev4 vs oneshot_0 | 0-4 (5, 5) | +4.0 | 0.18 | +4.8, 0.315 |
| numbers_r2_rev4 vs oneshot_0 | 0-4 (5, 5) | +1.3 | 0.58 | +2.0, 0.543 |

- One-shot spread on seeds 0-4, 200 setups: between-reward SD 3.6 pts; ANOVA F=2.66, p=0.063.
- Changed versus 50 setups: video_r1_rev4 now beats the best fresh one-shot (oneshot_3) at p=0.030, n=5 per side. Suggestive, not settled; it would not survive a multiple-comparison correction. The discarded revisions are still not distinguishable from oneshot_0.
- Upright-only: every Gemini reward is between 64% and 70%; the as-scored differences between Gemini rewards come mostly from tipped blocks that land within 2 cm.
- CPU dependence: MuJoCo rollouts differ between CPU generations on the SCC. The same policy's 200-setup score moves by up to about 4 points between Broadwell and Cascade Lake nodes. Each policy's kept score is from the first scoring that reproduces its stored 50-setup score. With the other CPU's scores, video_r1_rev4 vs oneshot_3 is p=0.037. (`combined.md`, "Same policy, different CPU")

## 5. Failure analysis (rescore; 25 Mac policies, 200 setups each)

- Failure category rule: first match in order left_workspace, tipped, never_moved, overshot, near_miss, pushed_off_line, out_of_time, stalled_short. Definitions in rescore and `rocky/learn/rescore.py`.
  - tipped = at the end tilted more than 20 deg from start, or centre more than 5 mm from resting height.

| Category | manual (291 of 1000) | oneshot (387 of 2000) | video_rev4 (261 of 2000) | All (939) |
| --- | --- | --- | --- | --- |
| left_workspace | 5 (1.7%) | 10 (2.6%) | 23 (8.8%) | 38 (4.0%) |
| tipped | 162 (55.7%) | 197 (50.9%) | 140 (53.6%) | 499 (53.1%) |
| never_moved | 5 (1.7%) | 17 (4.4%) | 3 (1.1%) | 25 (2.7%) |
| overshot | 47 (16.2%) | 48 (12.4%) | 36 (13.8%) | 131 (14.0%) |
| near_miss | 37 (12.7%) | 40 (10.3%) | 21 (8.0%) | 98 (10.4%) |
| pushed_off_line | 14 (4.8%) | 27 (7.0%) | 18 (6.9%) | 59 (6.3%) |
| out_of_time | 6 (2.1%) | 21 (5.4%) | 18 (6.9%) | 45 (4.8%) |
| stalled_short | 15 (5.2%) | 27 (7.0%) | 2 (0.8%) | 44 (4.7%) |

- Tipping is the main failure for all three rewards, about half of failures. (rescore)
- The revised reward differs from the one-shot mostly in fewer stalled_short (2 vs 27) and never_moved (3 vs 17), but more left_workspace (23 vs 10). (rescore)
- Episodes ending tipped: manual 22.7%, oneshot 21.6%, video_rev4 25.8%. Failure rate when tipped vs upright: manual 71.8% vs 16.6%; oneshot 46.3% vs 11.9%; video_rev4 28.3% vs 7.7%. (rescore, "Tipping")
- Tipping starts early: median step 13 of 100, block 5.4 cm from target; 88.8% of tipped failures tipped while still outside the threshold. (rescore)
- Per setup, tip rate vs failure rate: Spearman rho +0.63, p=1.9e-23. 49 setups never tip; 40 tip for at least half the policies. (rescore)
- Slender blocks tip: slenderness (half height / smaller half width) above 1.25: tip rate 52.4%, failure rate 31.2%; at most 1: 4.7% and 12.1%. (rescore)
- Strongest setup predictors of failure: slenderness rho +0.38, mass rho -0.33 (light blocks fail more), half height +0.29. Friction is weak (rho +0.10, p=0.16). (rescore)
- Which setups fail: 32 of 200 never fail, 19 fail for at least half the policies (30.8% of all failures), none fail for all. Failure rate on original 50: 20.1%; on the new 150: 18.3%. (rescore)
- DERIVED, success counting only blocks that end upright (success and not `ended_tipped`), from `experiments/results/push_rewards_rescore/episodes.json` with `rocky.learn.rescore.ended_tipped`; same Welch test as stats:

| Reward | n | Success, 200 (as scored) | Upright success, 200 | SD (pts) | 95% CI | Upright success, first 50 |
| --- | --- | --- | --- | --- | --- | --- |
| manual | 5 | 70.9% | 64.5% | 5.2 | 58.0 to 71.0% | 61.6% |
| oneshot | 10 | 80.7% | 69.0% | 3.9 | 66.3 to 71.8% | 68.4% |
| video_rev4 | 10 | 86.9% | 68.4% | 4.2 | 65.5 to 71.4% | 67.4% |

  - video_rev4 vs oneshot, upright success: -0.6 pts, t=-0.33, df=17.9, p=0.743.
  - oneshot vs manual (seeds 0-4), upright success: +2.6 pts, t=0.98, df=6.2, p=0.364.
  - Cross-check against rescore "Tipping" table: tipped successes = tipped episodes minus tipped failures: manual 227-163=64, oneshot 432-200=232, video_rev4 516-146=370 of 2000 (18.5 pts of its 86.9%).
  - Plain reading: under the fixed check, the revised reward's gain over the one-shot comes from tipped blocks that land within 2 cm. Counting only upright finishes, the three rewards are not distinguishable. This is post hoc; the fixed check was defined in advance and stays the primary measure. Report both.

## 6. Follow-on: new objects, fine-tuning, tipping revision (curiosity loop, sim only)

- Loop: Gemini scene spec from a frame; object not covered by a skill is unfamiliar; build a push task with sizes within +/-25% of measured; try existing skills; else train SAC; gate at 60% on 200 held-out setups of the new task; register on pass. On failure, diagnose on 200 validation setups (never held-out) and revise the reward once for a named problem. (`rocky/brain/curiosity.py` docstring, `MIN_SUCCESS`, `HELDOUT_N`, `DIAGNOSIS_N`)
- Curiosity settings differ from EC518: 1.0 rad/s cap, 150-step episodes, box half sizes 1.5 to 2.5 cm; reward = video_r1_rev4 (`push_rewards_3seed/D_iter_video/rewards/reward_4.py`). (`experiments/results/curiosity/block.json`)
- Box skill (`push_block`): 86% on 200 held-out setups, 1M steps, seed 0; registered until Nov 27. (`curiosity/block.json`)
- Box skill replaced Nov 27: 96% on 200 held-out setups, 1.2M steps, seed 0, 8 simulation copies at update ratio 0.25, same reward. Seeds 1 and 2 of that setting: 94%, 93.5%. (`curiosity/parallel_envs.json`)
- Can (`blue_cylinder`, upright cylinder):
  - No rolling resistance: 2% on 50 at 1M; the tipped cylinder rolled off and SAC learned not to touch it. Fixed by rolling resistance (condim 6). (`curiosity/blue_cylinder_no_rolling_resistance.json`; commit c215364; `rocky/sim/scene.py`)
  - 1M steps from scratch: 48% on 50, below gate. (`curiosity/blue_cylinder_1M.json`)
  - 2M steps from scratch, seed 0: 64% on 50, registered under the old 50-setup gate. (`curiosity/blue_cylinder.json`)
  - Same policy on 200 setups: 56%. Seeds 1 and 2 (trained on SCC): 41% and 44% on 200 (54% and 56% on first 50). (`curiosity/blue_cylinder_seeds.json`)
  - Gate moved to 200 setups because of this 64% -> 56% drop. (`rocky/brain/curiosity.py` `HELDOUT_N` comment; commit 844d08b)
  - Box skill used on the can untrained: 59% on 200, 1 point under the gate; tips the can in about half the episodes. (`curiosity/blue_cylinder_finetune.json` `box_skill_zero_shot`; `evidence/README.md`)
- Fine-tuning from the box skill did not help:
  - Run 1 (SB3 random warm-up): 16.5% on 200 at 50k, 53% at 1M, best checkpoint 54.5%; final scored 48.5%. Below the untrained box skill (59%). (`curiosity/blue_cylinder_finetune.json`)
  - Run 2 (20k warm-up steps on the loaded policy's own actions): 25% at 50k, 45% at 400k (final 44.5%). Still below 59%. (`curiosity/blue_cylinder_finetune_v2.json`; `rocky/learn/train.py` `FINE_TUNE_WARMUP_STEPS`)
  - Weak evidence: one seed per fine-tune setting.
- Tipping revision 1 (one Gemini call, $0.0639): diagnosis on 200 validation setups of a failed can policy: 54% success; tipped = 49 of 92 failures; tilted in 35.5% of episodes; success 25% when tilted vs 70% upright; tilt starts a median 6 steps after first contact. (`curiosity/blue_cylinder_tipping_revision.json`)
  - The diagnosed policy was the 2M from-scratch seed-0 can policy (`runs/curiosity/push_blue_cylinder_seed0_2000000/policy.zip`); the JSON does not record this.
  - Revised reward: push low on the can, upright bonus 1.5 per step, push/progress/success gated by an upright factor. (`experiments/rewards/curiosity/push_blue_cylinder_rev1_tipping.py`, renamed from `push_blue_cylinder_tipping.py` in commit 0f9ee41)
  - Result: failed. From scratch, the arm learned to leave the can alone: 0% at 250k (never_moved 174 of 200); three from-scratch seeds stopped near 325k at 0% validation. Fine-tune from box skill, 400k: 21% on 200. (`curiosity/blue_cylinder_rev1_tipping_training.json`; commit 0f9ee41)
  - Cause given: the per-step upright payment made not touching the can the safe choice. (commit 0f9ee41 message)
- Revision 2 ("not_pushing" problem, $0.0654): written from the rev1 policy's 250k checkpoint diagnosis (0% success, never_moved 166 of 200). Removes the unconditional upright reward; keeps upright gating only on near-goal and success terms. (`curiosity/blue_cylinder_revision2.json`; `experiments/rewards/curiosity/push_blue_cylinder_rev2_not_pushing.py`)
- Can runs with revision 2 (all on the Mac, early stopping off, scored on 200 held-out setups):
  - From scratch, 2M steps, final policy: seed 0 67%, seed 1 61%, seed 2 52.5% (mean 60.2%). Same seeds with the earlier reward: 56%, 41%, 44% (mean 47%); every seed is higher, by 8.5 to 20 points. (`curiosity/blue_cylinder_rev2_scratch.json`; `curiosity/blue_cylinder_seeds.json`)
  - Can tilted past 20 degrees in 19%, 12.5%, 14.5% of episodes (seeds 0, 1, 2). Earlier reward, seed 0: 34%. Box skill untrained: 52%.
  - Failures by category (of 200), seeds 0 / 1 / 2: tipped 21 / 14 / 20; never_moved 14 / 27 / 26; stalled_short 16 / 11 / 18; near_miss 5 / 13 / 13; pushed_off_line 5 / 8 / 5; out_of_time 3 / 2 / 9; overshot 2 / 3 / 3; left_workspace 0 / 0 / 1.
  - Slow start: 3.5 to 6% at 250k and 11 to 15% at 500k; seed 0 passes 50% at 1.25M, seeds 1 and 2 at 1.75M. Still rising at 2M on all three seeds.
  - Caveat: the 2M checkpoint and the final policy differ by a few gradient steps and score 65.5 vs 67, 61 vs 61, 58 vs 52.5, so a single 200-setup score moves by up to about 5 points. Seeds 1 and 2 are within that distance of the gate.
  - Fine-tune from the box skill, 400k, seed 0: 41% (25.5% at 50k, rising); tilted 27.5%; failures tipped 38, never_moved 26, overshot 17, stalled_short 17, near_miss 8, pushed_off_line 8, out_of_time 4. Below the untrained box skill (59%). (`curiosity/blue_cylinder_rev2_finetune.json`)
  - Registered: yes. Seed 0 (the loop's default seed), final policy, 67% against the 60% gate; it replaces the earlier can policy in `data/skills/push_blue_cylinder` (56% on 200). Fine-tuned policy not registered. Videos: `evidence/videos/04_can_revised_reward/`.
  - Weak evidence for the fine-tune (one seed); three seeds for from-scratch, no confidence interval computed.

## 7. Threats to validity and caveats

- Cross-platform seeds. Manual seeds 5-9 were trained on the SCC (Linux); oneshot_0 seeds 5-9 on the Mac. The resampled one-shots and the discarded revisions were all trained on the SCC; oneshot_0 and video_r1_rev4 all on the Mac. Training is deterministic per machine (repro check 78% = 78%, `push_rewards_repro/summary.md`) but MuJoCo differs slightly between macOS and Linux (`rocky/learn/rescore.py` docstring; `tests/test_evaluate.py` held-out regeneration differs in the last bit). So a Linux run of seed k is effectively a different seed, not a replicate. Every comparison against oneshot_0 except video_r1_rev4 is Mac-vs-SCC.
  - Evidence gap: no push policy was trained on both machines with the same seed, so the size of the platform effect is not measured.
- Noisy judge. Revisions were chosen from 300k-step runs on 20 setups, 3 seeds. The same reward ranged 20% to 65% across judging seeds (`push_rewards_3seed/*/iteration.json`). The one revision kept (video repeat 1 rev4) won by 1 episode in 60.
- The earlier "iteration helps" claim (commit a0a6a02, D 86% vs B 74%) was about this judge's pick. Fully trained, the discarded rev4s are not distinguishable from oneshot_0 (p 0.315 to 0.543), and the kept one does not beat the best fresh one-shot (oneshot_3, p=0.456). (stats)
- Only revision 4 of the discarded loops was fully trained, not each loop's other revisions. (`experiments/scc/firmup_tasks.txt`)
- One-shot rewards vary by sample (70.8% to 82.8%, p=0.054). A single one-shot sample is a weak baseline. (stats)
- Selection after the fact: video_r1_rev4 was confirmed on fresh seeds 5-9 because it won. The confirm seeds are fresh, but the reward was picked from four loop endpoints.
- 50 setups is coarse: one episode is 2 points. Can skill 64% on 50 vs 56% on 200 (`curiosity/blue_cylinder.json`, `curiosity/blue_cylinder_seeds.json`). oneshot vs manual: p=0.121 on first 50 vs p=0.042 on 200, same 5 seeds (rescore).
- The success check counts a tipped block within 2 cm as a success (rescore "Tipping"). Under upright-only success the revised-vs-one-shot gap vanishes (DERIVED, section 5).
- Small n: 5 seeds for most groups; CIs are 10 to 24 points wide. (stats)
- No multiple-comparison correction.
- Seed-block effect: oneshot_0 averaged 73.6% on seeds 0-4 and 84.4% on seeds 5-9 (same reward, same machine). Comparisons across different seed sets are unsafe.
- Scored policy is the final one, not best-validation; final-step success is noisy for a policy that oscillates near the threshold (overshot = 14% of failures, rescore).
- All results are in simulation. No real-arm runs for the EC518 experiment. (`Rocky Build Plan v2.md` risks table; CLAUDE.md)
- One task, one LLM (gemini-3.8-flash), default sampling settings.
- The one-shot prompt describes the task, the state keys and the fixed success check in detail; Gemini rewards may benefit from that description more than the manual reward did from its author.

## 8. Cost and compute

- Gemini spend, reward job, from `data/gemini_logs/ledger.jsonl` (cross-checked against `iteration.json` `gemini_cost_usd`):

| Experiment | Calls | Cost |
| --- | --- | --- |
| pilot (one-shot + 2x2 revisions) | 5 | $0.210 |
| push_rewards (C $0.301, D $0.204) | 8 | $0.506 |
| push_rewards_3seed (C $0.311, D $0.350) | 8 | $0.660 |
| push_rewards_3seed_r2 (C $0.369, D $0.333) | 8 | $0.703 |
| push_rewards_resample (oneshot_1..4) | 4 | $0.034 |
| curiosity tipping rev1 + rev2 | 2 | $0.129 |

- One-shot call: about $0.007 to $0.010 each (`push_rewards_resample/rewards/oneshot_*.meta.json`; pilot $0.0087). Revision calls: $0.041 to $0.118 each (`*/rewards/reward_[1-4].meta.json`).
- Ledger total, all jobs (also perception and dispatch): $2.37, 76 calls. (`data/gemini_logs/ledger.jsonl`)
- RL compute is far larger than Gemini cost: each loop spends 4.5M judging steps = 4.5 full-budget runs before its final runs. (`push_rewards_3seed/summary.json`)
- Wall time, Mac (M5 MacBook Pro CPU, 5 runs in parallel, 1 thread each): 1M-step final run 1.0 to 1.5 h; measured 384 SAC steps/s single run. (`curve[-1].wall_s` in `push_rewards*/**/seed*.json`; `runs/logs/manual_seed0.log`)
- DERIVED sum of training-process hours on the Mac (from `runs/**/progress.csv`, excluding copied runs): push_rewards 23.5 h final + 3.0 h judging; 3seed 14.5 h + 8.5 h; 3seed_r2 6.8 h judging; confirm 10.3 h; repro 0.7 h. Runs overlapped 5 at a time, so elapsed time was lower. `runs/` is not committed; recheck if cited.
- SCC (BU Shared Computing Cluster): 40-task array job, one core each, 1M steps; 3.5 to 7.1 h per run, 200.5 process-hours total. (`experiments/scc/firmup.sh`, `run.sh`; `curve[-1].wall_s` in `push_rewards_firmup_*/*/seed*.json`)
  - Six runs landed on slow nodes and were resubmitted. (commit 492c28b)
  - Offscreen rendering on SCC via EGL. (commit 8e9855d; `experiments/scc/run.sh`)

## 9. Figures: what exists, what is needed

Exist (`rocky/learn/plots.py`; reads committed result files):
- `experiments/results/push_rewards/plots/{learning_curves,heldout,judging}.{png,pdf}`: first run, single-run judging.
- `experiments/results/push_rewards_3seed/plots/{learning_curves,heldout,judging}.{png,pdf}`: 5 seeds per condition on 50 setups (D 86%); judging dot plot with 3 seeds per reward. Good for the method section.
- `experiments/results/push_rewards_3seed_r2/plots/{heldout,judging}.{png,pdf}`: repeat 2.
- `experiments/results/perception_sim/scene_spec_truth_vs_rebuilt.png`: perception, not EC518.
- `evidence/videos/` (index `evidence/README.md`): success-only clips for manual, one-shot, video-revised (EC518) and box/can skills. Stills could go in the report.

Needed:
- [ ] Held-out dot plot for all 10 stats groups (per-seed dots, mean, 95% CI), marking Mac vs SCC seeds. Not produced by `plots.py` (it reads one experiment folder).
- [x] All 10 groups on 200 setups, per-seed dots and mean (also shows the one-shot sampling spread beside video_r1_rev4): `experiments/results/push_rewards_rescore_firmup/plots/rescore_rewards.{png,pdf}`. No CI bars and no Mac/SCC marking.
- [x] Failure categories stacked bar per reward: `.../plots/rescore_failures.{png,pdf}` (tipped, overshot, near miss, other; failed episodes per 100).
- [x] Success as scored vs upright-only success per reward: `.../plots/rescore_upright.{png,pdf}`.
- Made by `uv run python -m rocky.learn.plots --rescore experiments/results/push_rewards_rescore_firmup/combined.json`.
- [ ] Tip rate and failure rate vs slenderness (rescore table).
- [ ] Learning curves for 10 seeds (existing figure uses 5).
- [ ] Optional: can results bar (box skill untrained, from scratch 3 seeds, fine-tune x2, tipping rev1, rev2). Data now complete: `curiosity/blue_cylinder_rev2_scratch.json`, `curiosity/blue_cylinder_rev2_finetune.json`.

## 10. Open items before submission

- [x] Firm-up rescore on 200 setups: done, section 4d. Failure-category tables in section 5 still cover the 25 Mac policies only; the 10-group version is in `push_rewards_rescore_firmup/combined.md`.
- [x] Can runs with revision-2 reward: done, section 6 (67 / 61 / 52.5% from scratch; seed 0 registered).
- [x] Upright-only success is now code: `success_upright_200` per policy, an "Upright finishes only" column and `success_upright_200` Welch rows in `rocky/learn/rescore.py`; all three summaries regenerated from cached episodes. On all 10 seeds: oneshot_0 vs manual +5.3 pts (p=0.021); video_r1_rev4 vs oneshot_0 -0.6 (p=0.743); video_r1_rev4 vs oneshot_3 +0.6 (p=0.793); discarded revisions vs oneshot_0 p=0.16 to 0.32. (`push_rewards_rescore_firmup/combined.md`)
- [ ] Decide the headline measure: fixed check (pre-registered) as primary; upright-only as secondary.
- [ ] Decide how to present the platform caveat: e.g. report manual seeds 0-4 only (all Mac) alongside 0-9.
- [ ] Rerun `experiments/scc/firmup_summary.sh` or ignore: each `push_rewards_firmup_*/summary.md|json` holds only one seed (see inconsistencies).
- [x] Three of the new figures in section 9 are made (10-group dots, failure categories, upright-only). Still open there: 50-setup 10-group plot, slenderness, 10-seed learning curves, can bar.
- [ ] Optional, if time: one push seed trained on both Mac and SCC to measure the platform effect.
- [ ] Quote the prompt text in an appendix (`rocky/learn/reward_loop.py` TASK, `revision_prompt`) and the three reward files (manual, oneshot_0, video_r1_rev4).

## 11. Inconsistencies found in the sources

- `push_rewards_firmup_*/summary.md|json` each list one seed only (e.g. `push_rewards_firmup_oneshot_3/summary.md` shows 76%, seed 4; the five seeds average 82.8%). Each SCC array task overwrote the summary. Use the per-seed files or stats.
- SCC firm-up runs took up to 7.1 h of training wall time (`push_rewards_firmup_oneshot_4/oneshot_4/seed1.json`), more than the `h_rt=06:00:00` in `experiments/scc/firmup.sh`. Likely the resubmitted runs used a longer limit (commit 492c28b); not recorded.
- B one-shot Gemini cost shows $0.000 in every summary because the call was replayed from the pilot log; the real call cost $0.0087 (`push_rewards_3seed/B_oneshot/rewards/reward_0.meta.json`).
- Rescore category "tipped" counts (162/197/140) are below "failures tipped" in the Tipping table (163/200/146) because left_workspace is checked first. Not an error; say so if both are shown.
- `curiosity/blue_cylinder.json` shows the can skill registered at 64% (n=50); `evidence/README.md` says 56% on 200, "not registered". The gate changed to 200 setups after the first file.
- Mean on first 50 for manual is 67.6% in rescore (seeds 0-4) vs 66.8% in stats (seeds 0-9). Different seed sets, both correct.
