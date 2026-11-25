# Push policies rescored on 200 held-out setups

Setups from `make_configs(200, HELDOUT_SEED=5182026)`; the first 50 are `experiments/heldout.json`. Success is the fixed check: block centre within 2 cm of the target at the last step.
Reproduction of the stored 50-setup scores: 65/65 policies match exactly.
All ten rewards of `rocky.learn.stats` on the same 200 setups: the 65 policies of `experiments/results/push_rewards_rescore` (scored on this laptop) and `experiments/results/push_rewards_rescore_firmup` (scored on the SCC), under the group names of `rocky.learn.stats`. The Welch tests are those of `rocky.learn.stats`; `success_first50` rows reproduce its 50-setup numbers.

## Per policy

| Group | Run | Seed | Stored 50 | First 50 | New 150 | All 200 | Mean final distance (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| manual | push_rewards_3seed/A_manual | 0 | 72.0% | 72.0% | 68.7% | 69.5% | 2.35 |
| manual | push_rewards_3seed/A_manual | 1 | 68.0% | 68.0% | 70.7% | 70.0% | 2.28 |
| manual | push_rewards_3seed/A_manual | 2 | 58.0% | 58.0% | 66.7% | 64.5% | 2.61 |
| manual | push_rewards_3seed/A_manual | 3 | 68.0% | 68.0% | 74.0% | 72.5% | 2.33 |
| manual | push_rewards_3seed/A_manual | 4 | 72.0% | 72.0% | 80.0% | 78.0% | 1.86 |
| manual | push_rewards_firmup_manual/manual | 5 | 58.0% | 58.0% | 66.7% | 64.5% | 2.54 |
| manual | push_rewards_firmup_manual/manual | 6 | 80.0% | 80.0% | 82.7% | 82.0% | 1.64 |
| manual | push_rewards_firmup_manual/manual | 7 | 66.0% | 66.0% | 76.0% | 73.5% | 2.16 |
| manual | push_rewards_firmup_manual/manual | 8 | 62.0% | 62.0% | 70.7% | 68.5% | 2.22 |
| manual | push_rewards_firmup_manual/manual | 9 | 64.0% | 64.0% | 68.7% | 67.5% | 2.83 |
| oneshot_0 | push_rewards_3seed/B_oneshot | 0 | 78.0% | 78.0% | 85.3% | 83.5% | 1.82 |
| oneshot_0 | push_rewards_3seed/B_oneshot | 1 | 80.0% | 80.0% | 75.3% | 76.5% | 2.34 |
| oneshot_0 | push_rewards_3seed/B_oneshot | 2 | 72.0% | 72.0% | 72.0% | 72.0% | 2.63 |
| oneshot_0 | push_rewards_3seed/B_oneshot | 3 | 70.0% | 70.0% | 81.3% | 78.5% | 2.26 |
| oneshot_0 | push_rewards_3seed/B_oneshot | 4 | 68.0% | 68.0% | 82.7% | 79.0% | 2.32 |
| oneshot_0 | push_rewards_confirm/oneshot | 5 | 96.0% | 96.0% | 87.3% | 89.5% | 1.62 |
| oneshot_0 | push_rewards_confirm/oneshot | 6 | 88.0% | 88.0% | 88.7% | 88.5% | 1.41 |
| oneshot_0 | push_rewards_confirm/oneshot | 7 | 84.0% | 84.0% | 85.3% | 85.0% | 1.78 |
| oneshot_0 | push_rewards_confirm/oneshot | 8 | 72.0% | 72.0% | 73.3% | 73.0% | 2.38 |
| oneshot_0 | push_rewards_confirm/oneshot | 9 | 82.0% | 82.0% | 80.7% | 81.0% | 1.74 |
| oneshot_1 | push_rewards_firmup_oneshot_1/oneshot_1 | 0 | 66.0% | 66.0% | 82.0% | 78.0% | 2.21 |
| oneshot_1 | push_rewards_firmup_oneshot_1/oneshot_1 | 1 | 86.0% | 86.0% | 81.3% | 82.5% | 1.81 |
| oneshot_1 | push_rewards_firmup_oneshot_1/oneshot_1 | 2 | 90.0% | 90.0% | 81.3% | 83.5% | 2.03 |
| oneshot_1 | push_rewards_firmup_oneshot_1/oneshot_1 | 3 | 74.0% | 74.0% | 78.7% | 77.5% | 2.08 |
| oneshot_1 | push_rewards_firmup_oneshot_1/oneshot_1 | 4 | 76.0% | 76.0% | 78.7% | 78.0% | 2.29 |
| oneshot_2 | push_rewards_firmup_oneshot_2/oneshot_2 | 0 | 68.0% | 68.0% | 73.3% | 72.0% | 2.41 |
| oneshot_2 | push_rewards_firmup_oneshot_2/oneshot_2 | 1 | 76.0% | 76.0% | 70.0% | 71.5% | 2.14 |
| oneshot_2 | push_rewards_firmup_oneshot_2/oneshot_2 | 2 | 66.0% | 66.0% | 81.3% | 77.5% | 2.54 |
| oneshot_2 | push_rewards_firmup_oneshot_2/oneshot_2 | 3 | 70.0% | 70.0% | 74.0% | 73.0% | 2.78 |
| oneshot_2 | push_rewards_firmup_oneshot_2/oneshot_2 | 4 | 74.0% | 74.0% | 73.3% | 73.5% | 2.88 |
| oneshot_3 | push_rewards_firmup_oneshot_3/oneshot_3 | 0 | 82.0% | 82.0% | 82.0% | 82.0% | 2.03 |
| oneshot_3 | push_rewards_firmup_oneshot_3/oneshot_3 | 1 | 92.0% | 92.0% | 82.0% | 84.5% | 2.19 |
| oneshot_3 | push_rewards_firmup_oneshot_3/oneshot_3 | 2 | 82.0% | 82.0% | 81.3% | 81.5% | 2.02 |
| oneshot_3 | push_rewards_firmup_oneshot_3/oneshot_3 | 3 | 82.0% | 82.0% | 78.7% | 79.5% | 2.10 |
| oneshot_3 | push_rewards_firmup_oneshot_3/oneshot_3 | 4 | 76.0% | 76.0% | 78.0% | 77.5% | 2.53 |
| oneshot_4 | push_rewards_firmup_oneshot_4/oneshot_4 | 0 | 64.0% | 64.0% | 56.0% | 58.0% | 3.81 |
| oneshot_4 | push_rewards_firmup_oneshot_4/oneshot_4 | 1 | 78.0% | 78.0% | 78.0% | 78.0% | 2.47 |
| oneshot_4 | push_rewards_firmup_oneshot_4/oneshot_4 | 2 | 68.0% | 68.0% | 84.0% | 80.0% | 2.39 |
| oneshot_4 | push_rewards_firmup_oneshot_4/oneshot_4 | 3 | 78.0% | 78.0% | 79.3% | 79.0% | 2.08 |
| oneshot_4 | push_rewards_firmup_oneshot_4/oneshot_4 | 4 | 76.0% | 76.0% | 68.7% | 70.5% | 2.62 |
| video_r1_rev4 | push_rewards_3seed/D_iter_video | 0 | 94.0% | 94.0% | 82.0% | 85.0% | 1.98 |
| video_r1_rev4 | push_rewards_3seed/D_iter_video | 1 | 82.0% | 82.0% | 89.3% | 87.5% | 1.73 |
| video_r1_rev4 | push_rewards_3seed/D_iter_video | 2 | 80.0% | 80.0% | 86.0% | 84.5% | 1.94 |
| video_r1_rev4 | push_rewards_3seed/D_iter_video | 3 | 84.0% | 84.0% | 82.0% | 82.5% | 1.96 |
| video_r1_rev4 | push_rewards_3seed/D_iter_video | 4 | 88.0% | 88.0% | 92.7% | 91.5% | 1.47 |
| video_r1_rev4 | push_rewards_confirm/video_rev4 | 5 | 94.0% | 94.0% | 90.0% | 91.0% | 1.46 |
| video_r1_rev4 | push_rewards_confirm/video_rev4 | 6 | 86.0% | 86.0% | 90.0% | 89.0% | 1.92 |
| video_r1_rev4 | push_rewards_confirm/video_rev4 | 7 | 88.0% | 88.0% | 92.0% | 91.0% | 1.55 |
| video_r1_rev4 | push_rewards_confirm/video_rev4 | 8 | 86.0% | 86.0% | 84.0% | 84.5% | 2.15 |
| video_r1_rev4 | push_rewards_confirm/video_rev4 | 9 | 88.0% | 88.0% | 81.3% | 83.0% | 2.01 |
| video_r2_rev4 | push_rewards_firmup_video_r2_rev4/video_r2_rev4 | 0 | 68.0% | 68.0% | 76.0% | 74.0% | 2.33 |
| video_r2_rev4 | push_rewards_firmup_video_r2_rev4/video_r2_rev4 | 1 | 78.0% | 78.0% | 81.3% | 80.5% | 1.72 |
| video_r2_rev4 | push_rewards_firmup_video_r2_rev4/video_r2_rev4 | 2 | 78.0% | 78.0% | 88.0% | 85.5% | 2.00 |
| video_r2_rev4 | push_rewards_firmup_video_r2_rev4/video_r2_rev4 | 3 | 76.0% | 76.0% | 71.3% | 72.5% | 2.57 |
| video_r2_rev4 | push_rewards_firmup_video_r2_rev4/video_r2_rev4 | 4 | 78.0% | 78.0% | 75.3% | 76.0% | 2.51 |
| numbers_r1_rev4 | push_rewards_firmup_numbers_r1_rev4/numbers_r1_rev4 | 0 | 70.0% | 70.0% | 82.7% | 79.5% | 1.98 |
| numbers_r1_rev4 | push_rewards_firmup_numbers_r1_rev4/numbers_r1_rev4 | 1 | 72.0% | 72.0% | 78.7% | 77.0% | 2.32 |
| numbers_r1_rev4 | push_rewards_firmup_numbers_r1_rev4/numbers_r1_rev4 | 2 | 90.0% | 90.0% | 87.3% | 88.0% | 1.75 |
| numbers_r1_rev4 | push_rewards_firmup_numbers_r1_rev4/numbers_r1_rev4 | 3 | 84.0% | 84.0% | 85.3% | 85.0% | 1.74 |
| numbers_r1_rev4 | push_rewards_firmup_numbers_r1_rev4/numbers_r1_rev4 | 4 | 76.0% | 76.0% | 81.3% | 80.0% | 2.47 |
| numbers_r2_rev4 | push_rewards_firmup_numbers_r2_rev4/numbers_r2_rev4 | 0 | 72.0% | 72.0% | 82.7% | 80.0% | 1.94 |
| numbers_r2_rev4 | push_rewards_firmup_numbers_r2_rev4/numbers_r2_rev4 | 1 | 78.0% | 78.0% | 82.0% | 81.0% | 2.21 |
| numbers_r2_rev4 | push_rewards_firmup_numbers_r2_rev4/numbers_r2_rev4 | 2 | 82.0% | 82.0% | 80.0% | 80.5% | 2.08 |
| numbers_r2_rev4 | push_rewards_firmup_numbers_r2_rev4/numbers_r2_rev4 | 3 | 76.0% | 76.0% | 81.3% | 80.0% | 2.17 |
| numbers_r2_rev4 | push_rewards_firmup_numbers_r2_rev4/numbers_r2_rev4 | 4 | 70.0% | 70.0% | 76.0% | 74.5% | 2.34 |

## Per reward (200 setups; sample SD, 95% t interval over seeds)

| Reward | n | Mean | SD (points) | 95% CI | Mean on first 50 | Upright finishes only | Mean final distance (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| manual | 10 | 71.0% | 5.6 | 67.0% to 75.1% | 66.8% | 63.7% (60.0% to 67.5%) | 2.28 |
| oneshot_0 | 10 | 80.7% | 6.0 | 76.4% to 84.9% | 79.0% | 69.0% (66.3% to 71.8%) | 2.03 |
| oneshot_1 | 5 | 79.9% | 2.9 | 76.3% to 83.5% | 78.4% | 69.3% (66.6% to 72.0%) | 2.09 |
| oneshot_2 | 5 | 73.5% | 2.4 | 70.6% to 76.4% | 70.8% | 66.8% (65.2% to 68.4%) | 2.55 |
| oneshot_3 | 5 | 81.0% | 2.6 | 77.7% to 84.3% | 82.8% | 67.9% (64.7% to 71.1%) | 2.17 |
| oneshot_4 | 5 | 73.1% | 9.2 | 61.6% to 84.6% | 72.8% | 64.2% (55.3% to 73.1%) | 2.67 |
| video_r1_rev4 | 10 | 86.9% | 3.5 | 84.5% to 89.4% | 87.0% | 68.4% (65.5% to 71.4%) | 1.82 |
| video_r2_rev4 | 5 | 77.7% | 5.3 | 71.1% to 84.3% | 75.6% | 64.8% (62.5% to 67.1%) | 2.23 |
| numbers_r1_rev4 | 5 | 81.9% | 4.5 | 76.3% to 87.5% | 78.4% | 68.6% (67.5% to 69.7%) | 2.05 |
| numbers_r2_rev4 | 5 | 79.2% | 2.7 | 75.9% to 82.5% | 75.6% | 70.2% (65.9% to 74.5%) | 2.15 |

"Upright finishes only" is not the success measure: it counts an episode only when the block ends within the threshold and has not ended on another face (mean over seeds, 95% t interval). `success_upright_200` rows below test it.

| Comparison (Welch) | Scores | Seeds | Difference (points) | t | df | p |
| --- | --- | --- | --- | --- | --- | --- |
| oneshot_0 vs manual | success_200 | all (n=10, 10) | +9.6 | 3.69 | 17.9 | 0.002 |
| oneshot_0 vs manual | success_first50 | all (n=10, 10) | +12.2 | 3.45 | 16.9 | 0.003 |
| oneshot_0 vs manual | success_upright_200 | all (n=10, 10) | +5.3 | 2.56 | 16.6 | 0.021 |
| video_r1_rev4 vs oneshot_0 | success_200 | all (n=10, 10) | +6.3 | 2.87 | 14.4 | 0.012 |
| video_r1_rev4 vs oneshot_0 | success_first50 | all (n=10, 10) | +8.0 | 2.54 | 13.4 | 0.024 |
| video_r1_rev4 vs oneshot_0 | success_upright_200 | all (n=10, 10) | -0.6 | -0.33 | 17.9 | 0.743 |
| video_r1_rev4 vs oneshot_3 | success_200 | 0-4 (n=5, 5) | +5.2 | 2.67 | 7.5 | 0.030 |
| video_r1_rev4 vs oneshot_3 | success_first50 | 0-4 (n=5, 5) | +2.8 | 0.78 | 8.0 | 0.456 |
| video_r1_rev4 vs oneshot_3 | success_upright_200 | 0-4 (n=5, 5) | +0.6 | 0.27 | 6.6 | 0.793 |
| video_r2_rev4 vs oneshot_0 | success_200 | 0-4 (n=5, 5) | -0.2 | -0.07 | 7.6 | 0.949 |
| video_r2_rev4 vs oneshot_0 | success_first50 | 0-4 (n=5, 5) | +2.0 | 0.66 | 7.8 | 0.527 |
| video_r2_rev4 vs oneshot_0 | success_upright_200 | 0-4 (n=5, 5) | -2.3 | -1.52 | 6.8 | 0.174 |
| numbers_r1_rev4 vs oneshot_0 | success_200 | 0-4 (n=5, 5) | +4.0 | 1.46 | 8.0 | 0.182 |
| numbers_r1_rev4 vs oneshot_0 | success_first50 | 0-4 (n=5, 5) | +4.8 | 1.09 | 6.6 | 0.315 |
| numbers_r1_rev4 vs oneshot_0 | success_upright_200 | 0-4 (n=5, 5) | +1.5 | 1.12 | 4.8 | 0.316 |
| numbers_r2_rev4 vs oneshot_0 | success_200 | 0-4 (n=5, 5) | +1.3 | 0.59 | 6.8 | 0.576 |
| numbers_r2_rev4 vs oneshot_0 | success_first50 | 0-4 (n=5, 5) | +2.0 | 0.64 | 7.9 | 0.543 |
| numbers_r2_rev4 vs oneshot_0 | success_upright_200 | 0-4 (n=5, 5) | +3.1 | 1.55 | 7.7 | 0.162 |

## Per reward, seed by seed (200 setups)

| Reward | Seeds | Mean | Sample SD (points) | 95% CI | Per seed | Scored on |
| --- | --- | --- | --- | --- | --- | --- |
| manual: hand-written | n=10 | 71.0% | 5.6 | 67.0% to 75.1% | 0 69.5%, 1 70.0%, 2 64.5%, 3 72.5%, 4 78.0%, 5 64.5%, 6 82.0%, 7 73.5%, 8 68.5%, 9 67.5% | Darwin arm64, Apple M5 Pro (laptop) x5; Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-gc4) x5 |
| oneshot_0: Gemini one-shot used by the experiment | n=10 | 80.7% | 6.0 | 76.4% to 84.9% | 0 83.5%, 1 76.5%, 2 72.0%, 3 78.5%, 4 79.0%, 5 89.5%, 6 88.5%, 7 85.0%, 8 73.0%, 9 81.0% | Darwin arm64, Apple M5 Pro (laptop) x10 |
| oneshot_1: Gemini one-shot, resample 1 | n=5 | 79.9% | 2.9 | 76.3% to 83.5% | 0 78.0%, 1 82.5%, 2 83.5%, 3 77.5%, 4 78.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-gc4) x5 |
| oneshot_2: Gemini one-shot, resample 2 | n=5 | 73.5% | 2.4 | 70.6% to 76.4% | 0 72.0%, 1 71.5%, 2 77.5%, 3 73.0%, 4 73.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz (scc-ei2) x3; Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) x2 |
| oneshot_3: Gemini one-shot, resample 3 | n=5 | 81.0% | 2.6 | 77.7% to 84.3% | 0 82.0%, 1 84.5%, 2 81.5%, 3 79.5%, 4 77.5% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) x5 |
| oneshot_4: Gemini one-shot, resample 4 | n=5 | 73.1% | 9.2 | 61.6% to 84.6% | 0 58.0%, 1 78.0%, 2 80.0%, 3 79.0%, 4 70.5% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) x4; Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb2) x1 |
| video_r1_rev4: video loop, repeat 1, revision 4 (judge-selected) | n=10 | 86.9% | 3.5 | 84.5% to 89.4% | 0 85.0%, 1 87.5%, 2 84.5%, 3 82.5%, 4 91.5%, 5 91.0%, 6 89.0%, 7 91.0%, 8 84.5%, 9 83.0% | Darwin arm64, Apple M5 Pro (laptop) x10 |
| video_r2_rev4: video loop, repeat 2, revision 4 (discarded by the judge) | n=5 | 77.7% | 5.3 | 71.1% to 84.3% | 0 74.0%, 1 80.5%, 2 85.5%, 3 72.5%, 4 76.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb2) x5 |
| numbers_r1_rev4: numbers loop, repeat 1, revision 4 (discarded by the judge) | n=5 | 81.9% | 4.5 | 76.3% to 87.5% | 0 79.5%, 1 77.0%, 2 88.0%, 3 85.0%, 4 80.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb1) x4; Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) x1 |
| numbers_r2_rev4: numbers loop, repeat 2, revision 4 (discarded by the judge) | n=5 | 79.2% | 2.7 | 75.9% to 82.5% | 0 80.0%, 1 81.0%, 2 80.5%, 3 80.0%, 4 74.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb1) x5 |

One-shot rewards on seeds 0-4, 200 setups: oneshot_0 77.9%, oneshot_1 79.9%, oneshot_2 73.5%, oneshot_3 81.0%, oneshot_4 73.1%. Between-reward sample SD 3.6 points; one-way ANOVA F = 2.66, p = 0.063.

## Failure categories

Checked in this order; the first that applies is the category.

- `left_workspace`: at the end the block centre is outside the gripper's xy workspace (x (0.04, 0.42), y (-0.28, 0.28) m).
- `tipped`: at the end the block is tilted more than 20 deg from how it started (in practice it lies on another face, about 90 deg), or its centre is more than 5 mm from resting height.
- `never_moved`: the block centre never got more than 5 mm from where it started.
- `overshot`: the block was inside the success threshold at some step and outside it at the last step.
- `near_miss`: never inside the threshold; final distance at most 1 cm outside it (2 to 3 cm).
- `pushed_off_line`: further than a near miss, and either the block ended at least as far from the target as it started, or the sideways part of the final error (perpendicular to the start-to-target line) is larger than the part along the line, or the block ended beyond the target.
- `out_of_time`: stopped before the target with the error mostly along the line, and at the end the block was still closing on the target (distance fell more than 2 mm over the last 10 steps) or the arm was touching the block in the last 3 steps.
- `stalled_short`: stopped before the target with the error mostly along the line, block no longer closing on the target and arm not touching it.

| Category | manual (579 of 2000) | oneshot_0 (387 of 2000) | oneshot_1 (201 of 1000) | oneshot_2 (265 of 1000) | oneshot_3 (190 of 1000) | oneshot_4 (269 of 1000) | video_r1_rev4 (261 of 2000) | video_r2_rev4 (223 of 1000) | numbers_r1_rev4 (181 of 1000) | numbers_r2_rev4 (208 of 1000) | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| left_workspace | 14 (2.4%) | 10 (2.6%) | 5 (2.5%) | 11 (4.2%) | 9 (4.7%) | 9 (3.3%) | 23 (8.8%) | 10 (4.5%) | 10 (5.5%) | 13 (6.2%) | 114 (4.1%) |
| tipped | 309 (53.4%) | 197 (50.9%) | 115 (57.2%) | 132 (49.8%) | 100 (52.6%) | 120 (44.6%) | 140 (53.6%) | 134 (60.1%) | 109 (60.2%) | 115 (55.3%) | 1471 (53.2%) |
| never_moved | 8 (1.4%) | 17 (4.4%) | 3 (1.5%) | 10 (3.8%) | 8 (4.2%) | 29 (10.8%) | 3 (1.1%) | 1 (0.4%) | 1 (0.6%) | 2 (1.0%) | 82 (3.0%) |
| overshot | 88 (15.2%) | 48 (12.4%) | 26 (12.9%) | 32 (12.1%) | 13 (6.8%) | 44 (16.4%) | 36 (13.8%) | 28 (12.6%) | 16 (8.8%) | 18 (8.7%) | 349 (12.6%) |
| near_miss | 81 (14.0%) | 40 (10.3%) | 17 (8.5%) | 25 (9.4%) | 21 (11.1%) | 20 (7.4%) | 21 (8.0%) | 22 (9.9%) | 18 (9.9%) | 24 (11.5%) | 289 (10.5%) |
| pushed_off_line | 29 (5.0%) | 27 (7.0%) | 13 (6.5%) | 16 (6.0%) | 12 (6.3%) | 12 (4.5%) | 18 (6.9%) | 13 (5.8%) | 13 (7.2%) | 14 (6.7%) | 167 (6.0%) |
| out_of_time | 18 (3.1%) | 21 (5.4%) | 12 (6.0%) | 12 (4.5%) | 7 (3.7%) | 8 (3.0%) | 18 (6.9%) | 5 (2.2%) | 6 (3.3%) | 4 (1.9%) | 111 (4.0%) |
| stalled_short | 32 (5.5%) | 27 (7.0%) | 10 (5.0%) | 27 (10.2%) | 20 (10.5%) | 27 (10.0%) | 2 (0.8%) | 10 (4.5%) | 8 (4.4%) | 18 (8.7%) | 181 (6.5%) |

Medians within each category (cm):

| Category | n | Start distance | Closest | Final | Block travel | Error along line | Error sideways | Arm touching at end | Arm never touched | Final within 3 cm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| left_workspace | 114 | 9.9 | 1.8 | 25.2 | 31.3 | -14.8 | 12.3 | 0.9% | 5.3% | 0.0% |
| tipped | 1471 | 10.6 | 2.4 | 3.7 | 10.3 | 1.6 | 2.2 | 9.9% | 1.7% | 36.4% |
| never_moved | 82 | 12.9 | 12.9 | 12.9 | 0.0 | 12.9 | 0.0 | 0.0% | 84.1% | 0.0% |
| overshot | 349 | 11.1 | 1.1 | 3.4 | 15.3 | -1.2 | 2.0 | 22.3% | 1.4% | 42.4% |
| near_miss | 289 | 9.6 | 2.3 | 2.3 | 8.1 | 1.8 | 1.3 | 6.6% | 1.4% | 100.0% |
| pushed_off_line | 167 | 11.6 | 3.3 | 7.3 | 16.6 | -2.0 | 4.4 | 22.8% | 3.6% | 0.0% |
| out_of_time | 111 | 11.2 | 7.1 | 7.2 | 3.9 | 7.1 | 0.9 | 93.7% | 0.0% | 0.0% |
| stalled_short | 181 | 12.9 | 7.6 | 7.6 | 4.1 | 7.4 | 0.9 | 0.0% | 6.6% | 0.0% |

## Tipping

A block is tipped when it ends on another face (same test as the `tipped` category). Tipped blocks that end within 2 cm still count as successes under the fixed check.

| Reward | Episodes ending tipped | Failure rate, tipped | Failure rate, upright | Failures tipped / upright | Where tipped failures ended (category ignoring the tip) |
| --- | --- | --- | --- | --- | --- |
| manual | 459 of 2000 (22.9%) | 68.2% | 17.3% | 313 / 266 | stalled_short 95, overshot 85, pushed_off_line 67, near_miss 56, out_of_time 6, left_workspace 4 |
| oneshot_0 | 432 of 2000 (21.6%) | 46.3% | 11.9% | 200 / 187 | overshot 78, pushed_off_line 47, near_miss 39, stalled_short 31, left_workspace 3, out_of_time 2 |
| oneshot_1 | 221 of 1000 (22.1%) | 52.0% | 11.0% | 115 / 86 | overshot 40, near_miss 26, pushed_off_line 23, stalled_short 21, out_of_time 5 |
| oneshot_2 | 202 of 1000 (20.2%) | 66.8% | 16.3% | 135 / 130 | stalled_short 44, overshot 33, pushed_off_line 28, near_miss 24, out_of_time 3, left_workspace 3 |
| oneshot_3 | 233 of 1000 (23.3%) | 43.8% | 11.5% | 102 / 88 | overshot 34, pushed_off_line 24, near_miss 21, stalled_short 21, left_workspace 2 |
| oneshot_4 | 210 of 1000 (21.0%) | 57.6% | 18.7% | 121 / 148 | overshot 40, stalled_short 30, pushed_off_line 24, near_miss 23, out_of_time 3, left_workspace 1 |
| video_r1_rev4 | 516 of 2000 (25.8%) | 28.3% | 7.7% | 146 / 115 | overshot 60, near_miss 29, stalled_short 22, pushed_off_line 20, out_of_time 9, left_workspace 6 |
| video_r2_rev4 | 266 of 1000 (26.6%) | 51.5% | 11.7% | 137 / 86 | overshot 56, near_miss 32, pushed_off_line 28, stalled_short 17, left_workspace 3, out_of_time 1 |
| numbers_r1_rev4 | 243 of 1000 (24.3%) | 45.3% | 9.4% | 110 / 71 | overshot 48, stalled_short 24, pushed_off_line 20, near_miss 17, left_workspace 1 |
| numbers_r2_rev4 | 208 of 1000 (20.8%) | 56.7% | 11.4% | 118 / 90 | overshot 36, near_miss 31, stalled_short 25, pushed_off_line 20, out_of_time 3, left_workspace 3 |
| all | 2990 of 13000 (23.0%) | 50.1% | 12.7% | 1497 / 1267 | overshot 510, stalled_short 330, pushed_off_line 301, near_miss 298, out_of_time 32, left_workspace 26 |

Over all policies the block first tilts at a median of step 13 of 100, 5.5 cm from the target; in 90.0% of tipped failures it tipped while still outside the threshold. Per setup, tip rate against failure rate: Spearman rho +0.74 (p = 2.1e-35). 17 setups never tip, 38 tip for at least half the policies.

| Slenderness (half height / smaller half width) | Setups | Tip rate | Failure rate |
| --- | --- | --- | --- |
| at most 1 | 65 | 5.0% | 13.1% |
| 1 to 1.25 | 72 | 14.2% | 16.7% |
| above 1.25 | 63 | 51.6% | 34.9% |

## Which setups fail

Over 65 policies: 6 of 200 setups never fail, 47 fail for 1 to 4 policies, 19 fail for at least half, 0 fail for all. The setups failing for at least half hold 29.7% of all failures. Failure rate on the original 50: 23.1%; on the 150 new ones: 20.7%.

Failure rate of a setup (share of policies failing it) against its parameters. Thirds are of the 200 setups.

| Parameter | Mean, failed episodes | Mean, successful | Spearman rho | p | Failure rate: low third | mid | high third |
| --- | --- | --- | --- | --- | --- | --- | --- |
| slenderness | 1.268 | 1.105 | +0.43 | 1.5e-10 | 13.6% (<= 1) | 15.9% | 34.4% (>= 1.24) |
| mass | 0.0741 | 0.08766 | -0.32 | 2.8e-06 | 31.6% (<= 0.0661) | 13.5% | 19.0% (>= 0.106) |
| half_height | 0.01925 | 0.01785 | +0.32 | 4.4e-06 | 14.2% (<= 0.016) | 19.3% | 30.3% (>= 0.0203) |
| half_width_min | 0.0157 | 0.01662 | -0.30 | 1.8e-05 | 28.6% (<= 0.0145) | 20.1% | 15.1% (>= 0.0179) |
| push_outward | 0.005885 | -0.01653 | +0.28 | 4.4e-05 | 14.8% (<= -0.0528) | 20.2% | 28.8% (>= 0.0232) |
| target_reach | 0.2551 | 0.2376 | +0.26 | 0.00023 | 17.4% (<= 0.211) | 16.7% | 29.8% (>= 0.274) |
| push_distance | 0.1052 | 0.09589 | +0.25 | 0.0003 | 16.4% (<= 0.0784) | 18.9% | 28.5% (>= 0.116) |
| target_x | 0.2419 | 0.2271 | +0.21 | 0.0033 | 19.3% (<= 0.197) | 15.6% | 29.1% (>= 0.264) |
| block_reach | 0.2358 | 0.2421 | -0.18 | 0.011 | 25.4% (<= 0.222) | 18.4% | 20.0% (>= 0.258) |
| block_x | 0.2277 | 0.2339 | -0.18 | 0.012 | 25.3% (<= 0.213) | 18.5% | 20.1% (>= 0.254) |
| target_abs_y | 0.06845 | 0.05929 | +0.17 | 0.015 | 20.2% (<= 0.0384) | 15.5% | 28.2% (>= 0.0775) |
| push_sideways | 0.07102 | 0.0646 | +0.15 | 0.032 | 19.4% (<= 0.0459) | 19.4% | 25.0% (>= 0.0783) |
| friction | 0.6793 | 0.6532 | +0.12 | 0.094 | 20.3% (<= 0.536) | 17.9% | 25.7% (>= 0.807) |
| face_angle_deg | 21.72 | 20.59 | +0.09 | 0.18 | 20.7% (<= 12.5) | 19.8% | 23.4% (>= 27) |
| block_abs_y | 0.05016 | 0.05242 | -0.08 | 0.28 | 22.7% (<= 0.0317) | 19.9% | 21.3% (>= 0.0646) |
| half_width_max | 0.02067 | 0.02084 | -0.01 | 0.87 | 23.8% (<= 0.0195) | 15.6% | 24.5% (>= 0.0228) |

Setups that fail for at least half the policies (lengths in cm, mass in g):

| Setup | Fails | manual | oneshot_0 | oneshot_1 | oneshot_2 | oneshot_3 | oneshot_4 | video_r1_rev4 | video_r2_rev4 | numbers_r1_rev4 | numbers_r2_rev4 | Categories | Median final | Push | Outward | Block reach | Target reach | Mass | Friction | Half h | Half w min | Slender | Tipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 70 | 83.1% | 8/10 | 8/10 | 5/5 | 5/5 | 5/5 | 3/5 | 5/10 | 5/5 | 5/5 | 5/5 | tipped 36, stalled_short 9, never_moved 4, pushed_off_line 2, near_miss 2, overshot 1 | 5.0 | 13.6 | +9.6 | 22.0 | 33.0 | 144 | 0.94 | 2.28 | 1.42 | 1.60 | 69.2% |
| 57 | 81.5% | 9/10 | 8/10 | 4/5 | 4/5 | 4/5 | 5/5 | 8/10 | 3/5 | 4/5 | 4/5 | left_workspace 31, overshot 11, tipped 10, pushed_off_line 1 | 21.2 | 7.9 | +2.6 | 23.6 | 27.2 | 21 | 0.35 | 2.03 | 1.33 | 1.52 | 30.8% |
| 139 | 78.5% | 9/10 | 8/10 | 4/5 | 4/5 | 2/5 | 4/5 | 7/10 | 4/5 | 4/5 | 5/5 | tipped 28, stalled_short 7, out_of_time 6, near_miss 5, never_moved 4, overshot 1 | 3.4 | 11.0 | +10.7 | 23.1 | 33.9 | 66 | 0.98 | 2.35 | 1.86 | 1.26 | 56.9% |
| 17 | 70.8% | 10/10 | 7/10 | 5/5 | 5/5 | 3/5 | 2/5 | 6/10 | 3/5 | 3/5 | 2/5 | tipped 31, stalled_short 5, never_moved 4, pushed_off_line 3, overshot 1, near_miss 1, out_of_time 1 | 5.3 | 13.3 | +11.2 | 21.0 | 33.0 | 36 | 0.86 | 2.28 | 1.53 | 1.50 | 64.6% |
| 31 | 69.2% | 8/10 | 6/10 | 4/5 | 4/5 | 1/5 | 4/5 | 8/10 | 4/5 | 3/5 | 3/5 | tipped 16, overshot 15, left_workspace 6, pushed_off_line 4, never_moved 2, near_miss 1, stalled_short 1 | 4.2 | 14.0 | +4.4 | 24.2 | 31.5 | 38 | 0.38 | 1.69 | 1.26 | 1.34 | 38.5% |
| 88 | 69.2% | 6/10 | 8/10 | 4/5 | 4/5 | 5/5 | 3/5 | 2/10 | 4/5 | 4/5 | 5/5 | overshot 21, left_workspace 7, tipped 5, pushed_off_line 5, never_moved 4, stalled_short 2, near_miss 1 | 8.3 | 13.0 | +7.7 | 20.2 | 29.8 | 35 | 0.31 | 1.32 | 1.26 | 1.05 | 12.3% |
| 20 | 69.2% | 6/10 | 8/10 | 4/5 | 3/5 | 3/5 | 5/5 | 5/10 | 4/5 | 4/5 | 3/5 | tipped 27, stalled_short 7, never_moved 6, out_of_time 2, pushed_off_line 2, near_miss 1 | 3.0 | 13.7 | +12.8 | 17.1 | 30.3 | 107 | 0.48 | 2.18 | 1.32 | 1.65 | 58.5% |
| 34 | 67.7% | 8/10 | 8/10 | 3/5 | 4/5 | 1/5 | 4/5 | 6/10 | 3/5 | 4/5 | 3/5 | tipped 44 | 2.7 | 12.5 | -4.1 | 23.4 | 22.6 | 71 | 0.87 | 2.47 | 1.28 | 1.93 | 100.0% |
| 14 | 66.2% | 9/10 | 6/10 | 3/5 | 4/5 | 4/5 | 5/5 | 1/10 | 4/5 | 3/5 | 4/5 | tipped 43 | 3.4 | 12.5 | -12.5 | 30.2 | 17.8 | 29 | 0.86 | 2.49 | 1.33 | 1.88 | 100.0% |
| 71 | 66.2% | 10/10 | 4/10 | 3/5 | 4/5 | 3/5 | 4/5 | 5/10 | 4/5 | 3/5 | 3/5 | tipped 39, never_moved 2, out_of_time 2 | 3.6 | 9.2 | +9.1 | 18.9 | 28.0 | 51 | 1.00 | 1.94 | 1.39 | 1.40 | 90.8% |
| 35 | 66.2% | 7/10 | 6/10 | 3/5 | 3/5 | 4/5 | 5/5 | 4/10 | 5/5 | 2/5 | 4/5 | overshot 13, left_workspace 13, tipped 10, pushed_off_line 7 | 8.0 | 7.8 | +0.8 | 27.5 | 29.3 | 21 | 0.45 | 2.40 | 1.96 | 1.22 | 24.6% |
| 145 | 64.6% | 9/10 | 5/10 | 3/5 | 4/5 | 2/5 | 4/5 | 4/10 | 3/5 | 3/5 | 5/5 | tipped 30, stalled_short 4, never_moved 4, out_of_time 3, pushed_off_line 1 | 5.4 | 14.8 | +9.4 | 19.3 | 30.9 | 112 | 0.92 | 2.18 | 1.27 | 1.72 | 73.8% |
| 150 | 64.6% | 6/10 | 4/10 | 4/5 | 5/5 | 2/5 | 3/5 | 6/10 | 4/5 | 3/5 | 5/5 | tipped 32, stalled_short 4, out_of_time 3, never_moved 3 | 4.4 | 13.5 | +13.5 | 17.8 | 31.3 | 134 | 0.99 | 2.07 | 1.35 | 1.54 | 73.8% |
| 85 | 63.1% | 9/10 | 5/10 | 2/5 | 5/5 | 2/5 | 5/5 | 4/10 | 3/5 | 2/5 | 4/5 | tipped 38, never_moved 1, out_of_time 1, stalled_short 1 | 3.3 | 12.7 | +2.3 | 20.4 | 26.0 | 120 | 0.76 | 2.15 | 1.26 | 1.70 | 93.8% |
| 179 | 61.5% | 7/10 | 4/10 | 2/5 | 4/5 | 3/5 | 4/5 | 7/10 | 1/5 | 3/5 | 5/5 | tipped 28, near_miss 4, stalled_short 4, never_moved 2, pushed_off_line 1, out_of_time 1 | 2.7 | 9.8 | -0.2 | 16.8 | 19.3 | 75 | 0.77 | 2.47 | 1.59 | 1.55 | 75.4% |
| 95 | 58.5% | 8/10 | 5/10 | 4/5 | 3/5 | 3/5 | 4/5 | 4/10 | 2/5 | 1/5 | 4/5 | tipped 32, stalled_short 4, out_of_time 2 | 2.6 | 14.1 | +2.0 | 26.6 | 31.8 | 127 | 0.96 | 2.36 | 1.50 | 1.57 | 90.8% |
| 100 | 58.5% | 9/10 | 7/10 | 3/5 | 4/5 | 3/5 | 3/5 | 4/10 | 3/5 | 1/5 | 1/5 | tipped 29, pushed_off_line 3, stalled_short 2, overshot 2, near_miss 1, never_moved 1 | 3.3 | 14.6 | -2.4 | 27.4 | 28.9 | 35 | 0.52 | 2.16 | 1.41 | 1.53 | 66.2% |
| 84 | 53.8% | 6/10 | 4/10 | 5/5 | 2/5 | 5/5 | 2/5 | 6/10 | 3/5 | 2/5 | 0/5 | overshot 17, left_workspace 6, pushed_off_line 6, tipped 6 | 2.6 | 5.5 | +2.5 | 27.6 | 30.5 | 39 | 0.31 | 1.68 | 1.54 | 1.09 | 13.8% |
| 174 | 52.3% | 4/10 | 5/10 | 1/5 | 2/5 | 1/5 | 2/5 | 7/10 | 4/5 | 3/5 | 5/5 | left_workspace 13, pushed_off_line 11, overshot 7, out_of_time 3 | 3.7 | 12.9 | -12.3 | 30.8 | 18.8 | 20 | 0.37 | 1.38 | 2.46 | 0.56 | 1.5% |

## Same policy, different CPU

Each policy is kept from the first scoring that reproduces its stored 50-setup score (in practice the CPU type it was trained and first scored on). Other scorings of the same policy:

| Group | Seed | Kept: machine | First 50 | All 200 | Other: machine | First 50 | All 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oneshot_2 | 0 | Linux x86_64, Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz (scc-ei2) | 68.0% | 72.0% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 72.0% | 71.5% |
| oneshot_2 | 1 | Linux x86_64, Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz (scc-ei2) | 76.0% | 71.5% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 76.0% | 73.5% |
| oneshot_2 | 2 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 66.0% | 77.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz (scc-ei2) | 74.0% | 77.5% |
| oneshot_2 | 3 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 70.0% | 73.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz (scc-ei2) | 66.0% | 71.0% |
| oneshot_2 | 4 | Linux x86_64, Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz (scc-ei2) | 74.0% | 73.5% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 74.0% | 75.5% |
| oneshot_3 | 0 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 82.0% | 82.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-gk2) | 84.0% | 81.5% |
| oneshot_3 | 1 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 92.0% | 84.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-gk2) | 90.0% | 82.5% |
| oneshot_3 | 2 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 82.0% | 81.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-gk2) | 84.0% | 84.5% |
| oneshot_3 | 3 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 82.0% | 79.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-gk2) | 78.0% | 79.0% |
| oneshot_3 | 4 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) | 76.0% | 77.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-gk2) | 74.0% | 74.5% |
| oneshot_4 | 0 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 64.0% | 58.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb2) | 60.0% | 58.0% |
| oneshot_4 | 1 | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb2) | 78.0% | 78.0% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 78.0% | 74.5% |
| oneshot_4 | 2 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 68.0% | 80.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb2) | 78.0% | 81.0% |
| oneshot_4 | 3 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 78.0% | 79.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb2) | 86.0% | 84.0% |
| oneshot_4 | 4 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 76.0% | 70.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb2) | 74.0% | 69.5% |
| numbers_r1_rev4 | 0 | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb1) | 70.0% | 79.5% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 70.0% | 80.5% |
| numbers_r1_rev4 | 1 | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb1) | 72.0% | 77.0% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 72.0% | 76.5% |
| numbers_r1_rev4 | 2 | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 90.0% | 88.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb1) | 86.0% | 90.5% |
| numbers_r1_rev4 | 3 | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb1) | 84.0% | 85.0% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 78.0% | 81.0% |
| numbers_r1_rev4 | 4 | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb1) | 76.0% | 80.0% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) | 66.0% | 77.0% |
