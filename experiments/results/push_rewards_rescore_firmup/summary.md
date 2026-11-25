# Push policies rescored on 200 held-out setups

Setups from `make_configs(200, HELDOUT_SEED=5182026)`; the first 50 are `experiments/heldout.json`. Success is the fixed check: block centre within 2 cm of the target at the last step.
Reproduction of the stored 50-setup scores: 40/40 policies match exactly.

## Per policy

| Group | Run | Seed | Stored 50 | First 50 | New 150 | All 200 | Mean final distance (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| manual | push_rewards_firmup_manual/manual | 5 | 58.0% | 58.0% | 66.7% | 64.5% | 2.54 |
| manual | push_rewards_firmup_manual/manual | 6 | 80.0% | 80.0% | 82.7% | 82.0% | 1.64 |
| manual | push_rewards_firmup_manual/manual | 7 | 66.0% | 66.0% | 76.0% | 73.5% | 2.16 |
| manual | push_rewards_firmup_manual/manual | 8 | 62.0% | 62.0% | 70.7% | 68.5% | 2.22 |
| manual | push_rewards_firmup_manual/manual | 9 | 64.0% | 64.0% | 68.7% | 67.5% | 2.83 |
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
| manual | 5 | 71.2% | 6.9 | 62.7% to 79.7% | 66.0% | 63.0% (55.8% to 70.2%) | 2.28 |
| oneshot_1 | 5 | 79.9% | 2.9 | 76.3% to 83.5% | 78.4% | 69.3% (66.6% to 72.0%) | 2.09 |
| oneshot_2 | 5 | 73.5% | 2.4 | 70.6% to 76.4% | 70.8% | 66.8% (65.2% to 68.4%) | 2.55 |
| oneshot_3 | 5 | 81.0% | 2.6 | 77.7% to 84.3% | 82.8% | 67.9% (64.7% to 71.1%) | 2.17 |
| oneshot_4 | 5 | 73.1% | 9.2 | 61.6% to 84.6% | 72.8% | 64.2% (55.3% to 73.1%) | 2.67 |
| video_r2_rev4 | 5 | 77.7% | 5.3 | 71.1% to 84.3% | 75.6% | 64.8% (62.5% to 67.1%) | 2.23 |
| numbers_r1_rev4 | 5 | 81.9% | 4.5 | 76.3% to 87.5% | 78.4% | 68.6% (67.5% to 69.7%) | 2.05 |
| numbers_r2_rev4 | 5 | 79.2% | 2.7 | 75.9% to 82.5% | 75.6% | 70.2% (65.9% to 74.5%) | 2.15 |

"Upright finishes only" is not the success measure: it counts an episode only when the block ends within the threshold and has not ended on another face (mean over seeds, 95% t interval). `success_upright_200` rows below test it.

| Comparison (Welch) | Scores | Seeds | Difference (points) | t | df | p |
| --- | --- | --- | --- | --- | --- | --- |

## Per reward, seed by seed (200 setups)

| Reward | Seeds | Mean | Sample SD (points) | 95% CI | Per seed | Scored on |
| --- | --- | --- | --- | --- | --- | --- |
| manual | n=5 | 71.2% | 6.9 | 62.7% to 79.7% | 5 64.5%, 6 82.0%, 7 73.5%, 8 68.5%, 9 67.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-gc4) x5 |
| oneshot_1 | n=5 | 79.9% | 2.9 | 76.3% to 83.5% | 0 78.0%, 1 82.5%, 2 83.5%, 3 77.5%, 4 78.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-gc4) x5 |
| oneshot_2 | n=5 | 73.5% | 2.4 | 70.6% to 76.4% | 0 72.0%, 1 71.5%, 2 77.5%, 3 73.0%, 4 73.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz (scc-ei2) x3; Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) x2 |
| oneshot_3 | n=5 | 81.0% | 2.6 | 77.7% to 84.3% | 0 82.0%, 1 84.5%, 2 81.5%, 3 79.5%, 4 77.5% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tn3) x5 |
| oneshot_4 | n=5 | 73.1% | 9.2 | 61.6% to 84.6% | 0 58.0%, 1 78.0%, 2 80.0%, 3 79.0%, 4 70.5% | Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) x4; Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb2) x1 |
| video_r2_rev4 | n=5 | 77.7% | 5.3 | 71.1% to 84.3% | 0 74.0%, 1 80.5%, 2 85.5%, 3 72.5%, 4 76.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb2) x5 |
| numbers_r1_rev4 | n=5 | 81.9% | 4.5 | 76.3% to 87.5% | 0 79.5%, 1 77.0%, 2 88.0%, 3 85.0%, 4 80.0% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb1) x4; Linux x86_64, Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz (scc-tr2) x1 |
| numbers_r2_rev4 | n=5 | 79.2% | 2.7 | 75.9% to 82.5% | 0 80.0%, 1 81.0%, 2 80.5%, 3 80.0%, 4 74.5% | Linux x86_64, Intel(R) Xeon(R) Gold 6242 CPU @ 2.80GHz (scc-eb1) x5 |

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

| Category | manual (288 of 1000) | oneshot_1 (201 of 1000) | oneshot_2 (265 of 1000) | oneshot_3 (190 of 1000) | oneshot_4 (269 of 1000) | video_r2_rev4 (223 of 1000) | numbers_r1_rev4 (181 of 1000) | numbers_r2_rev4 (208 of 1000) | All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| left_workspace | 9 (3.1%) | 5 (2.5%) | 11 (4.2%) | 9 (4.7%) | 9 (3.3%) | 10 (4.5%) | 10 (5.5%) | 13 (6.2%) | 76 (4.2%) |
| tipped | 147 (51.0%) | 115 (57.2%) | 132 (49.8%) | 100 (52.6%) | 120 (44.6%) | 134 (60.1%) | 109 (60.2%) | 115 (55.3%) | 972 (53.3%) |
| never_moved | 3 (1.0%) | 3 (1.5%) | 10 (3.8%) | 8 (4.2%) | 29 (10.8%) | 1 (0.4%) | 1 (0.6%) | 2 (1.0%) | 57 (3.1%) |
| overshot | 41 (14.2%) | 26 (12.9%) | 32 (12.1%) | 13 (6.8%) | 44 (16.4%) | 28 (12.6%) | 16 (8.8%) | 18 (8.7%) | 218 (11.9%) |
| near_miss | 44 (15.3%) | 17 (8.5%) | 25 (9.4%) | 21 (11.1%) | 20 (7.4%) | 22 (9.9%) | 18 (9.9%) | 24 (11.5%) | 191 (10.5%) |
| pushed_off_line | 15 (5.2%) | 13 (6.5%) | 16 (6.0%) | 12 (6.3%) | 12 (4.5%) | 13 (5.8%) | 13 (7.2%) | 14 (6.7%) | 108 (5.9%) |
| out_of_time | 12 (4.2%) | 12 (6.0%) | 12 (4.5%) | 7 (3.7%) | 8 (3.0%) | 5 (2.2%) | 6 (3.3%) | 4 (1.9%) | 66 (3.6%) |
| stalled_short | 17 (5.9%) | 10 (5.0%) | 27 (10.2%) | 20 (10.5%) | 27 (10.0%) | 10 (4.5%) | 8 (4.4%) | 18 (8.7%) | 137 (7.5%) |

Medians within each category (cm):

| Category | n | Start distance | Closest | Final | Block travel | Error along line | Error sideways | Arm touching at end | Arm never touched | Final within 3 cm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| left_workspace | 76 | 7.9 | 1.6 | 25.2 | 30.5 | -14.7 | 11.9 | 1.3% | 7.9% | 0.0% |
| tipped | 972 | 10.6 | 2.5 | 3.7 | 10.2 | 1.5 | 2.2 | 9.2% | 1.6% | 36.5% |
| never_moved | 57 | 13.0 | 13.0 | 13.0 | 0.0 | 13.0 | 0.0 | 0.0% | 86.0% | 0.0% |
| overshot | 218 | 10.8 | 1.0 | 3.5 | 15.2 | -1.2 | 2.1 | 21.6% | 0.9% | 42.2% |
| near_miss | 191 | 9.5 | 2.2 | 2.3 | 7.9 | 1.9 | 1.2 | 6.3% | 1.0% | 100.0% |
| pushed_off_line | 108 | 12.4 | 3.6 | 8.2 | 16.7 | -1.6 | 4.4 | 18.5% | 3.7% | 0.0% |
| out_of_time | 66 | 11.4 | 7.2 | 7.4 | 4.2 | 7.3 | 1.0 | 95.5% | 0.0% | 0.0% |
| stalled_short | 137 | 12.7 | 8.0 | 8.1 | 3.9 | 7.9 | 0.9 | 0.0% | 5.8% | 0.0% |

## Tipping

A block is tipped when it ends on another face (same test as the `tipped` category). Tipped blocks that end within 2 cm still count as successes under the fixed check.

| Reward | Episodes ending tipped | Failure rate, tipped | Failure rate, upright | Failures tipped / upright | Where tipped failures ended (category ignoring the tip) |
| --- | --- | --- | --- | --- | --- |
| manual | 232 of 1000 (23.2%) | 64.7% | 18.0% | 150 / 138 | overshot 44, stalled_short 39, pushed_off_line 32, near_miss 28, out_of_time 4, left_workspace 3 |
| oneshot_1 | 221 of 1000 (22.1%) | 52.0% | 11.0% | 115 / 86 | overshot 40, near_miss 26, pushed_off_line 23, stalled_short 21, out_of_time 5 |
| oneshot_2 | 202 of 1000 (20.2%) | 66.8% | 16.3% | 135 / 130 | stalled_short 44, overshot 33, pushed_off_line 28, near_miss 24, out_of_time 3, left_workspace 3 |
| oneshot_3 | 233 of 1000 (23.3%) | 43.8% | 11.5% | 102 / 88 | overshot 34, pushed_off_line 24, near_miss 21, stalled_short 21, left_workspace 2 |
| oneshot_4 | 210 of 1000 (21.0%) | 57.6% | 18.7% | 121 / 148 | overshot 40, stalled_short 30, pushed_off_line 24, near_miss 23, out_of_time 3, left_workspace 1 |
| video_r2_rev4 | 266 of 1000 (26.6%) | 51.5% | 11.7% | 137 / 86 | overshot 56, near_miss 32, pushed_off_line 28, stalled_short 17, left_workspace 3, out_of_time 1 |
| numbers_r1_rev4 | 243 of 1000 (24.3%) | 45.3% | 9.4% | 110 / 71 | overshot 48, stalled_short 24, pushed_off_line 20, near_miss 17, left_workspace 1 |
| numbers_r2_rev4 | 208 of 1000 (20.8%) | 56.7% | 11.4% | 118 / 90 | overshot 36, near_miss 31, stalled_short 25, pushed_off_line 20, out_of_time 3, left_workspace 3 |
| all | 1815 of 8000 (22.7%) | 54.4% | 13.5% | 988 / 837 | overshot 331, stalled_short 221, near_miss 202, pushed_off_line 199, out_of_time 19, left_workspace 16 |

Over all policies the block first tilts at a median of step 14 of 100, 5.5 cm from the target; in 90.6% of tipped failures it tipped while still outside the threshold. Per setup, tip rate against failure rate: Spearman rho +0.74 (p = 3.4e-36). 29 setups never tip, 38 tip for at least half the policies.

| Slenderness (half height / smaller half width) | Setups | Tip rate | Failure rate |
| --- | --- | --- | --- |
| at most 1 | 65 | 5.3% | 13.7% |
| 1 to 1.25 | 72 | 13.5% | 18.5% |
| above 1.25 | 63 | 51.1% | 37.2% |

## Which setups fail

Over 40 policies: 8 of 200 setups never fail, 69 fail for 1 to 4 policies, 29 fail for at least half, 0 fail for all. The setups failing for at least half hold 40.7% of all failures. Failure rate on the original 50: 24.9%; on the 150 new ones: 22.1%.

Failure rate of a setup (share of policies failing it) against its parameters. Thirds are of the 200 setups.

| Parameter | Mean, failed episodes | Mean, successful | Spearman rho | p | Failure rate: low third | mid | high third |
| --- | --- | --- | --- | --- | --- | --- | --- |
| slenderness | 1.271 | 1.101 | +0.44 | 8e-11 | 14.2% (<= 1) | 17.7% | 36.6% (>= 1.24) |
| half_width_min | 0.01566 | 0.01665 | -0.32 | 5e-06 | 31.2% (<= 0.0145) | 21.3% | 16.0% (>= 0.0179) |
| half_height | 0.01927 | 0.01781 | +0.32 | 5.2e-06 | 15.4% (<= 0.016) | 20.6% | 32.6% (>= 0.0203) |
| mass | 0.07469 | 0.08776 | -0.31 | 1.1e-05 | 33.4% (<= 0.0661) | 14.8% | 20.5% (>= 0.106) |
| push_outward | 0.006418 | -0.01714 | +0.28 | 4.3e-05 | 15.8% (<= -0.0528) | 21.5% | 31.1% (>= 0.0232) |
| push_distance | 0.1053 | 0.09567 | +0.26 | 0.00015 | 17.3% (<= 0.0784) | 20.4% | 30.8% (>= 0.116) |
| target_reach | 0.2547 | 0.2374 | +0.25 | 0.00038 | 18.8% (<= 0.211) | 18.1% | 31.7% (>= 0.274) |
| target_x | 0.2419 | 0.2268 | +0.21 | 0.0034 | 20.5% (<= 0.197) | 17.3% | 30.8% (>= 0.264) |
| block_reach | 0.2349 | 0.2425 | -0.19 | 0.0079 | 27.9% (<= 0.222) | 19.2% | 21.5% (>= 0.258) |
| block_x | 0.2269 | 0.2343 | -0.18 | 0.01 | 27.7% (<= 0.213) | 19.5% | 21.3% (>= 0.254) |
| push_sideways | 0.0707 | 0.06457 | +0.15 | 0.029 | 20.9% (<= 0.0459) | 21.1% | 26.4% (>= 0.0783) |
| target_abs_y | 0.06728 | 0.05945 | +0.14 | 0.044 | 22.2% (<= 0.0384) | 16.8% | 29.6% (>= 0.0775) |
| friction | 0.681 | 0.6522 | +0.12 | 0.083 | 21.4% (<= 0.536) | 19.4% | 27.8% (>= 0.807) |
| face_angle_deg | 21.72 | 20.57 | +0.10 | 0.17 | 22.4% (<= 12.5) | 20.8% | 25.2% (>= 27) |
| block_abs_y | 0.04969 | 0.0526 | -0.09 | 0.21 | 24.3% (<= 0.0317) | 22.0% | 22.2% (>= 0.0646) |
| half_width_max | 0.02069 | 0.02084 | +0.00 | 0.99 | 25.5% (<= 0.0195) | 16.6% | 26.6% (>= 0.0228) |

Setups that fail for at least half the policies (lengths in cm, mass in g):

| Setup | Fails | manual | oneshot_1 | oneshot_2 | oneshot_3 | oneshot_4 | video_r2_rev4 | numbers_r1_rev4 | numbers_r2_rev4 | Categories | Median final | Push | Outward | Block reach | Target reach | Mass | Friction | Half h | Half w min | Slender | Tipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 70 | 92.5% | 4/5 | 5/5 | 5/5 | 5/5 | 3/5 | 5/5 | 5/5 | 5/5 | tipped 24, stalled_short 7, never_moved 3, near_miss 2, pushed_off_line 1 | 6.5 | 13.6 | +9.6 | 22.0 | 33.0 | 144 | 0.94 | 2.28 | 1.42 | 1.60 | 67.5% |
| 57 | 82.5% | 5/5 | 4/5 | 4/5 | 4/5 | 5/5 | 3/5 | 4/5 | 4/5 | left_workspace 21, overshot 7, tipped 5 | 23.2 | 7.9 | +2.6 | 23.6 | 27.2 | 21 | 0.35 | 2.03 | 1.33 | 1.52 | 27.5% |
| 88 | 80.0% | 3/5 | 4/5 | 4/5 | 5/5 | 3/5 | 4/5 | 4/5 | 5/5 | overshot 14, left_workspace 6, pushed_off_line 5, tipped 2, stalled_short 2, never_moved 2, near_miss 1 | 10.4 | 13.0 | +7.7 | 20.2 | 29.8 | 35 | 0.31 | 1.32 | 1.26 | 1.05 | 7.5% |
| 139 | 80.0% | 5/5 | 4/5 | 4/5 | 2/5 | 4/5 | 4/5 | 4/5 | 5/5 | tipped 18, near_miss 5, stalled_short 3, never_moved 3, out_of_time 2, overshot 1 | 3.2 | 11.0 | +10.7 | 23.1 | 33.9 | 66 | 0.98 | 2.35 | 1.86 | 1.26 | 57.5% |
| 14 | 77.5% | 4/5 | 3/5 | 4/5 | 4/5 | 5/5 | 4/5 | 3/5 | 4/5 | tipped 31 | 4.2 | 12.5 | -12.5 | 30.2 | 17.8 | 29 | 0.86 | 2.49 | 1.33 | 1.88 | 100.0% |
| 35 | 75.0% | 4/5 | 3/5 | 3/5 | 4/5 | 5/5 | 5/5 | 2/5 | 4/5 | overshot 10, left_workspace 9, tipped 7, pushed_off_line 4 | 11.0 | 7.8 | +0.8 | 27.5 | 29.3 | 21 | 0.45 | 2.40 | 1.96 | 1.22 | 25.0% |
| 71 | 72.5% | 5/5 | 3/5 | 4/5 | 3/5 | 4/5 | 4/5 | 3/5 | 3/5 | tipped 26, out_of_time 2, never_moved 1 | 4.5 | 9.2 | +9.1 | 18.9 | 28.0 | 51 | 1.00 | 1.94 | 1.39 | 1.40 | 90.0% |
| 150 | 72.5% | 3/5 | 4/5 | 5/5 | 2/5 | 3/5 | 4/5 | 3/5 | 5/5 | tipped 20, out_of_time 3, never_moved 3, stalled_short 3 | 8.0 | 13.5 | +13.5 | 17.8 | 31.3 | 134 | 0.99 | 2.07 | 1.35 | 1.54 | 70.0% |
| 20 | 72.5% | 3/5 | 4/5 | 3/5 | 3/5 | 5/5 | 4/5 | 4/5 | 3/5 | tipped 17, stalled_short 4, never_moved 4, pushed_off_line 2, near_miss 1, out_of_time 1 | 2.6 | 13.7 | +12.8 | 17.1 | 30.3 | 107 | 0.48 | 2.18 | 1.32 | 1.65 | 55.0% |
| 145 | 70.0% | 4/5 | 3/5 | 4/5 | 2/5 | 4/5 | 3/5 | 3/5 | 5/5 | tipped 20, never_moved 4, stalled_short 2, pushed_off_line 1, out_of_time 1 | 8.6 | 14.8 | +9.4 | 19.3 | 30.9 | 112 | 0.92 | 2.18 | 1.27 | 1.72 | 72.5% |
| 17 | 70.0% | 5/5 | 5/5 | 5/5 | 3/5 | 2/5 | 3/5 | 3/5 | 2/5 | tipped 18, stalled_short 3, pushed_off_line 2, never_moved 2, overshot 1, near_miss 1, out_of_time 1 | 4.7 | 13.3 | +11.2 | 21.0 | 33.0 | 36 | 0.86 | 2.28 | 1.53 | 1.50 | 65.0% |
| 31 | 67.5% | 4/5 | 4/5 | 4/5 | 1/5 | 4/5 | 4/5 | 3/5 | 3/5 | overshot 11, tipped 11, pushed_off_line 2, never_moved 1, stalled_short 1, left_workspace 1 | 3.8 | 14.0 | +4.4 | 24.2 | 31.5 | 38 | 0.38 | 1.69 | 1.26 | 1.34 | 37.5% |
| 85 | 67.5% | 4/5 | 2/5 | 5/5 | 2/5 | 5/5 | 3/5 | 2/5 | 4/5 | tipped 24, never_moved 1, out_of_time 1, stalled_short 1 | 3.4 | 12.7 | +2.3 | 20.4 | 26.0 | 120 | 0.76 | 2.15 | 1.26 | 1.70 | 92.5% |
| 34 | 65.0% | 4/5 | 3/5 | 4/5 | 1/5 | 4/5 | 3/5 | 4/5 | 3/5 | tipped 26 | 2.7 | 12.5 | -4.1 | 23.4 | 22.6 | 71 | 0.87 | 2.47 | 1.28 | 1.93 | 100.0% |
| 179 | 65.0% | 4/5 | 2/5 | 4/5 | 3/5 | 4/5 | 1/5 | 3/5 | 5/5 | tipped 15, near_miss 4, stalled_short 3, never_moved 2, pushed_off_line 1, out_of_time 1 | 2.8 | 9.8 | -0.2 | 16.8 | 19.3 | 75 | 0.77 | 2.47 | 1.59 | 1.55 | 62.5% |
| 95 | 62.5% | 4/5 | 4/5 | 3/5 | 3/5 | 4/5 | 2/5 | 1/5 | 4/5 | tipped 21, stalled_short 3, out_of_time 1 | 2.8 | 14.1 | +2.0 | 26.6 | 31.8 | 127 | 0.96 | 2.36 | 1.50 | 1.57 | 90.0% |
| 44 | 57.5% | 5/5 | 3/5 | 3/5 | 2/5 | 1/5 | 3/5 | 2/5 | 4/5 | tipped 23 | 2.2 | 13.6 | -3.2 | 24.4 | 25.0 | 69 | 0.75 | 2.33 | 1.34 | 1.73 | 97.5% |
| 100 | 57.5% | 5/5 | 3/5 | 4/5 | 3/5 | 3/5 | 3/5 | 1/5 | 1/5 | tipped 17, overshot 2, pushed_off_line 2, stalled_short 1, never_moved 1 | 3.2 | 14.6 | -2.4 | 27.4 | 28.9 | 35 | 0.52 | 2.16 | 1.41 | 1.53 | 65.0% |
| 97 | 55.0% | 3/5 | 3/5 | 5/5 | 3/5 | 2/5 | 2/5 | 0/5 | 4/5 | tipped 21, near_miss 1 | 2.1 | 7.4 | +5.8 | 21.3 | 27.4 | 46 | 0.88 | 1.85 | 1.33 | 1.39 | 90.0% |
| 84 | 55.0% | 3/5 | 5/5 | 2/5 | 5/5 | 2/5 | 3/5 | 2/5 | 0/5 | overshot 9, pushed_off_line 5, left_workspace 4, tipped 4 | 2.5 | 5.5 | +2.5 | 27.6 | 30.5 | 39 | 0.31 | 1.68 | 1.54 | 1.09 | 12.5% |
| 157 | 55.0% | 4/5 | 3/5 | 3/5 | 3/5 | 2/5 | 3/5 | 1/5 | 3/5 | tipped 22 | 2.5 | 12.0 | -11.6 | 29.8 | 18.5 | 54 | 0.99 | 2.09 | 1.50 | 1.39 | 95.0% |
| 121 | 52.5% | 3/5 | 2/5 | 4/5 | 1/5 | 4/5 | 3/5 | 3/5 | 1/5 | tipped 20, stalled_short 1 | 2.0 | 8.6 | +3.9 | 19.1 | 24.2 | 46 | 0.85 | 2.06 | 1.42 | 1.46 | 87.5% |
| 99 | 50.0% | 3/5 | 2/5 | 3/5 | 2/5 | 3/5 | 3/5 | 3/5 | 1/5 | tipped 13, overshot 4, left_workspace 2, pushed_off_line 1 | 2.1 | 11.5 | +4.1 | 24.4 | 30.4 | 28 | 0.56 | 2.17 | 1.49 | 1.46 | 52.5% |
| 55 | 50.0% | 3/5 | 4/5 | 1/5 | 1/5 | 3/5 | 4/5 | 3/5 | 1/5 | overshot 8, tipped 4, out_of_time 3, pushed_off_line 3, near_miss 1, left_workspace 1 | 2.2 | 11.7 | -11.6 | 27.4 | 15.8 | 22 | 0.58 | 1.74 | 1.88 | 0.92 | 10.0% |
| 27 | 50.0% | 2/5 | 4/5 | 3/5 | 1/5 | 1/5 | 3/5 | 4/5 | 2/5 | tipped 16, never_moved 2, near_miss 1, stalled_short 1 | 2.0 | 10.8 | -8.5 | 23.9 | 16.7 | 52 | 0.82 | 2.17 | 1.51 | 1.44 | 57.5% |
| 26 | 50.0% | 3/5 | 1/5 | 4/5 | 3/5 | 2/5 | 3/5 | 1/5 | 3/5 | tipped 19, overshot 1 | 2.1 | 9.0 | +8.2 | 24.1 | 32.5 | 114 | 0.89 | 1.94 | 1.31 | 1.48 | 92.5% |
| 58 | 50.0% | 4/5 | 3/5 | 3/5 | 2/5 | 3/5 | 2/5 | 1/5 | 2/5 | tipped 8, pushed_off_line 4, overshot 3, left_workspace 2, near_miss 1, never_moved 1, stalled_short 1 | 2.3 | 14.0 | +4.5 | 25.4 | 32.7 | 24 | 0.75 | 1.92 | 1.91 | 1.00 | 30.0% |
| 0 | 50.0% | 3/5 | 2/5 | 3/5 | 1/5 | 3/5 | 3/5 | 3/5 | 2/5 | tipped 20 | 2.1 | 7.8 | -2.0 | 22.1 | 21.4 | 20 | 0.62 | 2.48 | 1.51 | 1.64 | 95.0% |
| 174 | 50.0% | 2/5 | 1/5 | 2/5 | 1/5 | 2/5 | 4/5 | 3/5 | 5/5 | left_workspace 9, pushed_off_line 8, overshot 3 | 2.3 | 12.9 | -12.3 | 30.8 | 18.8 | 20 | 0.37 | 1.38 | 2.46 | 0.56 | 2.5% |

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
