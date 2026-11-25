# Push policies rescored on 200 held-out setups

Setups from `make_configs(200, HELDOUT_SEED=5182026)`; the first 50 are `experiments/heldout.json`. Success is the fixed check: block centre within 2 cm of the target at the last step.
Reproduction of the stored 50-setup scores: 25/25 policies match exactly.

## Per policy

| Group | Run | Seed | Stored 50 | First 50 | New 150 | All 200 | Mean final distance (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| manual | push_rewards_3seed/A_manual | 0 | 72.0% | 72.0% | 68.7% | 69.5% | 2.35 |
| manual | push_rewards_3seed/A_manual | 1 | 68.0% | 68.0% | 70.7% | 70.0% | 2.28 |
| manual | push_rewards_3seed/A_manual | 2 | 58.0% | 58.0% | 66.7% | 64.5% | 2.61 |
| manual | push_rewards_3seed/A_manual | 3 | 68.0% | 68.0% | 74.0% | 72.5% | 2.33 |
| manual | push_rewards_3seed/A_manual | 4 | 72.0% | 72.0% | 80.0% | 78.0% | 1.86 |
| oneshot | push_rewards_3seed/B_oneshot | 0 | 78.0% | 78.0% | 85.3% | 83.5% | 1.82 |
| oneshot | push_rewards_3seed/B_oneshot | 1 | 80.0% | 80.0% | 75.3% | 76.5% | 2.34 |
| oneshot | push_rewards_3seed/B_oneshot | 2 | 72.0% | 72.0% | 72.0% | 72.0% | 2.63 |
| oneshot | push_rewards_3seed/B_oneshot | 3 | 70.0% | 70.0% | 81.3% | 78.5% | 2.26 |
| oneshot | push_rewards_3seed/B_oneshot | 4 | 68.0% | 68.0% | 82.7% | 79.0% | 2.32 |
| oneshot | push_rewards_confirm/oneshot | 5 | 96.0% | 96.0% | 87.3% | 89.5% | 1.62 |
| oneshot | push_rewards_confirm/oneshot | 6 | 88.0% | 88.0% | 88.7% | 88.5% | 1.41 |
| oneshot | push_rewards_confirm/oneshot | 7 | 84.0% | 84.0% | 85.3% | 85.0% | 1.78 |
| oneshot | push_rewards_confirm/oneshot | 8 | 72.0% | 72.0% | 73.3% | 73.0% | 2.38 |
| oneshot | push_rewards_confirm/oneshot | 9 | 82.0% | 82.0% | 80.7% | 81.0% | 1.74 |
| video_rev4 | push_rewards_3seed/D_iter_video | 0 | 94.0% | 94.0% | 82.0% | 85.0% | 1.98 |
| video_rev4 | push_rewards_3seed/D_iter_video | 1 | 82.0% | 82.0% | 89.3% | 87.5% | 1.73 |
| video_rev4 | push_rewards_3seed/D_iter_video | 2 | 80.0% | 80.0% | 86.0% | 84.5% | 1.94 |
| video_rev4 | push_rewards_3seed/D_iter_video | 3 | 84.0% | 84.0% | 82.0% | 82.5% | 1.96 |
| video_rev4 | push_rewards_3seed/D_iter_video | 4 | 88.0% | 88.0% | 92.7% | 91.5% | 1.47 |
| video_rev4 | push_rewards_confirm/video_rev4 | 5 | 94.0% | 94.0% | 90.0% | 91.0% | 1.46 |
| video_rev4 | push_rewards_confirm/video_rev4 | 6 | 86.0% | 86.0% | 90.0% | 89.0% | 1.92 |
| video_rev4 | push_rewards_confirm/video_rev4 | 7 | 88.0% | 88.0% | 92.0% | 91.0% | 1.55 |
| video_rev4 | push_rewards_confirm/video_rev4 | 8 | 86.0% | 86.0% | 84.0% | 84.5% | 2.15 |
| video_rev4 | push_rewards_confirm/video_rev4 | 9 | 88.0% | 88.0% | 81.3% | 83.0% | 2.01 |

## Per reward (200 setups; sample SD, 95% t interval over seeds)

| Reward | n | Mean | SD (points) | 95% CI | Mean on first 50 | Upright finishes only | Mean final distance (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| manual | 5 | 70.9% | 4.9 | 64.8% to 77.0% | 67.6% | 64.5% (58.0% to 71.0%) | 2.29 |
| oneshot | 10 | 80.7% | 6.0 | 76.4% to 84.9% | 79.0% | 69.0% (66.3% to 71.8%) | 2.03 |
| video_rev4 | 10 | 86.9% | 3.5 | 84.5% to 89.4% | 87.0% | 68.4% (65.5% to 71.4%) | 1.82 |

"Upright finishes only" is not the success measure: it counts an episode only when the block ends within the threshold and has not ended on another face (mean over seeds, 95% t interval). `success_upright_200` rows below test it.

| Comparison (Welch) | Scores | Seeds | Difference (points) | t | df | p |
| --- | --- | --- | --- | --- | --- | --- |
| video_rev4 vs oneshot | success_200 | all (n=10, 10) | +6.3 | 2.87 | 14.4 | 0.012 |
| video_rev4 vs oneshot | success_first50 | all (n=10, 10) | +8.0 | 2.54 | 13.4 | 0.024 |
| video_rev4 vs oneshot | success_upright_200 | all (n=10, 10) | -0.6 | -0.33 | 17.9 | 0.743 |
| oneshot vs manual | success_200 | 0-4 (n=5, 5) | +7.0 | 2.43 | 7.8 | 0.042 |
| oneshot vs manual | success_first50 | 0-4 (n=5, 5) | +6.0 | 1.74 | 7.9 | 0.121 |
| oneshot vs manual | success_upright_200 | 0-4 (n=5, 5) | +2.6 | 0.98 | 6.2 | 0.364 |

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

| Category | manual (291 of 1000) | oneshot (387 of 2000) | video_rev4 (261 of 2000) | All |
| --- | --- | --- | --- | --- |
| left_workspace | 5 (1.7%) | 10 (2.6%) | 23 (8.8%) | 38 (4.0%) |
| tipped | 162 (55.7%) | 197 (50.9%) | 140 (53.6%) | 499 (53.1%) |
| never_moved | 5 (1.7%) | 17 (4.4%) | 3 (1.1%) | 25 (2.7%) |
| overshot | 47 (16.2%) | 48 (12.4%) | 36 (13.8%) | 131 (14.0%) |
| near_miss | 37 (12.7%) | 40 (10.3%) | 21 (8.0%) | 98 (10.4%) |
| pushed_off_line | 14 (4.8%) | 27 (7.0%) | 18 (6.9%) | 59 (6.3%) |
| out_of_time | 6 (2.1%) | 21 (5.4%) | 18 (6.9%) | 45 (4.8%) |
| stalled_short | 15 (5.2%) | 27 (7.0%) | 2 (0.8%) | 44 (4.7%) |

Medians within each category (cm):

| Category | n | Start distance | Closest | Final | Block travel | Error along line | Error sideways | Arm touching at end | Arm never touched | Final within 3 cm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| left_workspace | 38 | 12.1 | 2.1 | 25.4 | 32.3 | -15.6 | 12.6 | 0.0% | 0.0% | 0.0% |
| tipped | 499 | 10.6 | 2.3 | 3.6 | 10.3 | 1.7 | 2.1 | 11.2% | 1.8% | 36.3% |
| never_moved | 25 | 12.9 | 12.6 | 12.6 | 0.0 | 12.6 | 0.0 | 0.0% | 80.0% | 0.0% |
| overshot | 131 | 11.4 | 1.2 | 3.4 | 15.6 | -1.1 | 1.9 | 23.7% | 2.3% | 42.7% |
| near_miss | 98 | 9.6 | 2.3 | 2.3 | 9.6 | 1.7 | 1.5 | 7.1% | 2.0% | 100.0% |
| pushed_off_line | 59 | 10.4 | 3.0 | 6.6 | 16.4 | -2.4 | 4.6 | 30.5% | 3.4% | 0.0% |
| out_of_time | 45 | 11.0 | 6.6 | 7.1 | 3.6 | 7.1 | 0.7 | 91.1% | 0.0% | 0.0% |
| stalled_short | 44 | 13.0 | 6.3 | 6.3 | 5.7 | 6.2 | 0.6 | 0.0% | 9.1% | 0.0% |

## Tipping

A block is tipped when it ends on another face (same test as the `tipped` category). Tipped blocks that end within 2 cm still count as successes under the fixed check.

| Reward | Episodes ending tipped | Failure rate, tipped | Failure rate, upright | Failures tipped / upright | Where tipped failures ended (category ignoring the tip) |
| --- | --- | --- | --- | --- | --- |
| manual | 227 of 1000 (22.7%) | 71.8% | 16.6% | 163 / 128 | stalled_short 56, overshot 41, pushed_off_line 35, near_miss 28, out_of_time 2, left_workspace 1 |
| oneshot | 432 of 2000 (21.6%) | 46.3% | 11.9% | 200 / 187 | overshot 78, pushed_off_line 47, near_miss 39, stalled_short 31, left_workspace 3, out_of_time 2 |
| video_rev4 | 516 of 2000 (25.8%) | 28.3% | 7.7% | 146 / 115 | overshot 60, near_miss 29, stalled_short 22, pushed_off_line 20, out_of_time 9, left_workspace 6 |
| all | 1175 of 5000 (23.5%) | 43.3% | 11.2% | 509 / 430 | overshot 179, stalled_short 109, pushed_off_line 102, near_miss 96, out_of_time 13, left_workspace 10 |

Over all policies the block first tilts at a median of step 13 of 100, 5.4 cm from the target; in 88.8% of tipped failures it tipped while still outside the threshold. Per setup, tip rate against failure rate: Spearman rho +0.63 (p = 1.9e-23). 49 setups never tip, 40 tip for at least half the policies.

| Slenderness (half height / smaller half width) | Setups | Tip rate | Failure rate |
| --- | --- | --- | --- |
| at most 1 | 65 | 4.7% | 12.1% |
| 1 to 1.25 | 72 | 15.2% | 13.9% |
| above 1.25 | 63 | 52.4% | 31.2% |

## Which setups fail

Over 25 policies: 32 of 200 setups never fail, 89 fail for 1 to 4 policies, 19 fail for at least half, 0 fail for all. The setups failing for at least half hold 30.8% of all failures. Failure rate on the original 50: 20.1%; on the 150 new ones: 18.3%.

Failure rate of a setup (share of policies failing it) against its parameters. Thirds are of the 200 setups.

| Parameter | Mean, failed episodes | Mean, successful | Spearman rho | p | Failure rate: low third | mid | high third |
| --- | --- | --- | --- | --- | --- | --- | --- |
| slenderness | 1.263 | 1.111 | +0.38 | 2.5e-08 | 12.6% (<= 1) | 13.1% | 30.8% (>= 1.24) |
| mass | 0.07296 | 0.08751 | -0.33 | 2.5e-06 | 28.7% (<= 0.0661) | 11.4% | 16.5% (>= 0.106) |
| half_height | 0.01923 | 0.0179 | +0.29 | 2.3e-05 | 12.4% (<= 0.016) | 17.4% | 26.6% (>= 0.0203) |
| target_reach | 0.2558 | 0.238 | +0.26 | 0.00022 | 15.3% (<= 0.211) | 14.5% | 26.7% (>= 0.274) |
| push_outward | 0.004848 | -0.0156 | +0.26 | 0.00025 | 13.3% (<= -0.0528) | 18.1% | 25.0% (>= 0.0232) |
| half_width_min | 0.01578 | 0.01657 | -0.23 | 0.00082 | 24.4% (<= 0.0145) | 18.2% | 13.8% (>= 0.0179) |
| push_distance | 0.1049 | 0.09623 | +0.21 | 0.0028 | 14.9% (<= 0.0784) | 16.6% | 24.9% (>= 0.116) |
| target_abs_y | 0.07073 | 0.05904 | +0.21 | 0.0036 | 17.0% (<= 0.0384) | 13.5% | 26.0% (>= 0.0775) |
| target_x | 0.2419 | 0.2275 | +0.20 | 0.0046 | 17.4% (<= 0.197) | 12.9% | 26.2% (>= 0.264) |
| block_x | 0.229 | 0.2334 | -0.14 | 0.053 | 21.4% (<= 0.213) | 16.8% | 18.2% (>= 0.254) |
| block_reach | 0.2374 | 0.2416 | -0.13 | 0.059 | 21.3% (<= 0.222) | 17.3% | 17.8% (>= 0.258) |
| push_sideways | 0.07166 | 0.06465 | +0.13 | 0.073 | 17.1% (<= 0.0459) | 16.7% | 22.6% (>= 0.0783) |
| friction | 0.6762 | 0.6547 | +0.10 | 0.16 | 18.5% (<= 0.536) | 15.5% | 22.4% (>= 0.807) |
| face_angle_deg | 21.72 | 20.63 | +0.07 | 0.3 | 17.9% (<= 12.5) | 18.1% | 20.4% (>= 27) |
| block_abs_y | 0.05106 | 0.05214 | -0.04 | 0.61 | 20.1% (<= 0.0317) | 16.5% | 19.9% (>= 0.0646) |
| half_width_max | 0.02063 | 0.02084 | -0.02 | 0.76 | 21.2% (<= 0.0195) | 14.1% | 21.3% (>= 0.0228) |

Setups that fail for at least half the policies (lengths in cm, mass in g):

| Setup | Fails | manual | oneshot | video_rev4 | Categories | Median final | Push | Outward | Block reach | Target reach | Mass | Friction | Half h | Half w min | Slender | Tipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 57 | 80.0% | 4/5 | 8/10 | 8/10 | left_workspace 10, tipped 5, overshot 4, pushed_off_line 1 | 20.3 | 7.9 | +2.6 | 23.6 | 27.2 | 21 | 0.35 | 2.03 | 1.33 | 1.52 | 36.0% |
| 139 | 76.0% | 4/5 | 8/10 | 7/10 | tipped 10, out_of_time 4, stalled_short 4, never_moved 1 | 3.9 | 11.0 | +10.7 | 23.1 | 33.9 | 66 | 0.98 | 2.35 | 1.86 | 1.26 | 56.0% |
| 17 | 72.0% | 5/5 | 7/10 | 6/10 | tipped 13, stalled_short 2, never_moved 2, pushed_off_line 1 | 5.7 | 13.3 | +11.2 | 21.0 | 33.0 | 36 | 0.86 | 2.28 | 1.53 | 1.50 | 64.0% |
| 31 | 72.0% | 4/5 | 6/10 | 8/10 | tipped 5, left_workspace 5, overshot 4, pushed_off_line 2, near_miss 1, never_moved 1 | 6.9 | 14.0 | +4.4 | 24.2 | 31.5 | 38 | 0.38 | 1.69 | 1.26 | 1.34 | 40.0% |
| 34 | 72.0% | 4/5 | 8/10 | 6/10 | tipped 18 | 3.1 | 12.5 | -4.1 | 23.4 | 22.6 | 71 | 0.87 | 2.47 | 1.28 | 1.93 | 100.0% |
| 70 | 68.0% | 4/5 | 8/10 | 5/10 | tipped 12, stalled_short 2, pushed_off_line 1, never_moved 1, overshot 1 | 3.0 | 13.6 | +9.6 | 22.0 | 33.0 | 144 | 0.94 | 2.28 | 1.42 | 1.60 | 72.0% |
| 20 | 64.0% | 3/5 | 8/10 | 5/10 | tipped 10, stalled_short 3, never_moved 2, out_of_time 1 | 3.7 | 13.7 | +12.8 | 17.1 | 30.3 | 107 | 0.48 | 2.18 | 1.32 | 1.65 | 64.0% |
| 100 | 60.0% | 4/5 | 7/10 | 4/10 | tipped 12, near_miss 1, stalled_short 1, pushed_off_line 1 | 3.7 | 14.6 | -2.4 | 27.4 | 28.9 | 35 | 0.52 | 2.16 | 1.41 | 1.53 | 68.0% |
| 71 | 56.0% | 5/5 | 4/10 | 5/10 | tipped 13, never_moved 1 | 2.0 | 9.2 | +9.1 | 18.9 | 28.0 | 51 | 1.00 | 1.94 | 1.39 | 1.40 | 92.0% |
| 145 | 56.0% | 5/5 | 5/10 | 4/10 | tipped 10, stalled_short 2, out_of_time 2 | 3.3 | 14.8 | +9.4 | 19.3 | 30.9 | 112 | 0.92 | 2.18 | 1.27 | 1.72 | 76.0% |
| 174 | 56.0% | 2/5 | 5/10 | 7/10 | overshot 4, left_workspace 4, out_of_time 3, pushed_off_line 3 | 7.1 | 12.9 | -12.3 | 30.8 | 18.8 | 20 | 0.37 | 1.38 | 2.46 | 0.56 | 0.0% |
| 179 | 56.0% | 3/5 | 4/10 | 7/10 | tipped 13, stalled_short 1 | 2.6 | 9.8 | -0.2 | 16.8 | 19.3 | 75 | 0.77 | 2.47 | 1.59 | 1.55 | 96.0% |
| 85 | 56.0% | 5/5 | 5/10 | 4/10 | tipped 14 | 2.3 | 12.7 | +2.3 | 20.4 | 26.0 | 120 | 0.76 | 2.15 | 1.26 | 1.70 | 96.0% |
| 84 | 52.0% | 3/5 | 4/10 | 6/10 | overshot 8, left_workspace 2, tipped 2, pushed_off_line 1 | 5.7 | 5.5 | +2.5 | 27.6 | 30.5 | 39 | 0.31 | 1.68 | 1.54 | 1.09 | 16.0% |
| 95 | 52.0% | 4/5 | 5/10 | 4/10 | tipped 11, out_of_time 1, stalled_short 1 | 2.2 | 14.1 | +2.0 | 26.6 | 31.8 | 127 | 0.96 | 2.36 | 1.50 | 1.57 | 92.0% |
| 88 | 52.0% | 3/5 | 8/10 | 2/10 | overshot 7, tipped 3, never_moved 2, left_workspace 1 | 2.6 | 13.0 | +7.7 | 20.2 | 29.8 | 35 | 0.31 | 1.32 | 1.26 | 1.05 | 20.0% |
| 150 | 52.0% | 3/5 | 4/10 | 6/10 | tipped 12, stalled_short 1 | 2.6 | 13.5 | +13.5 | 17.8 | 31.3 | 134 | 0.99 | 2.07 | 1.35 | 1.54 | 80.0% |
| 166 | 52.0% | 3/5 | 6/10 | 4/10 | tipped 13 | 2.1 | 9.6 | +2.6 | 22.9 | 27.1 | 34 | 0.92 | 1.73 | 1.32 | 1.31 | 92.0% |
| 35 | 52.0% | 3/5 | 6/10 | 4/10 | left_workspace 4, overshot 3, pushed_off_line 3, tipped 3 | 3.6 | 7.8 | +0.8 | 27.5 | 29.3 | 21 | 0.45 | 2.40 | 1.96 | 1.22 | 24.0% |
