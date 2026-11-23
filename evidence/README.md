# Evidence

Videos of trained policies in the MuJoCo simulation (no hardware). Left: front camera. Right: overhead camera.
Red object, green target marker. Success is the fixed check: object centre within 2 cm of the target on the last step.
Setups are held-out ones the policy never trained on, taken in order. A folder that shows only successes says so,
with how many setups were run to find them; the measured success rates are in `experiments/results/`.

Recorded with `uv run python -m rocky.learn.record` (see the module docstring).

## Box skill (push_block)

The library's box skill: 86% on 200 held-out setups, trained 1M steps at the 1.0 rad/s speed cap with the Gemini video-revised reward.

Policy: `runs/curiosity/push_block_seed0_1000000/policy.zip`. Showing successful episodes only: 4 of the first 5 setups succeeded.

| Video | Setup | Result | Start distance | Final distance | Final tilt | Object half-size (cm) | Mass | Friction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [setup_000_success.mp4](videos/01_box_skill/setup_000_success.mp4) | 0 | success | 7.8 cm | 0.27 cm | 0 deg | 1.8 x 1.7 x 2.5 | 20 g | 0.62 |
| [setup_001_success.mp4](videos/01_box_skill/setup_001_success.mp4) | 1 | success | 12.7 cm | 0.4 cm | 0 deg | 1.8 x 2.2 x 2.0 | 87 g | 0.74 |
| [setup_002_success.mp4](videos/01_box_skill/setup_002_success.mp4) | 2 | success | 14.1 cm | 0.87 cm | 0 deg | 1.8 x 2.4 x 1.6 | 144 g | 0.58 |
| [setup_004_success.mp4](videos/01_box_skill/setup_004_success.mp4) | 4 | success | 7.3 cm | 0.49 cm | 0 deg | 1.6 x 1.6 x 1.9 | 28 g | 0.83 |

## Can, pushed by the box skill

The box skill used on the can with no further training: 59% on 200 held-out setups, one point under the 60% gate. It tips the can in about half the episodes; these are episodes that still ended on the target.

Policy: `runs/curiosity/push_block_seed0_1000000/policy.zip`. Showing successful episodes only: 4 of the first 6 setups succeeded.

| Video | Setup | Result | Start distance | Final distance | Final tilt | Object half-size (cm) | Mass | Friction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [setup_001_success.mp4](videos/02_can_with_box_skill/setup_001_success.mp4) | 1 | success | 12.7 cm | 1.83 cm | 90 deg | 1.9 x 1.9 x 3.0 | 87 g | 0.74 |
| [setup_002_success.mp4](videos/02_can_with_box_skill/setup_002_success.mp4) | 2 | success | 14.1 cm | 0.51 cm | 90 deg | 1.9 x 1.9 x 2.4 | 144 g | 0.58 |
| [setup_003_success.mp4](videos/02_can_with_box_skill/setup_003_success.mp4) | 3 | success | 8.6 cm | 1.24 cm | 0 deg | 2.4 x 2.4 x 3.1 | 110 g | 1.0 |
| [setup_005_success.mp4](videos/02_can_with_box_skill/setup_005_success.mp4) | 5 | success | 10.8 cm | 0.15 cm | 0 deg | 2.0 x 2.0 x 2.4 | 95 g | 0.57 |

## Can, trained from scratch (2M steps)

Trained on the can from random weights for 2M steps with the same reward as the box skill: 56% on 200 held-out setups, not registered.

Policy: `runs/curiosity/push_blue_cylinder_seed0_2000000/policy.zip`. Showing successful episodes only: 4 of the first 5 setups succeeded.

| Video | Setup | Result | Start distance | Final distance | Final tilt | Object half-size (cm) | Mass | Friction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [setup_000_success.mp4](videos/03_can_from_scratch/setup_000_success.mp4) | 0 | success | 7.8 cm | 0.58 cm | 90 deg | 1.8 x 1.8 x 3.7 | 20 g | 0.62 |
| [setup_002_success.mp4](videos/03_can_from_scratch/setup_002_success.mp4) | 2 | success | 14.1 cm | 0.45 cm | 0 deg | 1.9 x 1.9 x 2.4 | 144 g | 0.58 |
| [setup_003_success.mp4](videos/03_can_from_scratch/setup_003_success.mp4) | 3 | success | 8.6 cm | 0.6 cm | 0 deg | 2.4 x 2.4 x 3.1 | 110 g | 1.0 |
| [setup_004_success.mp4](videos/03_can_from_scratch/setup_004_success.mp4) | 4 | success | 7.3 cm | 1.28 cm | 0 deg | 1.6 x 1.6 x 2.8 | 28 g | 0.83 |

## Can, revised reward (push_blue_cylinder)

Can skill trained from scratch for 2M steps (seed 0) with the second reward revision: 67% on 200 held-out setups, registered.

Policy: `data/skills/push_blue_cylinder/policy.zip`. Showing successful episodes only: 4 of the first 7 setups succeeded.

| Video | Setup | Result | Start distance | Final distance | Final tilt | Object half-size (cm) | Mass | Friction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [setup_002_success.mp4](videos/04_can_revised_reward/setup_002_success.mp4) | 2 | success | 14.1 cm | 1.26 cm | 0 deg | 1.9 x 1.9 x 2.4 | 144 g | 0.58 |
| [setup_003_success.mp4](videos/04_can_revised_reward/setup_003_success.mp4) | 3 | success | 8.6 cm | 1.1 cm | 0 deg | 2.4 x 2.4 x 3.1 | 110 g | 1.0 |
| [setup_005_success.mp4](videos/04_can_revised_reward/setup_005_success.mp4) | 5 | success | 10.8 cm | 0.34 cm | 0 deg | 2.0 x 2.0 x 2.4 | 95 g | 0.57 |
| [setup_006_success.mp4](videos/04_can_revised_reward/setup_006_success.mp4) | 6 | success | 7.2 cm | 0.58 cm | 0 deg | 2.2 x 2.2 x 2.7 | 91 g | 0.7 |

## EC518 A: hand-written reward

Class experiment, seed 0, 1M steps, 1.5 rad/s speed cap. Hand-written reward: 71% mean on 200 setups over 5 seeds.

Policy: `runs/push_rewards_3seed/A_manual/seed0/policy.zip`. Showing successful episodes only: 4 of the first 4 setups succeeded.

| Video | Setup | Result | Start distance | Final distance | Final tilt | Object half-size (cm) | Mass | Friction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [setup_000_success.mp4](videos/10_ec518_manual_reward/setup_000_success.mp4) | 0 | success | 7.8 cm | 0.47 cm | 90 deg | 1.6 x 1.5 x 2.5 | 20 g | 0.62 |
| [setup_001_success.mp4](videos/10_ec518_manual_reward/setup_001_success.mp4) | 1 | success | 12.7 cm | 1.09 cm | 0 deg | 1.7 x 2.1 x 1.9 | 87 g | 0.74 |
| [setup_002_success.mp4](videos/10_ec518_manual_reward/setup_002_success.mp4) | 2 | success | 14.1 cm | 0.57 cm | 0 deg | 1.6 x 2.3 x 1.4 | 144 g | 0.58 |
| [setup_003_success.mp4](videos/10_ec518_manual_reward/setup_003_success.mp4) | 3 | success | 8.6 cm | 1.06 cm | 0 deg | 2.3 x 2.1 x 2.0 | 110 g | 1.0 |

## EC518 B: one-shot Gemini reward

Class experiment, seed 0. Reward written by Gemini in one call: 81% mean on 200 setups over 10 seeds.

Policy: `runs/push_rewards_3seed/B_oneshot/seed0/policy.zip`. Showing successful episodes only: 4 of the first 5 setups succeeded.

| Video | Setup | Result | Start distance | Final distance | Final tilt | Object half-size (cm) | Mass | Friction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [setup_001_success.mp4](videos/11_ec518_oneshot_reward/setup_001_success.mp4) | 1 | success | 12.7 cm | 1.05 cm | 0 deg | 1.7 x 2.1 x 1.9 | 87 g | 0.74 |
| [setup_002_success.mp4](videos/11_ec518_oneshot_reward/setup_002_success.mp4) | 2 | success | 14.1 cm | 1.41 cm | 0 deg | 1.6 x 2.3 x 1.4 | 144 g | 0.58 |
| [setup_003_success.mp4](videos/11_ec518_oneshot_reward/setup_003_success.mp4) | 3 | success | 8.6 cm | 1.13 cm | 0 deg | 2.3 x 2.1 x 2.0 | 110 g | 1.0 |
| [setup_004_success.mp4](videos/11_ec518_oneshot_reward/setup_004_success.mp4) | 4 | success | 7.3 cm | 0.77 cm | 0 deg | 1.3 x 1.4 x 1.7 | 28 g | 0.83 |

## EC518 D: Gemini reward revised with video

Class experiment, seed 0. Reward after four Gemini revisions that saw failure videos: 87% mean on 200 setups over 10 seeds.

Policy: `runs/push_rewards_3seed/D_iter_video/seed0/policy.zip`. Showing successful episodes only: 4 of the first 4 setups succeeded.

| Video | Setup | Result | Start distance | Final distance | Final tilt | Object half-size (cm) | Mass | Friction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [setup_000_success.mp4](videos/12_ec518_video_revised_reward/setup_000_success.mp4) | 0 | success | 7.8 cm | 0.9 cm | 90 deg | 1.6 x 1.5 x 2.5 | 20 g | 0.62 |
| [setup_001_success.mp4](videos/12_ec518_video_revised_reward/setup_001_success.mp4) | 1 | success | 12.7 cm | 1.27 cm | 0 deg | 1.7 x 2.1 x 1.9 | 87 g | 0.74 |
| [setup_002_success.mp4](videos/12_ec518_video_revised_reward/setup_002_success.mp4) | 2 | success | 14.1 cm | 0.21 cm | 0 deg | 1.6 x 2.3 x 1.4 | 144 g | 0.58 |
| [setup_003_success.mp4](videos/12_ec518_video_revised_reward/setup_003_success.mp4) | 3 | success | 8.6 cm | 0.95 cm | 0 deg | 2.3 x 2.1 x 2.0 | 110 g | 1.0 |
