import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal displacement and distance from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    if dist_block_target > 1e-5:
        unit_push_dir = vec_block_target / dist_block_target
    else:
        unit_push_dir = np.array([1.0, 0.0], dtype=np.float64)

    # Tight standoff position directly behind the block contact face
    # Reducing margin from 15 mm to 8 mm prevents penalizing the gripper when in contact
    margin = float(max(block_size[0], block_size[1])) + 0.008
    pre_push_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * margin,
            block_pos[1] - unit_push_dir[1] * margin,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_prepush = float(np.linalg.norm(ee_pos - pre_push_target))

    # Dense reaching term guiding the gripper into pushing alignment behind the block
    reach_reward = 1.5 * math.exp(-15.0 * dist_ee_prepush)

    # Dual-scale shaping: broad pull across the table plus steep gradient within 4 cm
    # to overcome static friction and prevent premature stopping before the 2 cm boundary
    push_shaping = 3.0 * math.exp(-12.0 * dist_block_target) + 2.0 * math.exp(
        -35.0 * dist_block_target
    )

    # One-sided forward progress bonus; avoiding negative penalties prevents risk-averse stalling
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress = max(0.0, (prev_dist - dist_block_target) * 30.0)
    progress_reward = float(min(progress, 1.0))

    # Success threshold bonus for reaching within 2 cm of the target
    success_reward = 5.0 if dist_block_target < 0.02 else 0.0

    # Mild action penalty for smooth control
    action_penalty = -0.04 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
