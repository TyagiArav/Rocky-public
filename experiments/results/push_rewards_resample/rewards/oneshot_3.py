import math
import numpy as np


def components(state) -> dict[str, float]:
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    ee_pos = state["ee_pos"]
    prev_block_pos = state["prev_block_pos"]
    action = state["action"]

    # Block-to-target 2D distance
    block_to_target_xy = target_pos[:2] - block_pos[:2]
    d_block_target = float(np.linalg.norm(block_to_target_xy))

    # Unit vector pointing from target through the block (behind the block)
    if d_block_target > 1e-4:
        push_dir = (block_pos[:2] - target_pos[:2]) / d_block_target
    else:
        push_dir = np.zeros(2)

    # Pre-push / contact standoff point behind the block
    offset = float(state["block_size"][0] + 0.015)
    desired_ee_xy = block_pos[:2] + push_dir * offset
    desired_ee_z = max(float(block_pos[2]), 0.015)
    desired_ee = np.array([desired_ee_xy[0], desired_ee_xy[1], desired_ee_z])

    # End-effector tracking to the pushing position
    d_ee = float(np.linalg.norm(ee_pos - desired_ee))
    reach_reward = 2.0 * math.exp(-15.0 * d_ee)

    # Proximity of block to target
    dist_reward = 3.0 * math.exp(-8.0 * d_block_target)

    # Step-by-step progress towards the target
    prev_d_block_target = float(
        np.linalg.norm(target_pos[:2] - prev_block_pos[:2])
    )
    progress = 20.0 * float(
        np.clip(prev_d_block_target - d_block_target, -0.05, 0.05)
    )

    # Success threshold reward (within 2 cm tolerance)
    success_bonus = 5.0 if d_block_target < 0.02 else 0.0

    # Regularization
    action_penalty = -0.02 * float(np.sum(np.square(action)))
    table_penalty = -1.0 if float(ee_pos[2]) < 0.005 else 0.0

    return {
        "reach": reach_reward,
        "dist": dist_reward,
        "progress": progress,
        "success": success_bonus,
        "action_penalty": action_penalty,
        "table_penalty": table_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
