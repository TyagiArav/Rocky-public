import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal direction from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Push contact position just behind the block surface along the push axis
    block_radius = float(np.mean(block_size[:2]))
    contact_offset = block_radius + 0.005
    push_xy = block_pos[:2] - unit_push_dir * contact_offset

    # Keep gripper raised above the block while approaching horizontally,
    # then descend to block height once aligned behind it to prevent premature collisions
    dist_xy = float(np.linalg.norm(ee_pos[:2] - push_xy))
    clearance_z = float(block_pos[2] + 0.04 * np.clip(dist_xy / 0.04, 0.0, 1.0))
    target_ee = np.array([push_xy[0], push_xy[1], clearance_z], dtype=np.float64)
    dist_ee = float(np.linalg.norm(ee_pos - target_ee))

    # Dense reaching term with a broad basin of attraction
    reach_reward = 2.0 * math.exp(-10.0 * dist_ee)

    # Proximity shaping for moving the block toward the target
    push_reward = 3.0 * math.exp(-10.0 * dist_block_target)

    # Immediate differential progress bonus along the goal vector
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(np.clip((prev_dist - dist_block_target) * 50.0, -0.5, 1.5))

    # Bonus when the block reaches within the 2 cm success threshold
    success_reward = 5.0 if dist_block_target < 0.02 else 0.0

    # Gentle action regularization
    action_penalty = -0.02 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
