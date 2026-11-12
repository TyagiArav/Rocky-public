import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal distance and direction from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Gripper target positioned on the pushing face of the block
    contact_offset = float(max(block_size[0], block_size[1]))
    push_contact_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * contact_offset,
            block_pos[1] - unit_push_dir[1] * contact_offset,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_push = float(np.linalg.norm(ee_pos - push_contact_target))

    # Steer gripper to the push contact position
    reach_reward = 1.5 * math.exp(-15.0 * dist_ee_push)

    # Continuous global shaping towards the target
    push_shaping = 2.5 * math.exp(-10.0 * dist_block_target)

    # High-gradient precision shaping within 5 cm to overcome resistance near the goal
    precision_reward = 1.5 * max(0.0, 1.0 - dist_block_target / 0.05)

    # Step-to-step progress along the goal direction
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(np.clip(50.0 * (prev_dist - dist_block_target), -1.0, 1.0))

    # Smooth goal satisfaction bonus that rewards centering inside the 2 cm boundary
    if dist_block_target < 0.02:
        success_reward = 2.5 + 1.5 * (1.0 - dist_block_target / 0.02)
    else:
        success_reward = 0.0

    # Mild action penalty allowing fine final adjustments
    action_penalty = -0.02 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "precision": precision_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
