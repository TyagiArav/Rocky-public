import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal displacement and direction from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_target = vec_block_target / (dist_block_target + 1e-6)

    # Place target EE position directly at the block's rear contact surface
    contact_dist = float(min(max(block_size[0], block_size[1]), 0.025))
    ee_target = np.array(
        [
            block_pos[0] - unit_target[0] * contact_dist,
            block_pos[1] - unit_target[1] * contact_dist,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_target = float(np.linalg.norm(ee_pos - ee_target))

    # Dense reaching reward that remains satisfied while actively pushing the block
    reach_reward = 1.5 * math.exp(-25.0 * dist_ee_target)

    # Smooth global progress shaping towards the target
    dist_shaping = 2.5 * (1.0 - math.tanh(5.0 * dist_block_target))

    # Sharp local gradient within the 0 to 4 cm zone to guide precise placement
    near_target_reward = 1.5 * math.exp(-dist_block_target / 0.02)

    # Step-to-step progress along the goal direction
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(
        np.clip((prev_dist - dist_block_target) * 50.0, -0.5, 0.5)
    )

    # Target satisfaction bonus for reaching the 2 cm threshold
    success_reward = 3.5 if dist_block_target < 0.02 else 0.0

    # Smooth control regularization
    action_penalty = -0.02 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "dist": dist_shaping,
        "near_target": near_target_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
