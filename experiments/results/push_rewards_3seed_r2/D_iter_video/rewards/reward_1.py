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
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Contact point on the rear surface of the block (no extra air gap margin)
    block_radius = float(np.mean(block_size[:2]))
    push_contact_pos = np.array(
        [
            block_pos[0] - unit_push_dir[0] * block_radius,
            block_pos[1] - unit_push_dir[1] * block_radius,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_contact = float(np.linalg.norm(ee_pos - push_contact_pos))

    # Reaching reward: guides gripper to the rear contact surface without penalizing contact
    reach_reward = 1.5 * math.exp(-15.0 * dist_ee_contact)

    # Broad approach shaping plus a sharp precision basin around the 2 cm goal
    push_shaping = 2.5 * math.exp(-10.0 * dist_block_target)
    precision_reward = 2.5 * math.exp(-((dist_block_target / 0.03) ** 2))

    # Step-to-step velocity towards target
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_speed = (prev_dist - dist_block_target) / 0.05
    progress_reward = float(np.clip(progress_speed * 5.0, -1.0, 1.0))

    # Bonus for being inside the 2 cm threshold and settling to rest
    block_speed = float(np.linalg.norm(block_pos[:2] - prev_block_pos[:2])) / 0.05
    if dist_block_target < 0.02:
        success_reward = 2.0
        settle_reward = 1.0 * math.exp(-20.0 * block_speed)
    else:
        success_reward = 0.0
        settle_reward = 0.0

    action_penalty = -0.05 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "precision": precision_reward,
        "progress": progress_reward,
        "success": success_reward,
        "settle": settle_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
