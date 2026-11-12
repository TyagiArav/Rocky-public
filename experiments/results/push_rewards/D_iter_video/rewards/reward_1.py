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

    # Push contact spot on the rear face of the block
    contact_offset = float(max(block_size[0], block_size[1])) + 0.005
    push_spot = np.array(
        [
            block_pos[0] - unit_push_dir[0] * contact_offset,
            block_pos[1] - unit_push_dir[1] * contact_offset,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_push_spot = float(np.linalg.norm(ee_pos - push_spot))

    # Dense reach reward to bring gripper to the rear push spot
    reach_reward = 1.5 * math.exp(-15.0 * dist_ee_push_spot)

    # Multi-scale proximity shaping: coarse guidance from afar, sharp gradient near goal
    push_coarse = 1.5 * math.exp(-10.0 * dist_block_target)
    push_fine = 2.5 * math.exp(-40.0 * dist_block_target)

    # Block speed (m/s) over the last 0.05s control step
    block_speed = (
        float(np.linalg.norm(block_pos[:2] - prev_block_pos[:2])) / 0.05
    )

    # Target satisfaction and settling bonus within the 2 cm radius
    if dist_block_target < 0.02:
        success_reward = 3.0
        settle_reward = 1.5 * math.exp(-20.0 * block_speed)
    else:
        success_reward = 0.0
        settle_reward = 0.0

    # Smooth control regularization
    action_penalty = -0.05 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push_coarse": push_coarse,
        "push_fine": push_fine,
        "success": success_reward,
        "settle": settle_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
