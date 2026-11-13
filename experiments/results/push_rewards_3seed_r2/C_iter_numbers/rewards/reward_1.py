import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal push vector and distance from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Target the gripper directly at the block's rear contact surface rather than hovering behind it
    contact_dist = float(min(block_size[0], block_size[1]))
    push_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * contact_dist,
            block_pos[1] - unit_push_dir[1] * contact_dist,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_push = float(np.linalg.norm(ee_pos - push_target))

    # Reaching term combining a broad tanh basin from afar with a sharp exponential peak at contact
    reach_reward = float(
        1.0 * (1.0 - math.tanh(10.0 * dist_ee_push))
        + 1.0 * math.exp(-30.0 * dist_ee_push)
    )

    # Continuous block-to-target shaping maintaining strong gradients across all distances
    dist_reward = float(3.5 * (1.0 - math.tanh(10.0 * dist_block_target)))

    # Step-to-step progress along the goal direction with amplified feedback
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress = prev_dist - dist_block_target
    progress_reward = float(np.clip(progress * 80.0, -1.5, 1.5))

    # Success bonus inside the 2 cm threshold that ramps up toward the exact target centre
    if dist_block_target < 0.02:
        success_reward = float(3.0 + 2.0 * (1.0 - dist_block_target / 0.02))
    else:
        success_reward = 0.0

    # Smooth control regularisation
    action_penalty = float(-0.03 * np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "dist": dist_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
