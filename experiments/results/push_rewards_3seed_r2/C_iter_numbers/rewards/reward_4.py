import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal geometry from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Stand-off position behind the block along the push axis at block height
    margin = float(max(block_size[0], block_size[1])) + 0.015
    pre_push_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * margin,
            block_pos[1] - unit_push_dir[1] * margin,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_prepush = float(np.linalg.norm(ee_pos - pre_push_target))

    # Dense reaching term with a gentle decay rate to draw the gripper down from starting height
    reach_reward = float(1.5 * math.exp(-12.0 * dist_ee_prepush))

    # Dual-scale block-to-target shaping: broad pull from afar plus sharp gradient below 5 cm
    dist_reward = float(
        2.0 * math.exp(-8.0 * dist_block_target)
        + 2.0 * math.exp(-24.0 * dist_block_target)
    )

    # Step-to-step progress along the goal vector
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress = prev_dist - dist_block_target
    progress_reward = float(np.clip(progress * 35.0, -1.0, 1.0))

    # Target satisfaction and settling bonus: rewards keeping the block inside 2 cm and stationary
    block_speed = (
        float(np.linalg.norm(block_pos[:2] - prev_block_pos[:2])) / 0.05
    )
    if dist_block_target < 0.02:
        success_reward = float(4.0 + 1.0 * math.exp(-15.0 * block_speed))
    else:
        success_reward = 0.0

    # Smooth control regularisation
    action_penalty = float(-0.04 * np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "dist": dist_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
