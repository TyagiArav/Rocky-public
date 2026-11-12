import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # True 3D distance to match the evaluation success check
    dist_block_target = float(np.linalg.norm(block_pos - target_pos))

    # Horizontal push alignment direction
    vec_block_target_xy = target_pos[:2] - block_pos[:2]
    dist_xy = float(np.linalg.norm(vec_block_target_xy))
    unit_push_dir = vec_block_target_xy / (dist_xy + 1e-6)

    # Stand-off position behind the block along the horizontal push axis at block height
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

    # Reaching term with broader gradient basin to guide gripper behind block early
    reach_reward = 1.5 * math.exp(-12.0 * dist_ee_prepush)

    # Continuous global proximity shaping pulling block to target
    push_shaping = 3.0 * math.exp(-12.0 * dist_block_target)

    # 3D step-to-step progress along the goal direction
    prev_dist = float(np.linalg.norm(prev_block_pos - target_pos))
    progress = np.clip((prev_dist - dist_block_target) * 25.0, -1.0, 1.0)
    progress_reward = float(progress)

    # Strong success reward with an inward gradient to push past the 2 cm boundary
    if dist_block_target < 0.02:
        success_reward = 4.0 + 2.0 * (1.0 - dist_block_target / 0.02)
    else:
        success_reward = 0.0

    # Smooth action regularization discouraging sudden jolts near goal
    action_penalty = -0.05 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
