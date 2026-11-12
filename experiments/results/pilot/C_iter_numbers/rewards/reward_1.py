import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    action = state["action"]

    # 2D horizontal vector and distance from block to target
    vec_bt = target_pos[:2] - block_pos[:2]
    dist_bt = float(np.linalg.norm(vec_bt))
    unit_push_dir = vec_bt / (dist_bt + 1e-6)

    # Push contact target slightly behind block center along the push line
    # Aiming slightly inside the rear face drives the gripper into contact
    push_offset = 0.012
    ee_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * push_offset,
            block_pos[1] - unit_push_dir[1] * push_offset,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_push = float(np.linalg.norm(ee_pos - ee_target))

    # Dense reaching reward to guide gripper to the rear of the block
    reach_reward = 1.5 * math.exp(-20.0 * dist_ee_push)

    # Linear distance shaping provides a steady gradient over the full 5-15 cm range
    linear_dist_reward = 3.0 * float(np.clip(1.0 - dist_bt / 0.15, 0.0, 1.0))

    # High-precision shaping near the target point
    near_target_reward = 2.0 * math.exp(-30.0 * dist_bt)

    # Step-to-step displacement toward target to reward active pushing
    prev_dist_bt = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress = float(np.clip((prev_dist_bt - dist_bt) * 50.0, -0.5, 1.0))

    # Success bonus inside the 2 cm threshold
    success_reward = 5.0 if dist_bt < 0.02 else 0.0

    # Gentle action regularization
    action_penalty = -0.02 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "dist_linear": linear_dist_reward,
        "dist_near": near_target_reward,
        "progress": progress,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
