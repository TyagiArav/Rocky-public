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

    # Stand-off position behind the block along the push direction
    diag_radius = float(np.linalg.norm(block_size[:2]))
    margin = diag_radius + 0.012
    pre_push_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * margin,
            block_pos[1] - unit_push_dir[1] * margin,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_prepush = float(np.linalg.norm(ee_pos - pre_push_target))

    # Dense reaching reward; grants full value once the block reaches the target
    # so the arm does not chase a flipping pre-push point or push the block out
    if dist_block_target < 0.02:
        reach_reward = 1.5
    else:
        reach_reward = 1.5 * math.exp(-15.0 * dist_ee_prepush)

    # Global push shaping towards the goal
    push_shaping = 3.0 * math.exp(-12.0 * dist_block_target)

    # Smooth precision basin that creates a steep gradient between 4 cm and 0 cm,
    # overcoming the action penalty that previously stalled the block just outside 2 cm
    near_target = 3.0 * math.exp(-((dist_block_target / 0.03) ** 2))

    # Step-to-step progress along the push vector
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(
        np.clip((prev_dist - dist_block_target) * 50.0, -1.0, 1.0)
    )

    # Fixed threshold success bonus
    success_reward = 5.0 if dist_block_target < 0.02 else 0.0

    # Smooth control regularization
    action_penalty = -0.05 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "near_target": near_target,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
