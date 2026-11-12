import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal distance from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))

    # Pre-push stand-off margin behind the block
    margin = float(max(block_size[0], block_size[1])) + 0.012

    # Handle reaching and success based on whether the goal threshold is met
    if dist_block_target < 0.02:
        # Full reaching credit once at goal to avoid waypoint flipping and destabilizing the block
        reach_reward = 1.5
        # Strong success reward with an inward centering gradient toward the exact target
        success_reward = 4.5 + 2.0 * (1.0 - dist_block_target / 0.02)
    else:
        unit_push_dir = vec_block_target / (dist_block_target + 1e-6)
        pre_push_target = np.array(
            [
                block_pos[0] - unit_push_dir[0] * margin,
                block_pos[1] - unit_push_dir[1] * margin,
                block_pos[2],
            ],
            dtype=np.float64,
        )
        dist_ee_prepush = float(np.linalg.norm(ee_pos - pre_push_target))
        reach_reward = 1.5 * math.exp(-15.0 * dist_ee_prepush)
        success_reward = 0.0

    # Global continuous shaping toward the target
    push_shaping = 3.0 * math.exp(-12.0 * dist_block_target)

    # Step-to-step progress along the goal direction
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(
        np.clip((prev_dist - dist_block_target) * 25.0, -1.0, 1.0)
    )

    # Damped action penalty discouraging chatter and settling the arm at the goal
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
