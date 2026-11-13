import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal distance and direction from block centre to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))

    in_goal = dist_block_target < 0.02

    if in_goal:
        # Freeze reaching and push shaping at their maxima to eliminate directional
        # singularities and push gradients that cause the arm to overshoot the target
        reach_reward = 1.5
        push_reward = 3.0
        progress_reward = 0.0
        success_reward = 5.0
    else:
        unit_push = vec_block_target / (dist_block_target + 1e-6)
        half_block = float(max(block_size[0], block_size[1]))

        # Define approach segment behind the block from 2 cm standoff to the rear contact surface
        standoff_pos = np.array(
            [
                block_pos[0] - unit_push[0] * (half_block + 0.02),
                block_pos[1] - unit_push[1] * (half_block + 0.02),
                block_pos[2],
            ],
            dtype=np.float64,
        )

        # Distance from ee_pos to the line segment between standoff and contact surface
        vec_standoff_ee = ee_pos[:2] - standoff_pos[:2]
        proj = float(np.dot(vec_standoff_ee, unit_push))
        proj_clamped = max(0.0, min(0.02, proj))
        closest_xy = standoff_pos[:2] + proj_clamped * unit_push

        dx = ee_pos[0] - closest_xy[0]
        dy = ee_pos[1] - closest_xy[1]
        dz = ee_pos[2] - block_pos[2]
        dist_ee_push_zone = math.sqrt(dx * dx + dy * dy + dz * dz)

        reach_reward = 1.5 * math.exp(-15.0 * dist_ee_push_zone)

        # Exponential push shaping that plateaus within the safe 1.5 cm zone inside the 2 cm target
        effective_dist = max(0.0, dist_block_target - 0.015)
        push_reward = 3.0 * math.exp(-12.0 * effective_dist)

        # Step-to-step progress along the goal direction
        prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
        progress_reward = float(
            np.clip((prev_dist - dist_block_target) * 25.0, -0.5, 0.5)
        )

        success_reward = 0.0

    action_penalty = -0.05 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
