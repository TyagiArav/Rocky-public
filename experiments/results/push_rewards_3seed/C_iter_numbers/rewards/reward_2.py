import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Direction and distance from block to target in the horizontal plane
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Standoff position behind the block along the push axis at block height
    half_block = float(max(block_size[0], block_size[1]))
    margin = half_block + 0.015
    pre_push_pos = np.array(
        [
            block_pos[0] - unit_push_dir[0] * margin,
            block_pos[1] - unit_push_dir[1] * margin,
            block_pos[2],
        ],
        dtype=np.float64,
    )

    # Decompose gripper position relative to pre-push position into push corridor coordinates
    delta = ee_pos - pre_push_pos
    delta_par = float(np.dot(delta[:2], unit_push_dir))
    delta_perp = delta[:2] - delta_par * unit_push_dir
    perp_error = float(np.linalg.norm(delta_perp))
    z_error = float(abs(ee_pos[2] - block_pos[2]))

    # Zero longitudinal penalty inside the corridor between pre-push standoff and block rear face
    if delta_par < 0.0:
        par_error = -delta_par
    elif delta_par > margin:
        par_error = delta_par - margin
    else:
        par_error = 0.0

    eff_reach_dist = math.sqrt(
        par_error * par_error + perp_error * perp_error + z_error * z_error
    )
    reach_reward = 1.5 * math.exp(-15.0 * eff_reach_dist)

    # Global exponential shaping towards target
    push_shaping = 2.5 * math.exp(-12.0 * dist_block_target)

    # Focused gradient inside the final 5 cm zone to pull the block into the 2 cm radius
    near_goal = 1.5 * math.exp(-dist_block_target / 0.025)

    # Per-step progress bonus along the goal vector
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(
        np.clip((prev_dist - dist_block_target) * 80.0, -0.5, 0.5)
    )

    # Success threshold satisfaction bonus (< 2 cm)
    success_reward = 4.0 if dist_block_target < 0.02 else 0.0

    # Smooth action penalty
    action_penalty = -0.04 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "near_goal": near_goal,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
