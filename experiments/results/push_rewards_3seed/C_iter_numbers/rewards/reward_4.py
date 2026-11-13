import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal displacement and distance from block centre to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Stand-off position directly behind the block along the push axis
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

    # Dense reaching reward guiding the gripper to descend cleanly behind the block
    reach_reward = 1.5 * math.exp(-15.0 * dist_ee_prepush)

    # Coarse exponential shaping across the table
    push_shaping = 2.5 * math.exp(-10.0 * dist_block_target)

    # Sharp local gradient in the 0 to 4 cm zone to overcome action penalty drag
    near_target_reward = 1.5 * math.exp(-dist_block_target / 0.02)

    # Step-to-step progress along the goal direction
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(
        np.clip((prev_dist - dist_block_target) * 30.0, -0.5, 0.5)
    )

    # Success threshold satisfaction bonus (< 2 cm)
    in_goal = dist_block_target < 0.02
    success_reward = 3.5 if in_goal else 0.0

    # Reward for settling the block at low velocity inside the target zone to prevent overshoot
    block_speed = (
        float(np.linalg.norm(block_pos[:2] - prev_block_pos[:2])) / 0.05
    )
    stop_reward = 1.0 * math.exp(-25.0 * block_speed) if in_goal else 0.0

    # Smooth action penalty calibrated to avoid deterring fine final adjustments
    action_penalty = -0.03 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "near_target": near_target_reward,
        "progress": progress_reward,
        "success": success_reward,
        "stop": stop_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
