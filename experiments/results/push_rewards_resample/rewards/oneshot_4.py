import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]
    joint_vel = state["joint_vel"]

    # 2D horizontal distance from block to target
    diff_goal = target_pos[:2] - block_pos[:2]
    dist_goal = float(np.linalg.norm(diff_goal))

    # Contact point behind the block relative to the goal direction
    dir_to_target = diff_goal / (dist_goal + 1e-6)
    push_offset = float(np.maximum(block_size[0], block_size[1])) + 0.015
    contact_xy = block_pos[:2] - dir_to_target * push_offset
    contact_target = np.array([contact_xy[0], contact_xy[1], block_pos[2]])

    dist_ee_contact = float(np.linalg.norm(ee_pos - contact_target))

    # Shaping terms: reach behind the block and guide it towards the target
    reach_reward = 1.0 - math.tanh(8.0 * dist_ee_contact)
    goal_dist_reward = 3.0 * (1.0 - math.tanh(5.0 * dist_goal))

    # Displacement progress toward target
    prev_dist_goal = float(np.linalg.norm(target_pos[:2] - prev_block_pos[:2]))
    progress_reward = 10.0 * (prev_dist_goal - dist_goal)

    # Success bonus matching the evaluation criteria (< 2 cm)
    success_bonus = 5.0 if dist_goal < 0.02 else 0.0

    # Smoothness regularizations
    action_penalty = -0.05 * float(np.sum(np.square(action)))
    vel_penalty = -0.002 * float(np.sum(np.square(joint_vel)))

    return {
        "reach": float(reach_reward),
        "goal_dist": float(goal_dist_reward),
        "progress": float(progress_reward),
        "success": float(success_bonus),
        "action_penalty": float(action_penalty),
        "vel_penalty": float(vel_penalty),
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
