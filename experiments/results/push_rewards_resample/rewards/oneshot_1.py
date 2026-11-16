import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    prev_block_pos = state["prev_block_pos"]
    target_pos = state["target_pos"]
    action = state["action"]

    # 2D displacement from block to target
    to_target_xy = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(to_target_xy))

    if dist_block_target > 1e-4:
        dir_to_target = to_target_xy / dist_block_target
    else:
        dir_to_target = np.array([1.0, 0.0])

    # Pre-push position behind the block relative to target direction
    standoff = float(np.max(state["block_size"][:2])) + 0.015
    behind_pos = np.array(
        [
            block_pos[0] - dir_to_target[0] * standoff,
            block_pos[1] - dir_to_target[1] * standoff,
            block_pos[2],
        ]
    )

    # Gripper positioning: guide end-effector behind the block at table height
    dist_ee_behind = float(np.linalg.norm(ee_pos - behind_pos))
    reach_term = float(math.exp(-20.0 * dist_ee_behind))

    # Block progress: dense distance to target and step-to-step motion toward goal
    prev_dist = float(np.linalg.norm(target_pos[:2] - prev_block_pos[:2]))
    progress = prev_dist - dist_block_target
    progress_term = float(np.clip(progress * 40.0, -0.5, 1.0))

    target_term = float(math.exp(-12.0 * dist_block_target))

    # Success bonus when block is inside target radius
    success_bonus = 2.0 if dist_block_target < 0.02 else 0.0

    # Soft penalty when gripper pushes too hard into table or lifts too high
    table_pen = float(
        np.clip(0.005 - ee_pos[2], 0.0, 0.05) * 20.0
        + np.clip(ee_pos[2] - 0.12, 0.0, 0.1) * 5.0
    )

    # Smoothness regularisation
    action_penalty = float(0.01 * np.sum(np.square(action)))
    vel_penalty = float(0.001 * np.sum(np.square(state["joint_vel"])))

    return {
        "reach": reach_term,
        "progress": progress_term,
        "block_to_target": 2.0 * target_term,
        "success": success_bonus,
        "height_penalty": -table_pen,
        "action_penalty": -action_penalty,
        "vel_penalty": -vel_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
