import math
import numpy as np


def components(state: dict[str, np.ndarray]) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    joint_vel = state["joint_vel"]
    action = state["action"]

    # 2D horizontal vector and distance from block to target
    vec_block_to_target = target_pos[:2] - block_pos[:2]
    d_block_target = float(np.linalg.norm(vec_block_to_target))
    dir_block_to_target = vec_block_to_target / (d_block_target + 1e-6)

    # Desired gripper position: directly behind the block along push direction
    contact_offset = 0.025
    desired_ee_xy = block_pos[:2] - dir_block_to_target * contact_offset
    desired_ee_z = block_pos[2]
    desired_ee = np.array([desired_ee_xy[0], desired_ee_xy[1], desired_ee_z])

    # Gripper reaching and alignment reward
    d_ee_contact = float(np.linalg.norm(ee_pos - desired_ee))
    r_reach = float(np.exp(-12.0 * d_ee_contact))

    # Dense distance reward for block approaching target
    r_dist = float(1.0 - math.tanh(6.0 * d_block_target))

    # Velocity-based progress towards the target
    prev_d = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    r_progress = float(np.clip(25.0 * (prev_d - d_block_target), -0.5, 0.5))

    # Near-target shaping and terminal stabilization
    r_success = 0.0
    if d_block_target < 0.02:
        speed_pen = float(np.exp(-2.0 * np.linalg.norm(joint_vel)))
        r_success = 3.0 + 1.0 * speed_pen

    # Regularization to promote smooth movements
    r_ctrl = float(-0.01 * np.sum(np.square(action)))

    return {
        "reach": r_reach,
        "dist": r_dist,
        "progress": r_progress,
        "success": r_success,
        "ctrl": r_ctrl,
    }


def reward(state: dict[str, np.ndarray]) -> float:
    return float(sum(components(state).values()))
