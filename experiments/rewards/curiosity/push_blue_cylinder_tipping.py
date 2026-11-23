import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    block_quat = state["block_quat"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal displacement and distance from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    if dist_block_target > 1e-5:
        unit_push_dir = vec_block_target / dist_block_target
    else:
        unit_push_dir = np.array([1.0, 0.0], dtype=np.float64)

    # Standoff position behind the block along the push axis
    block_radius = float(max(block_size[0], block_size[1]))
    margin = block_radius + 0.016
    pre_push_xy = np.array(
        [
            block_pos[0] - unit_push_dir[0] * margin,
            block_pos[1] - unit_push_dir[1] * margin,
        ],
        dtype=np.float64,
    )
    horiz_dist = float(np.linalg.norm(ee_pos[:2] - pre_push_xy))

    # Aim low on the cylinder to minimize overturning torque about the base
    push_z = float(np.clip(0.6 * block_size[2], 0.015, 0.025))
    z_clearance = 0.03 * math.tanh(horiz_dist / 0.03)
    pre_push_target = np.array(
        [pre_push_xy[0], pre_push_xy[1], push_z + z_clearance],
        dtype=np.float64,
    )
    dist_ee_prepush = float(np.linalg.norm(ee_pos - pre_push_target))

    # Uprightness factor based on vertical cylinder axis and resting height
    cos_tilt = float(1.0 - 2.0 * (block_quat[1] ** 2 + block_quat[2] ** 2))
    height_err = float(abs(block_pos[2] - target_pos[2]))
    tilt_ok = float(np.clip((cos_tilt - 0.85) / 0.09, 0.0, 1.0))
    height_ok = float(np.clip((0.006 - height_err) / 0.002, 0.0, 1.0))
    upright_factor = tilt_ok * height_ok

    # Dense reaching term to steer gripper cleanly behind the block
    reach_reward = 1.5 * math.exp(-15.0 * dist_ee_prepush)

    # Reward for maintaining the block upright throughout the push
    upright_reward = 1.5 * upright_factor

    # Push shaping, progress, and success gated on remaining upright to prevent rolling
    push_shaping = 3.0 * math.exp(-12.0 * dist_block_target) * upright_factor
    near_goal_reward = 1.5 * math.exp(-25.0 * dist_block_target) * upright_factor

    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = (
        float(np.clip((prev_dist - dist_block_target) * 30.0, -1.0, 1.0))
        * upright_factor
    )

    success_reward = (
        4.0 if (dist_block_target < 0.02 and upright_factor > 0.5) else 0.0
    )

    action_penalty = -0.04 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "upright": upright_reward,
        "push": push_shaping,
        "near_goal": near_goal_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
