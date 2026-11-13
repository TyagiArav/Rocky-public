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
    if dist_block_target > 1e-5:
        unit_push_dir = vec_block_target / dist_block_target
    else:
        unit_push_dir = np.array([1.0, 0.0], dtype=np.float64)

    # Standoff position behind the block along the push axis
    block_radius = float(max(block_size[0], block_size[1]))
    margin = block_radius + 0.012
    pre_push_xy = np.array(
        [
            block_pos[0] - unit_push_dir[0] * margin,
            block_pos[1] - unit_push_dir[1] * margin,
        ],
        dtype=np.float64,
    )
    horiz_dist = float(np.linalg.norm(ee_pos[:2] - pre_push_xy))

    # Adaptive clearance height: keeps gripper elevated while reaching horizontally
    # to prevent clipping or pinning the top of the block when reaching over it
    z_clearance = 0.04 * math.tanh(horiz_dist / 0.03)
    pre_push_target = np.array(
        [pre_push_xy[0], pre_push_xy[1], block_pos[2] + z_clearance],
        dtype=np.float64,
    )
    dist_ee_prepush = float(np.linalg.norm(ee_pos - pre_push_target))

    # Dense reaching term to steer gripper cleanly behind the block
    reach_reward = 1.5 * math.exp(-15.0 * dist_ee_prepush)

    # Broad push shaping across the table
    push_shaping = 3.0 * math.exp(-12.0 * dist_block_target)

    # Smooth near-goal guidance to carry the block across the 2 cm boundary
    near_goal_reward = 1.5 * math.exp(-25.0 * dist_block_target)

    # Symmetrical step-to-step progress along the goal direction
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(
        np.clip((prev_dist - dist_block_target) * 30.0, -1.0, 1.0)
    )

    # Target satisfaction bonus for reaching within 2 cm of the target
    success_reward = 4.0 if dist_block_target < 0.02 else 0.0

    # Mild control penalty for smooth joint actions
    action_penalty = -0.04 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "near_goal": near_goal_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
