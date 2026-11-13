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

    # Adaptive gripper target: guides arm to a stand-off position behind the block,
    # then smoothly shifts to the rear contact surface as the gripper approaches
    radius = float(max(block_size[0], block_size[1]))
    pre_push_standoff = radius + 0.020
    pre_push_pos = np.array(
        [
            block_pos[0] - unit_push_dir[0] * pre_push_standoff,
            block_pos[1] - unit_push_dir[1] * pre_push_standoff,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_to_standoff = float(np.linalg.norm(ee_pos - pre_push_pos))

    blend = float(np.clip(dist_to_standoff / 0.05, 0.0, 1.0))
    target_standoff = radius + 0.020 * blend
    ee_target_pos = np.array(
        [
            block_pos[0] - unit_push_dir[0] * target_standoff,
            block_pos[1] - unit_push_dir[1] * target_standoff,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_target = float(np.linalg.norm(ee_pos - ee_target_pos))

    # Dense reach reward that keeps the gripper centered behind the block during the push;
    # holds maximum reward once inside the 2 cm target zone to avoid flipping vectors
    if dist_block_target < 0.02:
        reach_reward = 1.5
    else:
        reach_reward = 1.5 * math.exp(-15.0 * dist_ee_target)

    # Continuous approach shaping towards the target
    push_shaping = 3.5 * math.exp(-14.0 * dist_block_target)

    # Responsive step-to-step velocity towards the goal
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(
        np.clip((prev_dist - dist_block_target) * 100.0, -1.0, 1.0)
    )

    # Success bonus inside the 2 cm check threshold
    success_reward = 5.0 if dist_block_target < 0.02 else 0.0

    # Smooth control regularization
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
