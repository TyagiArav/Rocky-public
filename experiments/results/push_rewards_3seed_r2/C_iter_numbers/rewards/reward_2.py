import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal geometry from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Pre-push stand-off position centered behind the block along the push axis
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

    # Lateral offset of gripper from the push line to prevent off-center torque and veering
    vec_block_ee = ee_pos[:2] - block_pos[:2]
    lat_offset = float(
        np.linalg.norm(vec_block_ee - np.dot(vec_block_ee, unit_push_dir) * unit_push_dir)
    )

    # Smooth gate that phases out reaching/push-line terms as the block nears the target
    # This prevents the gripper from flailing or overshooting when push directions become sensitive
    reach_gate = float(np.clip((dist_block_target - 0.015) / 0.035, 0.0, 1.0))

    # Dual-scale reaching reward to establish contact reliably from any starting pose
    reach_raw = 1.0 * (1.0 - math.tanh(8.0 * dist_ee_prepush)) + 1.0 * math.exp(
        -25.0 * dist_ee_prepush
    )
    reach_reward = float(reach_gate * reach_raw)

    # Centering bonus along the push axis to keep the push collinear with the goal
    align_reward = float(reach_gate * math.exp(-40.0 * lat_offset))

    # Continuous proximity shaping pulling the block toward the target
    dist_reward = float(3.0 * math.exp(-15.0 * dist_block_target))

    # Immediate step-to-step progress along the goal direction
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress = prev_dist - dist_block_target
    progress_reward = float(np.clip(progress * 50.0, -1.0, 1.0))

    # Target satisfaction and settling bonuses inside the 2 cm threshold
    block_speed = float(np.linalg.norm(block_pos[:2] - prev_block_pos[:2])) / 0.05
    if dist_block_target < 0.02:
        success_reward = float(3.5 + 1.5 * (1.0 - dist_block_target / 0.02))
        still_reward = float(1.0 * math.exp(-25.0 * block_speed))
    else:
        success_reward = 0.0
        still_reward = 0.0

    # Smooth control regularization
    action_penalty = float(-0.03 * np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "align": align_reward,
        "dist": dist_reward,
        "progress": progress_reward,
        "success": success_reward,
        "still": still_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
