import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    joint_vel = state["joint_vel"]
    action = state["action"]

    # Horizontal vector and distance from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    if dist_block_target > 1e-4:
        unit_push_dir = vec_block_target / dist_block_target
    else:
        unit_push_dir = np.array([1.0, 0.0], dtype=np.float64)

    # Target the actual contact face on the rear of the block at resting centre height
    contact_offset = float(max(block_size[0], block_size[1])) + 0.005
    contact_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * contact_offset,
            block_pos[1] - unit_push_dir[1] * contact_offset,
            target_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_contact = float(np.linalg.norm(ee_pos - contact_target))

    # Dense reaching/alignment reward to establish and maintain centred rear contact
    reach_reward = 2.0 * math.exp(-20.0 * dist_ee_contact)

    # Multi-scale shaping providing a broad pull towards target and steep final guidance
    push_shaping = 2.5 * math.exp(-12.0 * dist_block_target) + 1.5 * math.exp(
        -40.0 * dist_block_target
    )

    # Success threshold bonus and settling reward to prevent overshooting past the target
    block_speed = float(np.linalg.norm(block_pos[:2] - prev_block_pos[:2])) / 0.05
    arm_speed = float(np.linalg.norm(joint_vel))
    if dist_block_target < 0.02:
        success_reward = 3.0
        settle_reward = 1.0 * math.exp(-25.0 * block_speed) * math.exp(-1.0 * arm_speed)
    else:
        success_reward = 0.0
        settle_reward = 0.0

    action_penalty = -0.02 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "success": success_reward,
        "settle": settle_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
