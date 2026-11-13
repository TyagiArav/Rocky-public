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

    # Stand-off position behind the block along the push axis
    margin = float(max(block_size[0], block_size[1])) + 0.015
    pre_push_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * margin,
            block_pos[1] - unit_push_dir[1] * margin,
            target_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_prepush = float(np.linalg.norm(ee_pos - pre_push_target))

    # Dense reaching reward to guide gripper cleanly behind block without premature clipping
    reach_reward = 1.5 * math.exp(-15.0 * dist_ee_prepush)

    # Dual-scale push shaping: broad pull across the table plus steep gradient near target
    push_shaping = 2.5 * math.exp(-10.0 * dist_block_target) + 2.5 * math.exp(
        -40.0 * dist_block_target
    )

    # Strengthened step-to-step progress along the goal direction to actively reward pushing
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(
        np.clip((prev_dist - dist_block_target) * 50.0, -1.0, 1.0)
    )

    # Target satisfaction bonus for reaching the required 2 cm threshold
    success_reward = 5.0 if dist_block_target < 0.02 else 0.0

    # Mild control penalty to avoid erratic joint actuation
    action_penalty = -0.03 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
