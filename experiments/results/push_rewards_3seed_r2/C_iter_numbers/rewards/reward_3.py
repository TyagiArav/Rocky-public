import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal push vector and distance from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Contact target placed directly on the block's rear surface rather than an empty standoff
    contact_margin = float(np.mean(block_size[:2])) + 0.004
    push_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * contact_margin,
            block_pos[1] - unit_push_dir[1] * contact_margin,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_push = float(np.linalg.norm(ee_pos - push_target))

    # Dual-scale reaching reward with a broad basin from afar and a sharp peak at contact
    reach_reward = float(
        1.0 * math.exp(-6.0 * dist_ee_push) + 1.5 * math.exp(-30.0 * dist_ee_push)
    )

    # Continuous proximity shaping pulling the block toward the target
    dist_reward = float(3.5 * math.exp(-12.0 * dist_block_target))

    # Immediate step-to-step progress along the goal direction
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress = prev_dist - dist_block_target
    progress_reward = float(np.clip(progress * 50.0, -1.0, 1.0))

    # Flat success bonus for holding the block within the 2 cm target threshold
    success_reward = 5.0 if dist_block_target < 0.02 else 0.0

    # Smooth control regularisation
    action_penalty = float(-0.03 * np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "dist": dist_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
