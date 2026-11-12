import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal displacement and unit direction from block to target
    vec_bt = target_pos[:2] - block_pos[:2]
    dist_bt = float(np.linalg.norm(vec_bt))
    unit_push_dir = vec_bt / (dist_bt + 1e-6)

    # Push contact target set slightly inside the rear face of the block
    offset = float(min(block_size[0], block_size[1]))
    contact_target = np.array(
        [
            block_pos[0] - unit_push_dir[0] * offset,
            block_pos[1] - unit_push_dir[1] * offset,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    dist_ee_contact = float(np.linalg.norm(ee_pos - contact_target))

    # Reaching reward with non-vanishing tanh gradient pulling the gripper to contact
    reach_reward = 2.0 * (1.0 - math.tanh(10.0 * dist_ee_contact))

    # Dense block-to-target shaping: linear slope across the table plus exponential pull near target
    shaping_linear = 2.0 * float(max(0.0, 1.0 - dist_bt / 0.15))
    shaping_exp = 2.0 * math.exp(-15.0 * dist_bt)
    push_shaping = shaping_linear + shaping_exp

    # Step-to-step progress along the goal direction
    prev_dist_bt = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress = float(np.clip((prev_dist_bt - dist_bt) * 50.0, -0.5, 1.5))

    # Goal threshold bonus
    success_reward = 5.0 if dist_bt < 0.02 else 0.0

    # Smooth action regularization
    action_penalty = -0.02 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "progress": progress,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
