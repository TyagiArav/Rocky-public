import math
import numpy as np


def components(state) -> dict[str, float]:
    ee_pos = state["ee_pos"]
    block_pos = state["block_pos"]
    target_pos = state["target_pos"]
    prev_block_pos = state["prev_block_pos"]
    block_size = state["block_size"]
    action = state["action"]

    # Horizontal vector and distance from block to target
    vec_block_target = target_pos[:2] - block_pos[:2]
    dist_block_target = float(np.linalg.norm(vec_block_target))
    unit_push_dir = vec_block_target / (dist_block_target + 1e-6)

    # Segment behind block: from pre-push standoff to contact surface
    radius = float(max(block_size[0], block_size[1]))
    standoff = radius + 0.025
    pt_prepush = np.array(
        [
            block_pos[0] - unit_push_dir[0] * standoff,
            block_pos[1] - unit_push_dir[1] * standoff,
            block_pos[2],
        ],
        dtype=np.float64,
    )
    pt_contact = np.array(
        [
            block_pos[0] - unit_push_dir[0] * (radius * 0.8),
            block_pos[1] - unit_push_dir[1] * (radius * 0.8),
            block_pos[2],
        ],
        dtype=np.float64,
    )

    # Distance from gripper tip to the push corridor segment
    seg_vec = pt_contact - pt_prepush
    seg_len_sq = float(np.dot(seg_vec, seg_vec)) + 1e-8
    t = np.clip(np.dot(ee_pos - pt_prepush, seg_vec) / seg_len_sq, 0.0, 1.0)
    closest_pt = pt_prepush + t * seg_vec
    dist_ee_corridor = float(np.linalg.norm(ee_pos - closest_pt))

    # Dense reaching reward: guides arm to standoff without penalizing moving into contact
    reach_reward = 1.5 * math.exp(-15.0 * dist_ee_corridor)

    # Continuous approach shaping and sharp precision basin
    push_shaping = 3.0 * math.exp(-12.0 * dist_block_target)
    precision_reward = 2.0 * math.exp(-40.0 * dist_block_target)

    # Step-to-step progress towards target
    prev_dist = float(np.linalg.norm(prev_block_pos[:2] - target_pos[:2]))
    progress_reward = float(
        np.clip((prev_dist - dist_block_target) * 40.0, -1.0, 1.0)
    )

    # Success bonus inside the 2 cm threshold
    success_reward = 5.0 if dist_block_target < 0.02 else 0.0

    # Smooth control regularization
    action_penalty = -0.05 * float(np.sum(np.square(action)))

    return {
        "reach": reach_reward,
        "push": push_shaping,
        "precision": precision_reward,
        "progress": progress_reward,
        "success": success_reward,
        "action": action_penalty,
    }


def reward(state) -> float:
    return float(sum(components(state).values()))
