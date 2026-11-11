"""Condition A: hand-written distance and success reward for the push task."""
import numpy as np


def components(state):
    block, target, ee = state["block_pos"], state["target_pos"], state["ee_pos"]
    to_target = target[:2] - block[:2]
    dist = float(np.linalg.norm(to_target))
    direction = to_target / dist if dist > 1e-6 else np.zeros(2)
    # Pull the gripper to a point just behind the block, on the far side from the target.
    standoff = float(np.max(state["block_size"][:2])) + 0.015
    behind = np.array([block[0] - direction[0] * standoff, block[1] - direction[1] * standoff, block[2]])
    reach = float(np.linalg.norm(ee - behind))
    return {
        "block_to_target": -10.0 * dist,
        "gripper_behind_block": -2.0 * reach,
        "at_target_bonus": 1.0 if dist <= 0.02 else 0.0,
    }


def reward(state):
    return float(sum(components(state).values()))
