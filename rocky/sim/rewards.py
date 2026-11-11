"""Rewards and the success check for the push task.

A reward is any callable `reward(state) -> float`. `state` is a dict of numpy arrays:

    ee_pos          (3,) gripper tip position, metres, robot base frame
    block_pos       (3,) block centre
    block_quat      (4,) block orientation, w x y z
    block_size      (3,) block half-extents
    target_pos      (3,) goal for the block centre (z is the block's resting height)
    prev_block_pos  (3,) block centre one control step earlier
    joint_pos       (6,) joint angles, radians
    joint_vel       (6,) joint velocities, rad/s
    action          (5,) the action just taken, each in [-1, 1]

`push_success` is the fixed, independent measure every experiment condition is
scored by. It takes positions only and must never read or depend on a reward.
"""

from __future__ import annotations

import numpy as np

SUCCESS_THRESHOLD_M = 0.02


def push_success(block_pos, target_pos, threshold: float = SUCCESS_THRESHOLD_M) -> bool:
    """True when the block centre is within `threshold` of the target on the table plane."""
    d = np.asarray(block_pos, dtype=float)[:2] - np.asarray(target_pos, dtype=float)[:2]
    return bool(np.hypot(d[0], d[1]) <= threshold)


def manual_push_reward(state: dict) -> float:
    """Condition A: hand-written distance and success reward.

    Pulls the gripper to a point just behind the block (on the far side from the
    target), pulls the block to the target, and pays a bonus while it sits there.
    """
    block, target, ee = state["block_pos"], state["target_pos"], state["ee_pos"]
    to_target = target[:2] - block[:2]
    dist = float(np.linalg.norm(to_target))
    direction = to_target / dist if dist > 1e-6 else np.zeros(2)
    standoff = float(np.max(state["block_size"][:2])) + 0.015
    behind = np.array([*(block[:2] - direction * standoff), block[2]])
    reach = float(np.linalg.norm(ee - behind))
    bonus = 1.0 if dist <= SUCCESS_THRESHOLD_M else 0.0
    return -10.0 * dist - 2.0 * reach + bonus
