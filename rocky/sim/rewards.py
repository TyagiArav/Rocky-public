"""The reward interface and the success check for the push task.

A reward is Python source defining

    def reward(state) -> float

and, optionally, `def components(state) -> dict[str, float]` naming the terms it
sums (used for the statistics shown to Gemini). `state` is a dict of numpy arrays:

    joint_pos       (6,) joint angles, rad: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
    joint_vel       (6,) joint velocities, rad/s
    ee_pos          (3,) gripper tip position, metres, robot base frame (x forward, y left, z up; table at z = 0)
    block_pos       (3,) block centre
    block_quat      (4,) block orientation, w x y z
    block_size      (3,) block half-extents, metres
    target_pos      (3,) goal for the block centre (z is the block's resting height)
    prev_block_pos  (3,) block centre one control step (0.05 s) earlier
    action          (5,) the action just taken: joint deltas for the five arm joints, each in [-1, 1]

Reward source may import only `math` and `numpy`. It is loaded by
`rocky.learn.reward_io` and validated by `rocky.learn.sandbox` before training.

`push_success` is the fixed, independent measure every experiment condition is
scored by. It takes positions only and must never read or depend on a reward.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SUCCESS_THRESHOLD_M = 0.02
STATE_SHAPES = dict(joint_pos=6, joint_vel=6, ee_pos=3, block_pos=3, block_quat=4, block_size=3,
                    target_pos=3, prev_block_pos=3, action=5)
STATE_SPEC = __doc__.split("`state` is a dict of numpy arrays:")[1].split("Reward source may import")[0].strip("\n")
MANUAL_REWARD_PATH = Path(__file__).resolve().parents[2] / "experiments" / "rewards" / "manual.py"


def push_success(block_pos, target_pos, threshold: float = SUCCESS_THRESHOLD_M) -> bool:
    """True when the block centre is within `threshold` of the target on the table plane."""
    d = np.asarray(block_pos, dtype=float)[:2] - np.asarray(target_pos, dtype=float)[:2]
    return bool(np.hypot(d[0], d[1]) <= threshold)


PLACED_HEIGHT_TOL_M = 0.008  # how far from its resting height a placed object's centre may be
UPRIGHT_MIN = 0.94  # cosine of the largest lean (about 20 degrees) that still counts as standing


def pick_place_success(object_pos, object_quat, target_xy, half_height: float, table_z: float = 0.0,
                       threshold: float = SUCCESS_THRESHOLD_M) -> bool:
    """The fixed check for pick-and-place: the object stands on the table within `threshold` of the target.

    Like `push_success` it reads positions only. Standing on the table means its centre is at its resting
    height (so it is not still held, and not lying on its side unless that is the same height) and it leans
    less than about 20 degrees."""
    p = np.asarray(object_pos, dtype=float)
    d = p[:2] - np.asarray(target_xy, dtype=float)[:2]
    w, x, y, z = np.asarray(object_quat, dtype=float)
    upright = 1.0 - 2.0 * (x * x + y * y)  # z component of the object's own up axis
    return bool(np.hypot(d[0], d[1]) <= threshold and abs(p[2] - (table_z + half_height)) <= PLACED_HEIGHT_TOL_M
                and upright >= UPRIGHT_MIN)


_manual = None


def manual_push_reward(state: dict) -> float:
    """Condition A, loaded from experiments/rewards/manual.py like every other reward."""
    global _manual
    if _manual is None:
        from rocky.learn.reward_io import load_reward

        _manual = load_reward(MANUAL_REWARD_PATH).reward
    return _manual(state)
