import numpy as np

from rocky.learn.rescore import CATEGORIES, categorise, categorise_trajectory, trajectory_features

START, TARGET, Z = np.array([0.20, 0.0]), np.array([0.30, 0.0]), 0.02  # a 10 cm push along +x
UPRIGHT = [1.0, 0.0, 0.0, 0.0]
ON_ITS_SIDE = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]  # rolled 90 deg about x


def traj(xy, contact=None, final_quat=UPRIGHT, final_z=Z):
    """A 101-sample trajectory through the given xy waypoints (linear in between)."""
    xy = np.asarray(xy, dtype=float)
    t = np.linspace(0, len(xy) - 1, 101)
    path = np.stack([np.interp(t, np.arange(len(xy)), xy[:, k]) for k in (0, 1)], axis=1)
    pos = np.column_stack([path, np.full(101, Z)])
    pos[-1, 2] = final_z
    quat = np.tile(UPRIGHT, (101, 1))
    quat[-1] = final_quat
    arm = np.zeros(101, bool) if contact is None else np.asarray(contact, bool)
    return dict(block_pos=pos, block_quat=quat, arm_contact=arm, target_xy=TARGET)


def hold(xy, steps=30):
    """Waypoints that reach xy and then stay there, so the block is at rest at the end."""
    return [START] + [xy] * steps


def test_each_category():
    touching_at_end = np.r_[np.zeros(95, bool), np.ones(6, bool)]
    cases = {
        None: traj(hold([0.295, 0.0])),                                    # 5 mm from the target
        "never_moved": traj([START, START + [0.002, 0.0]]),
        "overshot": traj([START, TARGET, [0.35, 0.0]]),                    # through the target, 5 cm past
        "near_miss": traj(hold([0.275, 0.0])),                             # 2.5 cm short
        "pushed_off_line": traj(hold([0.29, 0.06])),                       # 6 cm sideways
        "stalled_short": traj(hold([0.25, 0.0])),                          # 5 cm short, at rest, arm away
        "out_of_time": traj([START, [0.25, 0.0]]),                         # 5 cm short, still moving
        "tipped": traj(hold([0.25, 0.0]), final_quat=ON_ITS_SIDE),
        "left_workspace": traj(hold([0.45, 0.0])),
    }
    assert set(cases) - {None} == set(CATEGORIES)
    for want, t in cases.items():
        assert categorise_trajectory(t) == want, want
    # at rest short of the target but with the arm still on the block: it ran out of time
    assert categorise_trajectory(traj(hold([0.25, 0.0]), contact=touching_at_end)) == "out_of_time"
    # lifted off the table counts as tipped
    assert categorise_trajectory(traj(hold([0.25, 0.0]), final_z=Z + 0.01)) == "tipped"
    # ended further away than it started, or past the target without ever being inside the threshold
    assert categorise_trajectory(traj(hold([0.15, 0.0]))) == "pushed_off_line"
    assert categorise_trajectory(traj([START, [0.25, 0.03], [0.36, 0.03]])) == "pushed_off_line"


def test_order_and_features():
    # a tipped block within 2 cm is a success: the fixed check looks at position only
    assert categorise_trajectory(traj(hold([0.295, 0.0]), final_quat=ON_ITS_SIDE)) is None
    # tipped wins over where the block ended; by_position says where that was
    f = trajectory_features(traj([START, TARGET, [0.35, 0.0]], final_quat=ON_ITS_SIDE))
    assert categorise(f) == "tipped" and categorise(f, by_position=True) == "overshot"
    assert abs(f["tilt_deg"] - 90) < 1e-6 and f["tip_step"] == 100
    assert abs(f["init_dist"] - 0.10) < 1e-9 and abs(f["final_dist"] - 0.05) < 1e-9 and f["min_dist"] < 1e-9
    assert abs(f["along"] + 0.05) < 1e-9 and f["lateral"] < 1e-9 and f["steps_inside"] > 0
    # the near-miss boundary: 3 cm is a near miss, just beyond is not
    assert categorise_trajectory(traj(hold([0.2701, 0.0]))) == "near_miss"
    assert categorise_trajectory(traj(hold([0.2699, 0.0]))) == "stalled_short"
