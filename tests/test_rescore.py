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


# ---- scoring arbitrary sets and combining them -----------------------------------------
def test_firmup_groups_are_the_cluster_sources_of_stats():
    from rocky.learn import rescore, stats

    want = {g: [tuple(s.split("/")) for s in srcs if s.startswith("push_rewards_firmup_")] for g, (_, srcs) in stats.GROUPS.items()}
    assert rescore.FIRMUP_GROUPS == {g: s for g, s in want.items() if s}
    for g, exp_labels in rescore.GROUPS.items():  # every local source belongs to the stats group it is renamed to
        assert all(f"{e}/{lab}" in stats.GROUPS[rescore.LOCAL_TO_STATS[g]][1] for e, lab in exp_labels)
    assert rescore.find_policies({}) == []  # an explicit set does not pick up stray copied firm-up runs


def _fake(group, exp, label, seed, wins, machine=None):
    ok = traj(hold([0.295, 0.0]))
    bad = traj(hold([0.25, 0.0]), final_quat=ON_ITS_SIDE)
    eps = [dict(trajectory_features(ok if w else bad), shim_rejected_steps=0) for w in wins]
    for e in eps:
        e["category"] = categorise(e)
    r = dict(group=group, experiment=exp, label=label, seed=seed, policy=f"runs/{exp}/{label}/seed{seed}/policy.zip",
             stored_heldout_success=float(np.mean(wins[:50])), episodes=eps)
    if machine:
        r["machine"] = machine
    return r


def test_merge_analyse_and_seed_table():
    import pytest

    from rocky.learn import rescore

    rng = np.random.default_rng(0)
    n = 60
    configs = [dict(block_xy=[0.2, 0.05 * (i % 3 - 1)], target_xy=[0.3, 0.0], block_half_size=[0.02, 0.02, 0.02 + 0.001 * (i % 7)],
                    block_yaw=0.1 * i, block_mass=0.05, friction=0.5 + 0.01 * (i % 5)) for i in range(n)]
    local = [_fake("manual", "push_rewards_3seed", "A_manual", s, rng.random(n) < 0.6) for s in range(3)]
    local += [_fake("oneshot", "push_rewards_3seed", "B_oneshot", s, rng.random(n) < 0.8) for s in range(3)]
    firm = [_fake("manual", "push_rewards_firmup_manual", "manual", s, rng.random(n) < 0.6, "Linux x86_64") for s in (5, 6)]
    results = rescore.merge(local, firm)
    assert [(r["group"], r["seed"]) for r in results] == [("manual", s) for s in (0, 1, 2, 5, 6)] + [("oneshot_0", s) for s in range(3)]
    assert results[0]["machine"] == rescore.LOCAL_MACHINE

    s = rescore.analyse(results, configs, [("oneshot_0", "manual", None), ("oneshot_0", "manual", range(3))])
    g = s["groups"]["manual"]
    assert g["n"] == 5 and g["seeds"] == [0, 1, 2, 5, 6]
    assert abs(g["sd"] - np.std(g["per_seed_200"], ddof=1)) < 1e-12
    assert g["machines"] == {rescore.LOCAL_MACHINE: 3, "Linux x86_64": 2}
    assert g["categories"]["tipped"] == g["failures"] > 0
    assert [(c["on"], c["seeds"], c["n_b"]) for c in s["comparisons"]] == [
        (on, seeds, k) for seeds, k in (("all", 5), ("0-2", 3)) for on in ("success_200", "success_first50", "success_upright_200")]
    # upright-only success never exceeds the fixed check, and here every failure is a tipped block that missed
    for pol in s["policies"]:
        assert pol["success_upright_200"] <= pol["success_200"]
    assert g["upright"]["n"] == 5 and g["per_seed_upright_200"] == [p_["success_upright_200"] for p_ in s["policies"][:5]]
    table = rescore.seed_table(s, {"manual": "hand-written"})
    assert "manual: hand-written" in table and "Linux x86_64 x2" in table and "0-2" not in table
    md = rescore.with_seed_table(rescore.markdown(s), s)
    assert md.index("seed by seed") < md.index("## Failure categories")

    with pytest.raises(ValueError, match="duplicate"):
        rescore.merge([], [_fake("manual", "push_rewards_firmup_manual", "manual", 5, [True])] * 2)
    with pytest.raises(ValueError, match="not a source"):
        rescore.merge([], [_fake("oneshot_1", "push_rewards_firmup_manual", "manual", 5, [True])])


def test_only_rejects_groups_outside_the_set():
    import pytest

    from rocky.learn import rescore

    with pytest.raises(SystemExit):
        rescore.main(["--set", "firmup", "--only", "oneshot_0", "--score-only"])  # oneshot_0 is a local group


def test_gather_keeps_the_scoring_that_reproduces(tmp_path):
    import json

    from rocky.learn import rescore

    wins_a = [True] * 30 + [False] * 30  # 50-setup score 0.6
    wins_b = [True] * 25 + [False] * 35  # 0.5
    a = _fake("oneshot_2", "push_rewards_firmup_oneshot_2", "oneshot_2", 1, wins_a, "cascadelake")
    b = _fake("oneshot_2", "push_rewards_firmup_oneshot_2", "oneshot_2", 1, wins_b, "broadwell")
    a["stored_heldout_success"] = b["stored_heldout_success"] = 0.5
    m = _fake("manual", "push_rewards_firmup_manual", "manual", 5, wins_a, "cascadelake")
    for name, rs in (("x", [a, m]), ("y", [b])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "episodes.json").write_text(json.dumps(dict(configs=[{"k": 1}], policies=rs)))
    configs, results = rescore.gather([tmp_path / "x", tmp_path / "y"], rescore.FIRMUP_GROUPS)
    assert configs == [{"k": 1}]
    assert [(r["group"], r["machine"]) for r in results] == [("manual", "cascadelake"), ("oneshot_2", "broadwell")]
    assert results[0]["other_scorings"] == []
    assert results[1]["other_scorings"] == [dict(machine="cascadelake", reproduced=False, success_first50=0.6, success_200=0.5)]
