"""Rescore the full-budget push policies on 200 held-out setups and categorise every failure.

    uv run python -m rocky.learn.rescore                 # run everything (at most 4 worker processes)
    uv run python -m rocky.learn.rescore --from-cache    # rebuild the tables from episodes.json

Setups 0-49 are `experiments/heldout.json`; setups 50-199 continue the same random stream
(`make_configs(200, HELDOUT_SEED)`), so the 200 are a superset of the fixed 50. Before anything is
written the scorer must reproduce each policy's stored 50-setup `heldout_success` exactly.

Success is the fixed check (`push_success`, block centre within 2 cm of the target at the last step).
The reward plays no part. Simulation only. Writes experiments/results/push_rewards_rescore/.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter
from pathlib import Path

import numpy as np

from rocky.learn.evaluate import HELDOUT_SEED, load_heldout, make_configs
from rocky.learn.stats import describe, welch
from rocky.sim.rewards import SUCCESS_THRESHOLD_M, push_success

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
RESULTS = REPO / "experiments" / "results"
OUT = RESULTS / "push_rewards_rescore"
BASE_CONFIG = REPO / "experiments" / "configs" / "push_manual.yaml"
ENV_ID = "RockyPush-v0"
N_SETUPS = 200
MAX_WORKERS = 4

# reward group -> [(experiment, label)]; every seed<N>/policy.zip under runs/<experiment>/<label> is one policy
GROUPS = {
    "manual": [("push_rewards_3seed", "A_manual")],
    "oneshot": [("push_rewards_3seed", "B_oneshot"), ("push_rewards_confirm", "oneshot")],
    "video_rev4": [("push_rewards_3seed", "D_iter_video"), ("push_rewards_confirm", "video_rev4")],
}
# (a, b, seeds or None for all): Welch's t-test on the 200-setup scores
COMPARISONS = [("video_rev4", "oneshot", None), ("oneshot", "manual", range(5))]

# ---- failure categories ---------------------------------------------------------------
# Thresholds, all on the recorded trajectory (one sample per 0.05 s control step, plus the start).
MOVED_M = 0.005          # block counts as moved when its centre got further than this from its start
NEAR_MISS_M = 0.01       # near miss: final distance within this much outside the success threshold
TILT_DEG = 20.0          # tipped: block's vertical axis this far from upright at the end
LIFT_M = 0.005           # ... or its centre this far from resting height at the end
END_WINDOW = 10          # steps (0.5 s) over which "still approaching" is measured
APPROACH_M = 0.002       # still approaching: distance to target fell by more than this over END_WINDOW
CONTACT_WINDOW = 3       # arm touching the block at any of the last this-many steps = in contact at the end
# The block has left the reachable area when its centre is outside the xy box the safety shim keeps the
# gripper tip in (rocky.sim.push_env.WORKSPACE_LOW/HIGH), copied here so this module needs no MuJoCo to import.
REACH_X, REACH_Y = (0.04, 0.42), (-0.28, 0.28)

CATEGORIES = {  # checked in this order; the first that applies is the category
    "left_workspace": f"at the end the block centre is outside the gripper's xy workspace (x {REACH_X}, y {REACH_Y} m)",
    "tipped": f"at the end the block is tilted more than {TILT_DEG:.0f} deg from how it started (in practice it lies on "
              f"another face, about 90 deg), or its centre is more than {LIFT_M * 1000:.0f} mm from resting height",
    "never_moved": f"the block centre never got more than {MOVED_M * 1000:.0f} mm from where it started",
    "overshot": "the block was inside the success threshold at some step and outside it at the last step",
    "near_miss": f"never inside the threshold; final distance at most {NEAR_MISS_M * 100:.0f} cm outside it "
                 f"(2 to {(SUCCESS_THRESHOLD_M + NEAR_MISS_M) * 100:.0f} cm)",
    "pushed_off_line": "further than a near miss, and either the block ended at least as far from the target as it "
                       "started, or the sideways part of the final error (perpendicular to the start-to-target line) "
                       "is larger than the part along the line, or the block ended beyond the target",
    "out_of_time": f"stopped before the target with the error mostly along the line, and at the end the block was still closing on the target (distance "
                   f"fell more than {APPROACH_M * 1000:.0f} mm over the last {END_WINDOW} steps) or the arm was touching "
                   f"the block in the last {CONTACT_WINDOW} steps",
    "stalled_short": "stopped before the target with the error mostly along the line, block no longer closing on the target and arm not touching it",
}


def trajectory_features(traj: dict, threshold: float = SUCCESS_THRESHOLD_M) -> dict:
    """Numbers the categories are decided on.

    `traj` holds per-step arrays, index 0 being the state after reset: `block_pos` (T+1, 3),
    `block_quat` (T+1, 4; w x y z), `arm_contact` (T+1,) bool, and `target_xy` (2,).
    The block starts upright (rotated about the vertical only), so tilt is measured against the vertical.
    """
    pos = np.asarray(traj["block_pos"], dtype=float)
    target = np.asarray(traj["target_xy"], dtype=float)[:2]
    contact = np.asarray(traj["arm_contact"], dtype=bool)
    quat = np.asarray(traj["block_quat"], dtype=float)
    dist = np.linalg.norm(pos[:, :2] - target, axis=1)
    disp = np.linalg.norm(pos[:, :2] - pos[0, :2], axis=1)
    line = target - pos[0, :2]
    u = line / max(np.linalg.norm(line), 1e-9)
    err = target - pos[-1, :2]
    along = float(err @ u)  # > 0: stopped before the target; < 0: went past it
    lateral = float(abs(u[0] * err[1] - u[1] * err[0]))
    q = quat / np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-9)
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))  # body z against world z
    tipped_at = np.flatnonzero(tilt > TILT_DEG)
    k = min(END_WINDOW, len(dist) - 1)
    touched = np.flatnonzero(contact)
    return dict(
        success=push_success(pos[-1], target, threshold),
        init_dist=float(dist[0]), final_dist=float(dist[-1]), min_dist=float(dist.min()),
        min_dist_step=int(dist.argmin()), steps_inside=int((dist <= threshold).sum()),
        max_disp=float(disp.max()), along=along, lateral=lateral,
        approach_end=float(dist[-1 - k] - dist[-1]),
        contact_end=bool(contact[-CONTACT_WINDOW:].any()), contact_steps=int(contact.sum()),
        first_contact_step=int(touched[0]) if len(touched) else None,
        tilt_deg=float(tilt[-1]), lift=float(abs(pos[-1, 2] - pos[0, 2])),
        tip_step=int(tipped_at[0]) if len(tipped_at) else None,  # first step the block was tilted, even if it recovered
        dist_at_tip=float(dist[tipped_at[0]]) if len(tipped_at) else None,
        final_xy=[float(pos[-1, 0]), float(pos[-1, 1])],
    )


def ended_tipped(f: dict) -> bool:
    return f["tilt_deg"] > TILT_DEG or f["lift"] > LIFT_M


def categorise(f: dict, threshold: float = SUCCESS_THRESHOLD_M, by_position: bool = False) -> str | None:
    """Failure category from `trajectory_features`; None for a successful episode.

    `by_position` skips the tipped check, to say where a tipped block ended up.
    """
    if f["success"]:
        return None
    x, y = f["final_xy"]
    if not (REACH_X[0] <= x <= REACH_X[1] and REACH_Y[0] <= y <= REACH_Y[1]):
        return "left_workspace"
    if ended_tipped(f) and not by_position:
        return "tipped"
    if f["max_disp"] < MOVED_M:
        return "never_moved"
    if f["min_dist"] <= threshold:
        return "overshot"
    if f["final_dist"] <= threshold + NEAR_MISS_M:
        return "near_miss"
    if f["final_dist"] >= f["init_dist"] or f["lateral"] > abs(f["along"]) or f["along"] < 0:
        return "pushed_off_line"
    if f["approach_end"] > APPROACH_M or f["contact_end"]:
        return "out_of_time"
    return "stalled_short"


def categorise_trajectory(traj: dict, threshold: float = SUCCESS_THRESHOLD_M) -> str | None:
    return categorise(trajectory_features(traj, threshold), threshold)


# ---- running policies -------------------------------------------------------------------
def env_kwargs_used() -> dict:
    """The env settings `Experiment.score` used: those of the base config every run shared."""
    import yaml

    from rocky.learn.train import env_kwargs

    return env_kwargs(yaml.safe_load(BASE_CONFIG.read_text()))


def all_configs() -> list[dict]:
    """The 200 setups. The first 50 are read from the fixed file (they must match the regenerated ones)."""
    held = load_heldout()
    made = make_configs(N_SETUPS, HELDOUT_SEED, ENV_ID, {k: v for k, v in env_kwargs_used().items()})
    for a, b in zip(held, made):
        assert list(a) == list(b)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-12, err_msg=f"held-out config differs in {k}")
    return held + made[len(held):]


def record_episode(env, policy, config: dict) -> dict:
    """`evaluate.run_episode` with the block's path and arm contact kept at every step."""
    u = env.unwrapped
    block_geom, table_geom = u.model.geom("block_geom").id, u.model.geom("table").id

    def arm_contact() -> bool:
        g = u.data.contact.geom[: u.data.ncon]
        on_block = (g == block_geom).any(axis=1)
        return bool((on_block & ~(g == table_geom).any(axis=1)).any())

    obs, _ = env.reset(options={"config": config})
    s = u.state()
    pos, quat, contact = [s["block_pos"]], [s["block_quat"]], [arm_contact()]
    done, info, rejected = False, {}, 0
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        s = u.state()
        pos.append(s["block_pos"]); quat.append(s["block_quat"]); contact.append(arm_contact())
        rejected += bool(info["shim_rejected"])
        done = terminated or truncated
    f = trajectory_features(dict(block_pos=pos, block_quat=quat, arm_contact=contact, target_xy=config["target_xy"]),
                            u.success_threshold)
    assert f["success"] == bool(info["is_success"]) and abs(f["final_dist"] - info["block_target_dist"]) < 1e-12
    f["shim_rejected_steps"] = rejected
    f["category"] = categorise(f, u.success_threshold)
    return f


def find_policies() -> list[dict]:
    jobs = []
    sources = [(g, exp, label) for g, srcs in GROUPS.items() for exp, label in srcs]
    for d in sorted(RUNS.glob("push_rewards_firmup_*")):  # none are on this laptop unless copied from the cluster
        sources += [(f"{d.name}/{lab.name}", d.name, lab.name) for lab in sorted(d.iterdir()) if lab.is_dir()]
    for group, exp, label in sources:
        for p in sorted((RUNS / exp / label).glob("seed*/policy.zip"), key=lambda p: int(p.parent.name[4:])):
            seed = int(p.parent.name[4:])
            stored = RESULTS / exp / label / f"seed{seed}.json"
            jobs.append(dict(group=group, experiment=exp, label=label, seed=seed, policy=str(p.relative_to(REPO)),
                             stored_heldout_success=json.loads(stored.read_text())["heldout_success"] if stored.exists() else None))
    return jobs


def _score(args) -> dict:
    job, configs, kwargs = args
    os.nice(10)  # a training job shares this machine
    import gymnasium as gym
    import torch
    from stable_baselines3 import SAC

    import rocky.sim  # noqa: F401
    from rocky.learn.evaluate import sb3_policy

    torch.set_num_threads(1)
    policy = sb3_policy(SAC.load(REPO / job["policy"], device="cpu"))
    env = gym.make(ENV_ID, **kwargs)
    episodes = [record_episode(env, policy, c) for c in configs]
    env.close()
    return dict(job, episodes=episodes)


def run(workers: int) -> list[dict]:
    jobs, configs, kwargs = find_policies(), all_configs(), env_kwargs_used()
    workers = max(1, min(workers, MAX_WORKERS, len(jobs)))
    print(f"{len(jobs)} policies x {len(configs)} setups on {workers} processes, env kwargs {kwargs}", flush=True)
    out = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for r in pool.imap(_score, [(j, configs, kwargs) for j in jobs]):
            print(f"  {r['policy']}: {sum(e['success'] for e in r['episodes'])}/{len(configs)}", flush=True)
            out.append(r)
    return out


# ---- analysis ---------------------------------------------------------------------------
def setup_parameters(c: dict) -> dict:
    """What might make a setup hard, from its config alone."""
    b, t, h = np.array(c["block_xy"]), np.array(c["target_xy"]), np.array(c["block_half_size"])
    push = t - b
    radial = b / np.linalg.norm(b)
    yaw_fold = abs(((c["block_yaw"] - np.arctan2(push[1], push[0])) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    return dict(
        push_distance=float(np.linalg.norm(push)),
        push_outward=float(push @ radial),  # + away from the robot base, - back toward it
        push_sideways=float(abs(radial[0] * push[1] - radial[1] * push[0])),
        block_reach=float(np.linalg.norm(b)), target_reach=float(np.linalg.norm(t)),
        block_x=float(b[0]), block_abs_y=float(abs(b[1])), target_x=float(t[0]), target_abs_y=float(abs(t[1])),
        mass=float(c["block_mass"]), friction=float(c["friction"]),
        half_height=float(h[2]), half_width_min=float(h[:2].min()), half_width_max=float(h[:2].max()),
        slenderness=float(h[2] / h[:2].min()),  # tall and narrow tips more easily
        face_angle_deg=float(np.degrees(yaw_fold)),  # 0: a face is square to the push direction, 45: a corner leads
    )


def _check_reproduction(results: list[dict], n: int = 50) -> list[dict]:
    rows = []
    for r in results:
        got = float(np.mean([e["success"] for e in r["episodes"][:n]]))
        rows.append(dict(policy=r["policy"], stored=r["stored_heldout_success"], rescored=got,
                         ok=r["stored_heldout_success"] is not None and got == r["stored_heldout_success"]))
    return rows


def analyse(results: list[dict], configs: list[dict]) -> dict:
    from scipy import stats

    n = len(configs)
    policies = []
    for r in results:
        ep = r["episodes"]
        cats = Counter(e["category"] for e in ep if not e["success"])
        policies.append(dict(
            group=r["group"], label=f"{r['experiment']}/{r['label']}", seed=r["seed"], policy=r["policy"],
            stored_heldout_success=r["stored_heldout_success"],
            success_first50=float(np.mean([e["success"] for e in ep[:50]])),
            success_200=float(np.mean([e["success"] for e in ep])),
            success_new150=float(np.mean([e["success"] for e in ep[50:]])),
            mean_final_dist_m=float(np.mean([e["final_dist"] for e in ep])),
            failures=int(sum(cats.values())), categories={c: cats.get(c, 0) for c in CATEGORIES}))

    groups, by_group = {}, {}
    for p in policies:
        by_group.setdefault(p["group"], []).append(p)
    for g, ps in by_group.items():
        cats = {c: sum(p["categories"][c] for p in ps) for c in CATEGORIES}
        groups[g] = dict(seeds=[p["seed"] for p in ps], per_seed_200=[p["success_200"] for p in ps],
                         **describe(p["success_200"] for p in ps),
                         first50=describe(p["success_first50"] for p in ps),
                         mean_final_dist_m=float(np.mean([p["mean_final_dist_m"] for p in ps])),
                         episodes=n * len(ps), failures=sum(cats.values()), categories=cats)
    comparisons = []
    for a, b, seeds in COMPARISONS:
        for key in ("success_200", "success_first50"):
            xa = [p[key] for p in by_group.get(a, []) if seeds is None or p["seed"] in seeds]
            xb = [p[key] for p in by_group.get(b, []) if seeds is None or p["seed"] in seeds]
            if len(xa) > 1 and len(xb) > 1:
                comparisons.append(dict(a=a, b=b, on=key, seeds="all" if seeds is None else f"{min(seeds)}-{max(seeds)}",
                                        **welch(xa, xb)))

    # Which setups fail? The setup is the unit: its failure rate over all policies against its parameters.
    fail = np.array([[not e["success"] for e in r["episodes"]] for r in results])  # policies x setups
    rate = fail.mean(axis=0)
    params = [setup_parameters(c) for c in configs]
    order = np.argsort(rate)
    third = n // 3
    parameters = {}
    for k in params[0]:
        v = np.array([p[k] for p in params])
        rho = stats.spearmanr(v, rate)
        by_v = np.argsort(v)
        w = np.tile(v, (len(results), 1))
        parameters[k] = dict(
            mean_failed_episodes=float(w[fail].mean()), mean_successful_episodes=float(w[~fail].mean()),
            spearman_rho=float(rho.statistic), spearman_p=float(rho.pvalue),
            failure_rate_low_third=float(rate[by_v[:third]].mean()),
            failure_rate_mid_third=float(rate[by_v[third:n - third]].mean()),
            failure_rate_high_third=float(rate[by_v[n - third:]].mean()),
            low_third_max=float(v[by_v[third - 1]]), high_third_min=float(v[by_v[n - third]]))
    hard = []
    for i in order[::-1]:
        if rate[i] < 0.5:
            break
        cats = Counter(r["episodes"][i]["category"] for r in results if not r["episodes"][i]["success"])
        per_group = {g: f"{sum(not r['episodes'][i]['success'] for r in results if r['group'] == g)}/"
                        f"{sum(r['group'] == g for r in results)}" for g in by_group}
        hard.append(dict(setup=int(i), failure_rate=float(rate[i]), failed_by_group=per_group, categories=dict(cats),
                         median_final_dist_m=float(np.median([r["episodes"][i]["final_dist"] for r in results])),
                         **params[i]))
    k_fail = fail.sum(axis=0)
    setups = dict(
        n_policies=len(results),
        failure_rate_first50=float(rate[:50].mean()), failure_rate_new150=float(rate[50:].mean()),
        never_failed=int((k_fail == 0).sum()), failed_by_1_to_4=int(((k_fail >= 1) & (k_fail <= 4)).sum()),
        failed_by_half_or_more=int((rate >= 0.5).sum()), failed_by_all=int((k_fail == len(results)).sum()),
        share_of_failures_in_hard_setups=float(k_fail[rate >= 0.5].sum() / max(k_fail.sum(), 1)),
        failures_per_setup=k_fail.tolist(), parameters=parameters, hard_setups=hard)

    # numbers behind each category, pooled over every failed episode
    detail = {}
    for c in CATEGORIES:
        eps = [e for r in results for e in r["episodes"] if e["category"] == c]
        if eps:
            detail[c] = dict(n=len(eps), **{f"median_{k}": float(np.median([e[k] for e in eps]))
                                            for k in ("final_dist", "min_dist", "init_dist", "max_disp", "along", "lateral")},
                             contact_end=float(np.mean([e["contact_end"] for e in eps])),
                             never_touched=float(np.mean([e["contact_steps"] == 0 for e in eps])),
                             final_within_near_miss=float(np.mean([e["final_dist"] <= SUCCESS_THRESHOLD_M + NEAR_MISS_M for e in eps])))
    # Tipping: how often the block ends on another face, and what that does to success.
    tipping = {}
    for g in list(by_group) + ["all"]:
        eps = [e for r in results if g in (r["group"], "all") for e in r["episodes"]]
        tip = np.array([ended_tipped(e) for e in eps])
        bad = np.array([not e["success"] for e in eps])
        t_fail = [e for e in eps if ended_tipped(e) and not e["success"]]
        tipping[g] = dict(
            episodes=len(eps), ended_tipped=int(tip.sum()), tipped_rate=float(tip.mean()),
            failure_rate_tipped=float(bad[tip].mean()), failure_rate_upright=float(bad[~tip].mean()),
            failures_tipped=int((bad & tip).sum()), failures_upright=int((bad & ~tip).sum()),
            tipped_failures_by_position=dict(Counter(categorise(e, by_position=True) for e in t_fail)),
            tipped_failures_tipped_outside_threshold=float(np.mean([e["dist_at_tip"] > SUCCESS_THRESHOLD_M for e in t_fail])),
            median_tip_step=float(np.median([e["tip_step"] for e in eps if ended_tipped(e)])),
            median_dist_at_tip_m=float(np.median([e["dist_at_tip"] for e in eps if ended_tipped(e)])))
    tip_rate = np.array([[ended_tipped(e) for e in r["episodes"]] for r in results]).mean(axis=0)
    rho = stats.spearmanr(tip_rate, rate)
    slender = np.array([p["slenderness"] for p in params])
    tipping["per_setup"] = dict(
        spearman_tip_rate_vs_failure_rate=dict(rho=float(rho.statistic), p=float(rho.pvalue)),
        setups_never_tipped=int((tip_rate == 0).sum()), setups_tipped_by_half_or_more=int((tip_rate >= 0.5).sum()),
        tip_rate_slenderness_le_1=float(tip_rate[slender <= 1].mean()),
        tip_rate_slenderness_1_to_1p25=float(tip_rate[(slender > 1) & (slender <= 1.25)].mean()),
        tip_rate_slenderness_gt_1p25=float(tip_rate[slender > 1.25].mean()),
        failure_rate_slenderness_le_1=float(rate[slender <= 1].mean()),
        failure_rate_slenderness_1_to_1p25=float(rate[(slender > 1) & (slender <= 1.25)].mean()),
        failure_rate_slenderness_gt_1p25=float(rate[slender > 1.25].mean()),
        n_slenderness=[int((slender <= 1).sum()), int(((slender > 1) & (slender <= 1.25)).sum()), int((slender > 1.25).sum())])
    for h in hard:
        h["tipped_rate"] = float(tip_rate[h["setup"]])

    return dict(
        n_setups=n, heldout_seed=HELDOUT_SEED, env_id=ENV_ID, env_kwargs=env_kwargs_used(),
        success_threshold_m=SUCCESS_THRESHOLD_M, reproduction=_check_reproduction(results),
        policies=policies, groups=groups, comparisons=comparisons,
        category_definitions=CATEGORIES, category_detail=detail, tipping=tipping, setups=setups)


def markdown(s: dict) -> str:
    pct = lambda x: f"{100 * x:.1f}%"
    L = [f"# Push policies rescored on {s['n_setups']} held-out setups", "",
         f"Setups from `make_configs({s['n_setups']}, HELDOUT_SEED={s['heldout_seed']})`; the first 50 are "
         "`experiments/heldout.json`. Success is the fixed check: block centre within "
         f"{s['success_threshold_m'] * 100:.0f} cm of the target at the last step.",
         f"Reproduction of the stored 50-setup scores: {sum(r['ok'] for r in s['reproduction'])}/{len(s['reproduction'])} "
         "policies match exactly.", "",
         "## Per policy", "", "| Group | Run | Seed | Stored 50 | First 50 | New 150 | All 200 | Mean final distance (cm) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for p in s["policies"]:
        L.append(f"| {p['group']} | {p['label']} | {p['seed']} | {pct(p['stored_heldout_success'])} | {pct(p['success_first50'])} | "
                 f"{pct(p['success_new150'])} | {pct(p['success_200'])} | {100 * p['mean_final_dist_m']:.2f} |")
    L += ["", "## Per reward (200 setups; sample SD, 95% t interval over seeds)", "",
          "| Reward | n | Mean | SD (points) | 95% CI | Mean on first 50 | Mean final distance (cm) |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for g, r in s["groups"].items():
        L.append(f"| {g} | {r['n']} | {pct(r['mean'])} | {100 * r['sd']:.1f} | {pct(r['ci95'][0])} to {pct(r['ci95'][1])} | "
                 f"{pct(r['first50']['mean'])} | {100 * r['mean_final_dist_m']:.2f} |")
    L += ["", "| Comparison (Welch) | Scores | Seeds | Difference (points) | t | df | p |", "| --- | --- | --- | --- | --- | --- | --- |"]
    L += [f"| {c['a']} vs {c['b']} | {c['on']} | {c['seeds']} (n={c['n_a']}, {c['n_b']}) | {100 * c['diff']:+.1f} | {c['t']:.2f} | "
          f"{c['df']:.1f} | {c['p']:.3f} |" for c in s["comparisons"]]
    L += ["", "## Failure categories", "", "Checked in this order; the first that applies is the category.", ""]
    L += [f"- `{c}`: {d}." for c, d in s["category_definitions"].items()]
    gs = list(s["groups"])
    L += ["", "| Category | " + " | ".join(f"{g} ({s['groups'][g]['failures']} of {s['groups'][g]['episodes']})" for g in gs) + " | All |",
          "| --- |" + " --- |" * (len(gs) + 1)]
    total = sum(s["groups"][g]["failures"] for g in gs)
    for c in s["category_definitions"]:
        cells = [f"{s['groups'][g]['categories'][c]} ({pct(s['groups'][g]['categories'][c] / max(s['groups'][g]['failures'], 1))})" for g in gs]
        k = sum(s["groups"][g]["categories"][c] for g in gs)
        L.append(f"| {c} | " + " | ".join(cells) + f" | {k} ({pct(k / max(total, 1))}) |")
    L += ["", "Medians within each category (cm):", "", "| Category | n | Start distance | Closest | Final | Block travel | "
          "Error along line | Error sideways | Arm touching at end | Arm never touched | Final within 3 cm |",
          "| --- |" + " --- |" * 10]
    for c, d in s["category_detail"].items():
        cm = lambda k: f"{100 * d['median_' + k]:.1f}"
        L.append(f"| {c} | {d['n']} | {cm('init_dist')} | {cm('min_dist')} | {cm('final_dist')} | {cm('max_disp')} | {cm('along')} | "
                 f"{cm('lateral')} | {pct(d['contact_end'])} | {pct(d['never_touched'])} | {pct(d['final_within_near_miss'])} |")
    tp = s["tipping"]
    L += ["", "## Tipping", "", "A block is tipped when it ends on another face (same test as the `tipped` category). "
          "Tipped blocks that end within 2 cm still count as successes under the fixed check.", "",
          "| Reward | Episodes ending tipped | Failure rate, tipped | Failure rate, upright | Failures tipped / upright | "
          "Where tipped failures ended (category ignoring the tip) |", "| --- |" + " --- |" * 5]
    for g in gs + ["all"]:
        d = tp[g]
        where = ", ".join(f"{c} {k}" for c, k in sorted(d["tipped_failures_by_position"].items(), key=lambda kv: -kv[1]))
        L.append(f"| {g} | {d['ended_tipped']} of {d['episodes']} ({pct(d['tipped_rate'])}) | {pct(d['failure_rate_tipped'])} | "
                 f"{pct(d['failure_rate_upright'])} | {d['failures_tipped']} / {d['failures_upright']} | {where} |")
    ps = tp["per_setup"]
    L += ["", f"Over all policies the block first tilts at a median of step {tp['all']['median_tip_step']:.0f} of 100, "
          f"{100 * tp['all']['median_dist_at_tip_m']:.1f} cm from the target; in "
          f"{pct(tp['all']['tipped_failures_tipped_outside_threshold'])} of tipped failures it tipped while still outside the threshold. "
          f"Per setup, tip rate against failure rate: Spearman rho {ps['spearman_tip_rate_vs_failure_rate']['rho']:+.2f} "
          f"(p = {ps['spearman_tip_rate_vs_failure_rate']['p']:.2g}). {ps['setups_never_tipped']} setups never tip, "
          f"{ps['setups_tipped_by_half_or_more']} tip for at least half the policies.", "",
          "| Slenderness (half height / smaller half width) | Setups | Tip rate | Failure rate |", "| --- | --- | --- | --- |"]
    L += [f"| {name} | {k} | {pct(ps['tip_rate_slenderness_' + key])} | {pct(ps['failure_rate_slenderness_' + key])} |"
          for name, key, k in zip(("at most 1", "1 to 1.25", "above 1.25"), ("le_1", "1_to_1p25", "gt_1p25"), ps["n_slenderness"])]
    st = s["setups"]
    L += ["", "## Which setups fail", "",
          f"Over {st['n_policies']} policies: {st['never_failed']} of {s['n_setups']} setups never fail, {st['failed_by_1_to_4']} "
          f"fail for 1 to 4 policies, {st['failed_by_half_or_more']} fail for at least half, {st['failed_by_all']} fail for all. "
          f"The setups failing for at least half hold {pct(st['share_of_failures_in_hard_setups'])} of all failures. "
          f"Failure rate on the original 50: {pct(st['failure_rate_first50'])}; on the 150 new ones: {pct(st['failure_rate_new150'])}.", "",
          "Failure rate of a setup (share of policies failing it) against its parameters. Thirds are of the 200 setups.", "",
          "| Parameter | Mean, failed episodes | Mean, successful | Spearman rho | p | Failure rate: low third | mid | high third |",
          "| --- |" + " --- |" * 7]
    for k, d in sorted(st["parameters"].items(), key=lambda kv: kv[1]["spearman_p"]):
        L.append(f"| {k} | {d['mean_failed_episodes']:.4g} | {d['mean_successful_episodes']:.4g} | {d['spearman_rho']:+.2f} | "
                 f"{d['spearman_p']:.2g} | {pct(d['failure_rate_low_third'])} (<= {d['low_third_max']:.3g}) | "
                 f"{pct(d['failure_rate_mid_third'])} | {pct(d['failure_rate_high_third'])} (>= {d['high_third_min']:.3g}) |")
    L += ["", "Setups that fail for at least half the policies (lengths in cm, mass in g):", "",
          "| Setup | Fails | " + " | ".join(gs) + " | Categories | Median final | Push | Outward | Block reach | Target reach | "
          "Mass | Friction | Half h | Half w min | Slender | Tipped |", "| --- |" + " --- |" * (13 + len(gs))]
    for h in st["hard_setups"]:
        cats = ", ".join(f"{c} {k}" for c, k in sorted(h["categories"].items(), key=lambda kv: -kv[1]))
        L.append(f"| {h['setup']} | {pct(h['failure_rate'])} | " + " | ".join(h["failed_by_group"][g] for g in gs) +
                 f" | {cats} | {100 * h['median_final_dist_m']:.1f} | {100 * h['push_distance']:.1f} | {100 * h['push_outward']:+.1f} | "
                 f"{100 * h['block_reach']:.1f} | {100 * h['target_reach']:.1f} | {1000 * h['mass']:.0f} | {h['friction']:.2f} | "
                 f"{100 * h['half_height']:.2f} | {100 * h['half_width_min']:.2f} | {h['slenderness']:.2f} | {pct(h['tipped_rate'])} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"worker processes (capped at {MAX_WORKERS})")
    p.add_argument("--from-cache", action="store_true", help="reuse episodes.json instead of running the policies")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)

    cache = args.out / "episodes.json"
    configs = all_configs()
    if args.from_cache:
        results = json.loads(cache.read_text())["policies"]
        for r in results:  # categories follow the current definitions
            for e in r["episodes"]:
                e["category"] = categorise(e)
    else:
        results = run(args.workers)
        args.out.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(dict(configs=configs, policies=results)))
    if not any(d.is_dir() and any(d.glob("*/seed*/policy.zip")) for d in RUNS.glob("push_rewards_firmup_*")):
        print("no runs/push_rewards_firmup_*/**/policy.zip on this machine; firm-up policies not rescored")

    bad = [r for r in _check_reproduction(results) if not r["ok"]]
    if bad:
        raise SystemExit("stored 50-setup scores not reproduced, nothing written:\n" +
                         "\n".join(f"  {r['policy']}: stored {r['stored']}, rescored {r['rescored']}" for r in bad))
    summary = analyse(results, configs)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    md = markdown(summary)
    (args.out / "summary.md").write_text(md)
    print(md)
    return summary


if __name__ == "__main__":
    main()
