"""Learn a grasp in sim: search the pick-and-place routine's numbers on randomized copies of one object.

    result = search(env_kwargs, seed=0)          # the numbers that worked best, and how the search went
    score = evaluate(result["params"], heldout_configs(200, env_kwargs), env_kwargs)

The search is the cross-entropy method. Each round draws a population of parameter sets around the current
best guess, runs every one on the same batch of randomized setups (rocky.sim.pick_env), keeps the best
few, and moves the guess to them. A setup is scored 1 when the fixed success check passes; a failure earns
partial credit for getting the object off the table and near the target, so the first rounds have a slope
to climb, and a run in which the arm touched the table is worth half. That score only steers the search. Whether a skill is good enough is decided afterwards by the
success check alone, on held-out setups the search never saw.

Episodes take about 50 ms, so a search of a few thousand runs in a few minutes; `workers` spreads it over
processes.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rocky.sim.pick_env import OBJECT, PickPlaceSim
from rocky.skills.grasp import PARAM_RANGES, GraspParams, pick_place

SEARCH_SEED, VALIDATION_SEED, HELDOUT_SEED = 20_000, 30_000, 40_000  # setups for searching, choosing and the final score
NAMES = tuple(PARAM_RANGES)
_ENVS: dict[str, PickPlaceSim] = {}


def _env(env_kwargs: dict) -> PickPlaceSim:
    key = json.dumps(env_kwargs, sort_keys=True)
    if key not in _ENVS:
        _ENVS[key] = PickPlaceSim(**env_kwargs)
    return _ENVS[key]


def make_configs(n: int, seed: int, env_kwargs: dict) -> list[dict]:
    env, rng = _env(env_kwargs), np.random.default_rng(seed)
    return [env.sample_config(rng) for _ in range(n)]


def heldout_configs(n: int, env_kwargs: dict) -> list[dict]:
    return make_configs(n, HELDOUT_SEED, env_kwargs)


def run_episode(params: dict, config: dict, env_kwargs: dict) -> dict:
    """One pick-and-place in sim with these numbers; the outcome by the fixed check, and how far the routine got."""
    env = _env(env_kwargs)
    env.reset(config)
    result = pick_place(env, OBJECT, config["target_xy"], GraspParams.from_dict(params))
    return dict(env.outcome(), stage=result.data.get("stage"), message=result.message)


def _run_batch(job) -> list[dict]:
    params, configs, env_kwargs = job
    return [run_episode(params, c, env_kwargs) for c in configs]


def credit(outcome: dict) -> float:
    """What one episode is worth to the search: 1 for a success, less for a lift that ended near the target."""
    touched = 0.5 if outcome["arm_table_contacts"] else 1.0  # a grasp that drags the jaws on the table is worth half
    if outcome["success"]:
        return touched
    if not outcome["lifted"]:
        return 0.0
    return touched * (0.3 + 0.3 * max(0.0, 1.0 - outcome["final_dist_m"] / 0.10))


def evaluate(params: GraspParams | dict, configs: list[dict], env_kwargs: dict, pool=None) -> dict:
    """Success rate by the fixed check over `configs`, with where the failures stopped."""
    params = params.to_dict() if isinstance(params, GraspParams) else dict(params)
    if pool is None:
        outcomes = _run_batch((params, configs, env_kwargs))
    else:
        chunks = [configs[i::pool._max_workers] for i in range(pool._max_workers)]
        parts = list(pool.map(_run_batch, [(params, c, env_kwargs) for c in chunks if c]))
        outcomes = [o for part in parts for o in part]
        configs = [c for chunk in chunks for c in chunk]
    n = len(outcomes)
    return dict(success_rate=sum(o["success"] for o in outcomes) / n, lifted_rate=sum(o["lifted"] for o in outcomes) / n,
                mean_credit=float(np.mean([credit(o) for o in outcomes])), n=n,
                stages=dict(Counter(o["stage"] for o in outcomes)),
                shim_rejections=sum(o["shim_rejections"] for o in outcomes),
                touched_table=sum(bool(o["arm_table_contacts"]) for o in outcomes), outcomes=outcomes, configs=configs)


def breakdown(report: dict) -> dict:
    """Failures by what the setup was like, for whoever has to decide what to change."""
    out = {}
    rows = list(zip(report["configs"], report["outcomes"]))
    for label, value in (("object width (cm)", lambda c: 200 * c["half_size"][0]), ("object height (cm)", lambda c: 200 * c["half_size"][2]),
                         ("mass (g)", lambda c: 1000 * c["mass"]), ("friction", lambda c: c["friction"]),
                         ("distance from the base (cm)", lambda c: 100 * float(np.hypot(*c["object_xy"]))),
                         ("gripper torque (N m)", lambda c: c["grip_torque"])):
        values = np.array([value(c) for c, _ in rows])
        cut = float(np.median(values))
        low = [o["success"] for (c, o), v in zip(rows, values) if v <= cut]
        high = [o["success"] for (c, o), v in zip(rows, values) if v > cut]
        if low and high:
            out[label] = dict(split_at=round(cut, 3), success_below=round(float(np.mean(low)), 2), success_above=round(float(np.mean(high)), 2))
    return out


def _to_unit(params: dict, ranges: dict) -> np.ndarray:
    return np.array([(params[k] - ranges[k][0]) / (ranges[k][1] - ranges[k][0]) for k in NAMES]).clip(0, 1)


def _from_unit(u: np.ndarray, ranges: dict) -> dict:
    return {k: float(ranges[k][0] + np.clip(v, 0, 1) * (ranges[k][1] - ranges[k][0])) for k, v in zip(NAMES, u)}


def search(env_kwargs: dict, start: GraspParams | None = None, ranges: dict | None = None, rounds: int = 6,
           population: int = 24, elites: int = 6, setups: int = 24, validation: int = 100, seed: int = 0,
           workers: int = 1, log=print) -> dict:
    """Cross-entropy search over the grasp numbers. Returns the chosen `params`, its validation score, and the rounds."""
    ranges = {k: tuple(map(float, (ranges or {}).get(k, PARAM_RANGES[k]))) for k in NAMES}
    for k, (lo, hi) in ranges.items():
        if not PARAM_RANGES[k][0] <= lo < hi <= PARAM_RANGES[k][1]:
            raise ValueError(f"range for {k} must lie inside {PARAM_RANGES[k]}, got {(lo, hi)}")
    rng = np.random.default_rng(seed)
    mean = _to_unit((start or GraspParams()).to_dict(), ranges)
    std = np.full(len(NAMES), 0.3)
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    history, best = [], None
    try:
        for r in range(rounds):
            configs = make_configs(setups, SEARCH_SEED + 1000 * seed + r, env_kwargs)
            cands = [mean] + [np.clip(mean + std * rng.standard_normal(len(NAMES)), 0, 1) for _ in range(population - 1)]
            jobs = [(_from_unit(u, ranges), configs, env_kwargs) for u in cands]
            batches = list(pool.map(_run_batch, jobs)) if pool else [_run_batch(j) for j in jobs]
            credits = np.array([np.mean([credit(o) for o in b]) for b in batches])
            rates = np.array([np.mean([o["success"] for o in b]) for b in batches])
            order = np.argsort(-credits)
            top = np.array([cands[i] for i in order[:elites]])
            mean, std = top.mean(0), np.maximum(top.std(0), 0.03)
            history.append(dict(round=r + 1, best_success=float(rates[order[0]]), mean_success=float(rates.mean()),
                                guess_success=float(rates[0]), best_params=_from_unit(cands[order[0]], ranges)))
            log(f"  search round {r + 1}/{rounds}: best of {population} succeeded on {rates[order[0]]:.0%} of {setups} setups "
                f"(average {rates.mean():.0%})")
            if best is None or credits[order[0]] >= best[0]:
                best = (float(credits[order[0]]), cands[order[0]])
        # The final guess and the best single candidate are both tried on setups neither has seen; the better one is kept.
        val_configs = make_configs(validation, VALIDATION_SEED + seed, env_kwargs)
        finalists = [_from_unit(mean, ranges), _from_unit(best[1], ranges)]
        scored = [evaluate(p, val_configs, env_kwargs, pool) for p in finalists]
    finally:
        if pool:
            pool.shutdown()
    pick = int(np.argmax([s["mean_credit"] for s in scored]))
    chosen = GraspParams.from_dict(finalists[pick])
    log(f"  chosen numbers succeed on {scored[pick]['success_rate']:.0%} of {validation} validation setups")
    return dict(params=chosen.to_dict(), validation=scored[pick], ranges={k: list(v) for k, v in ranges.items()},
                rounds=history, episodes=rounds * population * setups + 2 * validation)
