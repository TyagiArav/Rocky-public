"""A learned correction on top of a stored plan (a "residual policy"). Sim only.

The plan runs exactly as it always does. Between the plan and the robot sits `Residual`: a few times a second it shows a
small policy what the arm can sense, and the policy answers with a sideways shift of the gripper tip, at most CAP_M
from where the plan wants it. The shifted command still goes through the backend's own `command`, so through the
safety shim. With a shift of zero the run is the plan's own run, step for step.

`PlanResidualEnv` is that arrangement as a Gymnasium environment: one episode is one run of the plan on one randomized
setup (nudged before the arm reaches the object, most of the time), one action is the change in the shift, and the reward
comes once, at the end, from the plan's fixed goal checks (`TaskSim.judge`). The plan's own runs with no shift are the
demonstrations a learner starts from.

What the policy sees is what the real arm would have: its joints (as the tip's place), the overhead camera's view of
each object while the arm is not covering it (`can_see`), and what the plan is asking for. The simulator's truth is used
for the reward only. A learned policy never runs on the real arm from here (CLAUDE.md, rule 4).
"""

from __future__ import annotations

import queue
import threading

import gymnasium as gym
import numpy as np

from rocky.skills import plan as P
from rocky.skills import scripted as S

CAP_M = 0.025  # the tip is never shifted further than this from where the plan wants it
STEP_M = 0.004  # the shift changes by at most this per decision
EVERY = 5  # control steps between decisions (0.25 s at the real arm's control period)
MAX_DECISIONS = 400  # an episode is cut off here (100 s)
SCALE = 20.0  # metres -> observation units
NUDGE_WINDOW = (86, 125)  # control steps before the plan's arm first touches the object, as measured on held-out runs
OBS_DIM = 34


class _Abort(BaseException):
    """The episode was called off from outside; not an Exception, so no skill swallows it."""


class Residual:
    """A robot whose commands are shifted sideways by `offset` (metres, x and y of the tip). The plan above it is told
    the arm is where it asked: its own bookkeeping (has the command arrived, where is the tip) is kept free of the shift."""

    def __init__(self, robot, decide=None, every: int = EVERY):
        d = self.__dict__
        d["_robot"], d["_decide"], d["_every"] = robot, decide, int(every)
        d["offset"], d["n"], d["belief"], d["last"], d["visible"] = np.zeros(2), 0, {}, {}, {}
        d["plan_tip"], d["prev_tip"], d["prev_obj"] = None, None, {}
        d["names"] = list(robot.object_names())
        d["peak"] = 0.0
        d["tz"] = S._table_z(robot)

    def __getattr__(self, key):
        return getattr(self._robot, key)

    def __setattr__(self, key, value):
        if key in self.__dict__:
            self.__dict__[key] = value
        else:
            setattr(self._robot, key, value)

    # ---- what the plan calls ----------------------------------------------------------------
    def locate(self, name):
        p = np.asarray(self._robot.locate(name), dtype=float)
        if name in self.names:
            self.belief[name] = p[:2].copy()  # where the plan now has it
        return p

    def ee_pos(self):
        p = self._robot.ee_pos()
        p[:2] -= self.offset
        return p

    def _joint_shift(self, q5) -> np.ndarray:
        if not self.offset.any():
            return np.zeros(5)
        kin = self._robot.kin
        want = kin.fk(q5) + np.array([self.offset[0], self.offset[1], 0.0])
        dq = np.zeros(5)
        for _ in range(3):
            dq = dq + kin.ee_delta_to_joints(q5 + dq, want - kin.fk(q5 + dq))
        return dq

    def command(self, target):
        target = np.asarray(target, dtype=float)
        self.plan_tip = self._robot.kin.fk(target[:5])
        if self._decide is not None and self.n % self._every == 0:
            self.offset = np.clip(self.offset + np.clip(self._decide(self.observe()), -1.0, 1.0) * STEP_M, -CAP_M, CAP_M)
        self.n += 1
        self.peak = max(self.peak, float(np.linalg.norm(self.offset)))
        shift = np.append(self._joint_shift(target[:5]), 0.0)
        cmd = self._robot.command(target + shift)
        return cmd - shift

    # ---- what the policy is shown ---------------------------------------------------------------
    def observe(self) -> np.ndarray:
        r = self._robot
        see = getattr(r, "can_see", None)
        tip = r.ee_pos()
        first = not self.last
        for n in self.names:
            vis = first or see is None or bool(see(n))
            if vis:
                self.last[n] = np.asarray(r.locate(n), dtype=float)[:2]
            self.visible[n] = float(vis)
            self.belief.setdefault(n, self.last[n].copy())
        plan_tip = tip if self.plan_tip is None else self.plan_tip
        prev_tip = plan_tip if self.prev_tip is None else self.prev_tip
        out = [(tip[2] - self.tz) * SCALE, *((plan_tip[:2] - tip[:2]) * SCALE), *((plan_tip[:2] - prev_tip[:2]) * SCALE * 5),
               *(self.offset / CAP_M), min(self.n / (MAX_DECISIONS * self._every), 1.0)]
        a = self.last[self.names[0]]
        for n in self.names[:2]:
            p, spec, yaw = self.last[n], r.object_spec(n), S._yaw(r, n)
            size = np.asarray(spec.aabb, dtype=float)
            out += [*((tip[:2] - p) * SCALE), *((p - self.belief[n]) * SCALE), *((p - self.prev_obj.get(n, p)) * SCALE * 5), self.visible[n],
                    *(size * SCALE), np.cos(2 * yaw), np.sin(2 * yaw)]
            self.prev_obj[n] = p.copy()
        b = self.last[self.names[1]] if len(self.names) > 1 else a
        out += [*((b - a) * SCALE)]
        self.prev_tip = plan_tip.copy()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[: len(out)] = out
        return obs


def run_with_policy(env, plan: dict, goal, config: dict, decide) -> dict:
    """One run of a plan on a TaskSim setup with the residual in place; `decide(obs) -> action` (None: no residual)."""
    goal, extra = goal if isinstance(goal, tuple) else (goal, ())
    env.reset(config)
    robot = Residual(env, decide)
    try:
        result = P.run_plan(robot, plan)
        ran, message = result.success, result.message
    except _Abort:
        raise
    except Exception as exc:
        ran, message = False, f"{type(exc).__name__}: {exc}"
    try:
        env.settle(0.6)
    except Exception:
        pass
    out = env.judge(goal, extra)
    out.update(ran=ran, message=message, retries=0, events=[], seconds=round(len(env.trace["gripper"]) * env.trace["dt"], 2),
               disturbance=env.trace.get("disturbance"), decisions=-(-robot.n // robot._every), largest_shift_cm=round(robot.peak * 100, 2))
    return out


class PlanResidualEnv(gym.Env):
    """One episode = one run of a library plan on one randomized setup, with the policy choosing the shift."""

    metadata = {"render_modes": []}

    def __init__(self, entry: dict, env_kwargs: dict, seed: int = 0, nudged: float = 0.8):
        from rocky.sim.task_env import TaskSim

        self.sim = TaskSim(**env_kwargs)
        self.plan, self.goal = entry["plan"], (entry["goal"], tuple(entry.get("beyond") or []))
        self.target = P.first_object(self.plan, [o["name"] for o in entry["objects"]])
        self.rng = np.random.default_rng(seed)
        self.nudged = float(nudged)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._thread, self._to_main, self._to_worker = None, None, None
        self._obs, self._count = np.zeros(OBS_DIM, np.float32), 0

    def sample(self) -> dict:
        cfg = self.sim.sample_config(self.rng)
        if self.rng.uniform() < self.nudged:
            d = self.sim.sample_disturbance(self.rng, "nudge", self.target, int(self.rng.uniform(*NUDGE_WINDOW)), config=cfg)
            if d:
                cfg = dict(cfg, disturb=d)
        return cfg

    def _decide(self, obs):
        self._to_main.put(("obs", obs))
        action = self._to_worker.get()
        if action is None:
            raise _Abort()
        return np.asarray(action, dtype=float)

    def _work(self, config):
        try:
            out = run_with_policy(self.sim, self.plan, self.goal, config, self._decide)
        except _Abort:
            return
        self._to_main.put(("done", out))

    def _stop(self):
        if self._thread is not None and self._thread.is_alive():
            self._to_worker.put(None)
            self._thread.join()
        self._thread = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._stop()
        for _ in range(20):
            config = (options or {}).get("config") or self.sample()
            self._to_main, self._to_worker = queue.Queue(), queue.Queue()
            self._thread = threading.Thread(target=self._work, args=(config,), daemon=True)
            self._thread.start()
            kind, payload = self._to_main.get()
            if kind == "obs":
                self._obs, self._count = payload, 0
                return payload, {}
            self._thread.join()  # the plan ended before it sent a command: nothing to learn from, take another setup
        raise RuntimeError("no setup on which the plan sends a command")

    def step(self, action):
        self._count += 1
        if self._count >= MAX_DECISIONS:
            self._stop()
            return self._obs, 0.0, True, False, dict(is_success=False, cut_off=True)
        self._to_worker.put(np.asarray(action, dtype=float))
        kind, payload = self._to_main.get()
        cost = 0.002 * float(np.sum(np.square(action)))
        if kind == "obs":
            self._obs = payload
            return payload, -cost, False, False, {}
        self._thread.join()
        self._thread = None
        reward = float(payload["success"]) + 0.5 * float(payload["grade"]) - cost
        return self._obs, reward, True, False, dict(is_success=bool(payload["success"]), result=payload)

    def close(self):
        self._stop()


def make_env(entry: dict, env_kwargs: dict, seed: int, nudged: float = 0.8) -> PlanResidualEnv:
    return PlanResidualEnv(entry, env_kwargs, seed, nudged)


def load_policy(path):
    """A saved policy as `decide(obs) -> action`, the same answer every time for the same observation."""
    import torch
    from stable_baselines3 import SAC

    torch.set_num_threads(1)
    model = SAC.load(str(path), device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]
