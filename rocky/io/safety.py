"""Safety shim: the only path a joint target may take to a motor, real or simulated.

Pure numpy. No hardware or simulator imports, so it can be tested anywhere.

Every target goes through `SafetyShim.filter`, which in order:
  1. rejects non-finite or wrongly shaped targets (holds the last safe command),
  2. clamps to joint limits,
  3. caps per-step joint motion (speed cap) and how far the command may lead the
     measured position,
  4. rejects targets whose end-effector would leave the workspace box (holds).

`stop()` latches: until `reset()` is called every filtered command equals the
measured position (zero motion) and registered stop hooks (torque off) have fired.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

ForwardKinematics = Callable[[np.ndarray], np.ndarray]  # joint positions -> ee xyz


class WorkspaceViolation(ValueError):
    """An end-effector target lies outside the workspace box."""


@dataclass(frozen=True)
class SafetyLimits:
    joint_low: np.ndarray
    joint_high: np.ndarray
    workspace_low: np.ndarray  # xyz, robot base frame, metres
    workspace_high: np.ndarray
    max_joint_speed: float | np.ndarray = 1.0  # rad/s, scalar or per joint
    max_lead: float = 0.35  # rad the command may lead the measured position

    def __post_init__(self):
        for name in ("joint_low", "joint_high", "workspace_low", "workspace_high"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))
        object.__setattr__(self, "max_joint_speed", np.asarray(self.max_joint_speed, dtype=float))
        if self.joint_low.shape != self.joint_high.shape or self.joint_low.ndim != 1:
            raise ValueError("joint_low and joint_high must be 1-D and the same length")
        if np.any(self.joint_low > self.joint_high):
            raise ValueError("joint_low must be <= joint_high")
        if self.workspace_low.shape != (3,) or self.workspace_high.shape != (3,):
            raise ValueError("workspace box must be two xyz corners")
        if np.any(self.workspace_low > self.workspace_high):
            raise ValueError("workspace_low must be <= workspace_high")
        if np.any(self.max_joint_speed <= 0) or self.max_lead <= 0:
            raise ValueError("max_joint_speed and max_lead must be positive")

    @property
    def n_joints(self) -> int:
        return self.joint_low.shape[0]


@dataclass
class SafetyReport:
    """What the shim did to the most recent target."""

    clamped_limits: bool = False
    clamped_speed: bool = False
    rejected: str | None = None  # reason the target was refused, if it was

    @property
    def modified(self) -> bool:
        return self.clamped_limits or self.clamped_speed or self.rejected is not None


@dataclass
class SafetyShim:
    limits: SafetyLimits
    dt: float  # seconds between commands
    fk: ForwardKinematics | None = None  # enables the workspace check on joint targets
    last_command: np.ndarray | None = None
    last_report: SafetyReport = field(default_factory=SafetyReport)
    rejections: int = 0
    _stopped: bool = False
    _stop_hooks: list[Callable[[], None]] = field(default_factory=list)

    def __post_init__(self):
        if self.dt <= 0:
            raise ValueError("dt must be positive")

    # ---- stop -----------------------------------------------------------------
    @property
    def stopped(self) -> bool:
        return self._stopped

    def on_stop(self, hook: Callable[[], None]) -> None:
        """Register a callback (e.g. torque off) fired by `stop()`."""
        self._stop_hooks.append(hook)

    def stop(self) -> None:
        """Latch the stop. Every hook runs even if an earlier one raises."""
        self._stopped = True
        self.last_command = None
        errors = []
        for hook in self._stop_hooks:
            try:
                hook()
            except Exception as exc:  # keep cutting torque on the remaining hooks
                errors.append(exc)
        if errors:
            raise RuntimeError(f"stop hooks failed: {errors}")

    def reset(self, measured: Sequence[float] | None = None) -> None:
        """Clear a latched stop and re-seed the command from the measured position."""
        self._stopped = False
        self.last_command = None if measured is None else self._as_joints(measured)
        self.last_report = SafetyReport()

    # ---- checks ---------------------------------------------------------------
    def in_workspace(self, xyz: Sequence[float]) -> bool:
        return self.workspace_excess(xyz) == 0.0

    def workspace_excess(self, xyz: Sequence[float]) -> float:
        """Distance in metres by which a point lies outside the box (0 inside, inf if invalid)."""
        p = np.asarray(xyz, dtype=float)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            return float("inf")
        over = np.maximum(self.limits.workspace_low - p, 0) + np.maximum(p - self.limits.workspace_high, 0)
        return float(np.linalg.norm(over))

    def check_ee_target(self, xyz: Sequence[float]) -> np.ndarray:
        """Return the target as an array, or raise WorkspaceViolation."""
        if not self.in_workspace(xyz):
            raise WorkspaceViolation(
                f"end-effector target {np.asarray(xyz).tolist()} is outside the workspace box "
                f"{self.limits.workspace_low.tolist()} .. {self.limits.workspace_high.tolist()}"
            )
        return np.asarray(xyz, dtype=float)

    def max_step(self) -> np.ndarray:
        """Largest joint change allowed in one command period."""
        return np.broadcast_to(self.limits.max_joint_speed * self.dt, (self.limits.n_joints,))

    # ---- the one way out ------------------------------------------------------
    def filter(self, target: Sequence[float], measured: Sequence[float]) -> np.ndarray:
        """Turn a requested joint target into the command that is safe to send."""
        measured = self._as_joints(measured)
        report = SafetyReport()
        self.last_report = report

        if self._stopped:
            report.rejected = "stopped"
            return measured.copy()

        reference = measured if self.last_command is None else self.last_command
        hold = np.clip(reference, self.limits.joint_low, self.limits.joint_high)

        try:
            target = self._as_joints(target)
        except ValueError as exc:
            return self._reject(report, str(exc), hold)

        cmd = np.clip(target, self.limits.joint_low, self.limits.joint_high)
        report.clamped_limits = not np.array_equal(cmd, target)

        step = self.max_step()
        capped = np.clip(cmd, reference - step, reference + step)
        capped = np.clip(capped, measured - self.limits.max_lead, measured + self.limits.max_lead)
        capped = np.clip(capped, self.limits.joint_low, self.limits.joint_high)
        report.clamped_speed = not np.array_equal(capped, cmd)
        cmd = capped

        if self.fk is not None:
            excess = self.workspace_excess(self.fk(cmd))
            # Outside the box is refused, unless the arm is already outside and this
            # command moves it back toward the box (otherwise it could never recover).
            if excess > 0 and not excess < self.workspace_excess(self.fk(hold)):
                return self._reject(report, "end-effector would leave the workspace box", hold)

        self.last_command = cmd.copy()
        return cmd

    # ---- helpers --------------------------------------------------------------
    def _reject(self, report: SafetyReport, reason: str, hold: np.ndarray) -> np.ndarray:
        report.rejected = reason
        self.rejections += 1
        self.last_command = hold.copy()
        return hold.copy()

    def _as_joints(self, q: Sequence[float]) -> np.ndarray:
        arr = np.asarray(q, dtype=float)
        if arr.shape != (self.limits.n_joints,):
            raise ValueError(f"expected {self.limits.n_joints} joint values, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("joint values must be finite")
        return arr
