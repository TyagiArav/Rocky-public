"""Safety shim: the only path a joint target may take to a motor, real or simulated.

Pure numpy. No hardware or simulator imports, so it can be tested anywhere.

Every target goes through `SafetyShim.filter`, which in order:
  1. rejects non-finite or wrongly shaped targets (holds the last safe command),
  2. clamps to joint limits,
  3. caps per-step joint motion (speed cap) and how far the command may lead the
     measured position,
  4. keeps the end effector inside the workspace box: motion that would leave it is
     bent to slide along the wall, and held if no safe command exists.

Explicit Cartesian targets outside the box are refused outright (`check_ee_target`).

`stop()` latches: until `reset()` is called every filtered command equals the
measured position (zero motion) and registered stop hooks (torque off) have fired.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

WORKSPACE_MARGIN_M = 0.002  # corrected commands aim this far inside the box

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
    clamped_workspace: bool = False  # motion was bent to slide along the workspace box
    rejected: str | None = None  # reason the target was refused, if it was

    @property
    def modified(self) -> bool:
        return self.clamped_limits or self.clamped_speed or self.clamped_workspace or self.rejected is not None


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

        if self.fk is not None and self.workspace_excess(self.fk(cmd)) > 0:
            cmd = self._constrain_to_workspace(cmd, reference, measured, hold, report)
            if cmd is None:
                return self._reject(report, "end-effector would leave the workspace box", hold)

        self.last_command = cmd.copy()
        return cmd

    def preview(self, target: Sequence[float], measured: Sequence[float]) -> tuple[np.ndarray, SafetyReport]:
        """What `filter` would send for this target and its report, without sending it: the shim's state is
        left as it was. For planning a move in parts; the parts themselves still go through `filter`."""
        saved = (None if self.last_command is None else self.last_command.copy(), self.last_report, self.rejections)
        try:
            cmd = self.filter(target, measured)
            return cmd, self.last_report
        finally:
            self.last_command, self.last_report, self.rejections = saved

    # ---- helpers --------------------------------------------------------------
    def _constrain_to_workspace(self, cmd, reference, measured, hold, report) -> np.ndarray | None:
        """Bend a command whose end effector would leave the box so it slides along the wall.

        Freezing on every violation would trap a controller that keeps asking for the
        same motion. Instead the part of the motion that points out of the box is
        removed (via a numerical Jacobian of `fk`); the rest goes through. Returns
        None when no safe command is found, and the caller holds.
        """
        lim, step = self.limits, self.max_step()
        hold_excess = self.workspace_excess(self.fk(hold))
        if hold_excess > 0:  # already outside: only motion back toward the box is allowed
            return cmd if self.workspace_excess(self.fk(cmd)) < hold_excess else None

        margin = np.minimum(WORKSPACE_MARGIN_M, (lim.workspace_high - lim.workspace_low) / 4)
        fixed = cmd
        for _ in range(3):  # a few Newton steps: each removes the remaining out-of-box motion
            x = np.asarray(self.fk(fixed), dtype=float)
            if not np.all(np.isfinite(x)):
                return None
            wanted = np.clip(x, lim.workspace_low + margin, lim.workspace_high - margin)
            jac = np.empty((3, lim.n_joints))
            for i in range(lim.n_joints):
                bumped = fixed.copy()
                bumped[i] += 1e-4
                jac[:, i] = (np.asarray(self.fk(bumped), dtype=float) - x) / 1e-4
            if not np.all(np.isfinite(jac)):
                return None
            fixed = fixed + np.linalg.pinv(jac, rcond=1e-3) @ (wanted - x)
            fixed = np.clip(fixed, reference - step, reference + step)
            fixed = np.clip(fixed, measured - lim.max_lead, measured + lim.max_lead)
            fixed = np.clip(fixed, lim.joint_low, lim.joint_high)
            if self.workspace_excess(self.fk(fixed)) == 0:
                break
        for blend in (1.0, 0.5, 0.25, 0.1):  # still outside: back off toward the last safe command
            candidate = hold + blend * (fixed - hold)
            if np.all(np.isfinite(candidate)) and self.workspace_excess(self.fk(candidate)) == 0:
                report.clamped_workspace = True
                return candidate
        return None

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
