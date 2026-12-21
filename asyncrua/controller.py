"""Execution timing, provisional motion, braking and motion blending on LIBERO."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypedDict

import numpy as np

if TYPE_CHECKING:
    from .adapters.panda import Panda

STEP_MS = 50.0
HALF_STEP_S = STEP_MS / 2000.0
Setpoint = tuple[np.ndarray, np.ndarray]  # World-frame position and quaternion.


class ProvisionalMotion(TypedDict):
    """Arm displacement and the control steps available before the handoff."""

    arm: dict[str, float]
    steps: int
    braking: int


class MotionBlend(TypedDict):
    """The updated target B, forecast displacement B to C and forecast availability."""

    target: dict[str, float]
    arm: dict[str, float]
    ready_ms: float


class ActionController:
    """Track one updated command, with optional provisional motion and blending."""

    MAX_SWITCH_DISTANCE_M = 0.04
    CORNER_DEVIATION_M = 0.0075
    OBSERVATION_OFFSET_M = 0.01
    MAX_BLEND_STEPS = 6

    def __init__(self, robot: Panda, budget: int, residual_ms: float, setpoint: Setpoint | None) -> None:
        self.robot = robot
        self.setpoint = setpoint if setpoint is not None else robot.pose
        self.budget = budget
        self.residual_ms = residual_ms
        self.reward = 0.0
        self.done = False
        self.execution_steps = self.idle_steps = 0
        self.provisional_steps = self.braking_steps = 0
        self.idle_before_ms = self.idle_after_ms = 0.0

    @property
    def remaining(self) -> int:
        return self.budget - self.execution_steps - self.idle_steps

    def _step(self, *, updated: bool = False, idle: bool = False) -> str | None:
        reward, outcome = self.robot.advance(updated=updated)
        self.done = outcome == "done"
        self.reward += reward
        if idle:
            self.idle_steps += 1
        else:
            self.execution_steps += 1
        return outcome

    def _wait(self, duration_ms: float) -> float:
        """Carry fractional idle time between waits. Clip the last wait at termination."""
        if duration_ms <= 0:
            return 0.0
        residual = self.residual_ms
        steps = max(0, math.floor((residual + duration_ms) / STEP_MS + 0.5))
        self.residual_ms += duration_ms - steps * STEP_MS
        available = self.remaining
        for j in range(min(available, steps)):
            self._step(idle=True)
            if self.done:
                return min(duration_ms, max(0.0, (j + 1) * STEP_MS - residual))
        if available < steps:
            return min(duration_ms, max(0.0, available * STEP_MS - residual))
        return duration_ms

    def _provisional_motion(self, motion: ProvisionalMotion, update_ms: float) -> None:
        """Move until the update or brake signal, then brake at the current pose if needed."""
        self.robot.target = self.robot.relative_target(motion["arm"])
        for _ in range(min(motion["steps"], self.remaining)):
            self._step()
            self.provisional_steps += 1
            if self.done or not self.remaining:
                return

        if motion["braking"]:
            self.robot.target = self.robot.pose
            while self.braking_steps < motion["braking"] and not self.robot.at_rest:
                self._step()
                self.braking_steps += 1
                if self.done or not self.remaining:
                    return

        # The robot may come to rest before the update is ready.
        self.idle_after_ms = self._wait(update_ms - self.execution_steps * STEP_MS)

    def execute(
        self,
        *,
        idle_ms: float,
        update_ms: float,
        provisional: ProvisionalMotion | None,
        blend: MotionBlend | None,
    ) -> str:
        """Advance one turn. Only the updated command may actuate the gripper."""
        updated = self.robot.target
        if blend is not None:
            self._prepare_blending(blend)

        self.robot.target = self.setpoint
        self.idle_before_ms = self._wait(idle_ms)
        if provisional is not None and not self.done and self.remaining:
            self._provisional_motion(provisional, update_ms)
        if self.done or not self.remaining:
            return "done" if self.done else "budget"

        # The handoff retains the original target, including displacement already covered.
        self.robot.target = updated
        handoff_ms = max(update_ms, self.execution_steps * STEP_MS)
        for step in range(1, min(self.robot.max_steps, self.remaining) + 1):
            outcome = self._step(updated=True)
            if outcome is not None:
                return outcome
            elapsed_ms = handoff_ms + step * STEP_MS
            if blend and elapsed_ms >= blend["ready_ms"] and self._blend(step):
                return "early_transition"
        return "budget" if not self.remaining else "timeout"

    def _prepare_blending(self, blend: MotionBlend) -> None:
        """A is the measured start, B the updated target, C the forecast target."""
        self.start, _ = self.robot.pose
        self.waypoint, _ = self.robot.target
        self.length_m = float(np.linalg.norm(self.waypoint - self.start))
        self.blending = self.length_m > 1e-3
        if not self.blending:
            return
        move = self.waypoint - self.start
        self.direction = move / self.length_m
        self.next_position = self.robot.world_position(blend["target"], blend["arm"])
        segment = self.next_position - self.waypoint
        length = float(np.linalg.norm(segment))
        cosine = float(segment @ move) / (length * self.length_m) if length > 1e-6 else 1.0
        self.corner_rad = math.acos(max(-1.0, min(1.0, cosine)))
        self.switch_step = None

    def _blend(self, step: int) -> bool:
        """Switch B to C before braking, then observe near the plane 1 cm short of B."""
        if not self.blending or self.robot.stalled:
            return False
        position, _ = self.robot.pose
        velocity = self.robot.velocity
        distance = self.length_m - float((position - self.start) @ self.direction)
        speed = max(0.0, float(velocity @ self.direction))
        if self.switch_step is None:
            threshold = min(self.MAX_SWITCH_DISTANCE_M, self.robot.braking_distance(speed, HALF_STEP_S))
            if self.corner_rad > 1e-6:
                threshold = min(threshold, self.CORNER_DEVIATION_M / math.sin(self.corner_rad / 2))
            if np.linalg.norm(self.next_position - position) < self.robot.braking_distance(
                np.linalg.norm(velocity)
            ):
                return False
            if distance > threshold or not self.robot.aligned:
                return False
            self.switch_step = step
            self.robot.switch_position(self.next_position)
        if distance - min(self.OBSERVATION_OFFSET_M, self.length_m / 2) <= speed * HALF_STEP_S:
            return True
        if step - self.switch_step >= self.MAX_BLEND_STEPS:
            self.blending = False
            self.robot.switch_position(self.waypoint)
        return False
