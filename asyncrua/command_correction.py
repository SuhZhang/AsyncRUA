"""Command Correction controls provisional motion until the updated command takes over."""

from __future__ import annotations

import math

from .controller import STEP_MS, ProvisionalMotion
from .native_rua import ANGLES, Command, Prediction, State

# Position fields use centimeters and orientation fields use radians.
TOLERANCE = {"x": 1.0, "y": 1.0, "z": 1.0, "roll": 0.05, "pitch": 0.05, "yaw": 0.05}


def brake_signal(forecast: Command, update: Prediction) -> float:
    """Time of the first completed field outside tolerance, relative to the update."""
    for name, value, elapsed_ms in update.fields:
        if name == "width":
            expected = forecast["gripper"]["width"]
            direction = (value > 0) - (value < 0)
            forecast_direction = (expected > 0) - (expected < 0)
            if direction != forecast_direction:
                return elapsed_ms
        elif abs(value - forecast["arm"][name]) > TOLERANCE[name]:
            return elapsed_ms
    return math.inf


def provisional_motion(
    forecast: Command, update: Prediction, state: State, anchor: State | None
) -> ProvisionalMotion:
    """Compute the control boundaries for the brake signal and the handoff."""
    arm = forecast["arm"].copy()
    if anchor is not None:
        # Preserve the forecast target after an early transition.
        for field in arm:
            gap = anchor["arm"][field] - state["arm"][field]
            if field in ANGLES:
                gap = (gap + math.pi) % (2 * math.pi) - math.pi
            arm[field] += gap

    signal = brake_signal(forecast, update)
    steps = math.ceil(min(signal, update.duration_ms) / STEP_MS)
    return {"arm": arm, "steps": steps, "braking": math.ceil(update.duration_ms / STEP_MS) - steps}
