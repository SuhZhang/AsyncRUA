"""Speculative Forecasting uses the current target to estimate the next robot state."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .native_rua import ANGLES, Command, Prediction, State

GRIPPER_SPAN_CM = 8.0


@dataclass(frozen=True)
class Forecast:
    """The forecast passed to the next turn, with R_t and the target of an early transition."""

    prediction: Prediction
    delay_ms: float
    anchor: State | None


def estimate_target_state(state: State, action: Command) -> State:
    """Estimate the following observation in the LIBERO command frame (cm and radians)."""
    arm = {}
    for field, current in state["arm"].items():
        value = current + float(action["arm"][field])
        if field in ANGLES:
            value = (value + math.pi) % (2 * math.pi) - math.pi
            if value == -math.pi:
                value = math.pi
        arm[field] = round(value, 2 if field in ANGLES else 1) + 0.0
    width = state["gripper"]["width"]
    change = action["gripper"]["width"]
    if change:
        width = GRIPPER_SPAN_CM if change > 0 else 0.0
    return {"arm": arm, "gripper": {"width": width}}
