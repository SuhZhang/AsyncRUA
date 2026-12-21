"""Motion Blending selects nearly aligned commands for an early target switch."""

from __future__ import annotations

import math

from .controller import MotionBlend
from .native_rua import ANGLES, Command, State

MIN_TRANSLATION_CM = 2.0
MAX_ROTATION_RAD = 0.10
MAX_TURN_DEG = 60.0


def motion_blending(action: Command, forecast: Command, target: State, ready_ms: float) -> MotionBlend | None:
    """Check command eligibility. The action controller tests the approach to the waypoint."""
    moves = []
    for command in (action, forecast):
        arm = command["arm"]
        if command["gripper"]["width"] or any(abs(arm[k]) > MAX_ROTATION_RAD for k in ANGLES):
            return None
        move = (arm["x"], arm["y"], arm["z"])
        if math.hypot(*move) < MIN_TRANSLATION_CM:
            return None
        moves.append(move)
    first, second = moves
    cosine = sum(x * y for x, y in zip(first, second)) / (math.hypot(*first) * math.hypot(*second))
    if math.degrees(math.acos(max(-1.0, min(1.0, cosine)))) > MAX_TURN_DEG:
        return None
    return {"target": target["arm"], "arm": forecast["arm"], "ready_ms": ready_ms}
