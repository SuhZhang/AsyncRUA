"""Model interface for a native robot-use agent that generates one EEF command per call."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

ANGLES = ("roll", "pitch", "yaw")
State = dict[str, dict[str, float]]
Command = dict[str, dict[str, float]]
Frames = list[tuple[str, np.ndarray]]


@dataclass(frozen=True)
class Prediction:
    """Generated tokens, parsed relative command and timing on the engine clock.

    Fields are (name, value, elapsed_ms) in completion order. Both timestamps and
    duration start when the request is queued. Invalid forecasts can still supply a draft.
    """

    tokens: list[int]
    command: Command | None
    duration_ms: float
    fields: tuple[tuple[str, float, float], ...] = ()


class NativeRUA(Protocol):
    """One model instance per engine, shared across episodes."""

    def __init__(self, model: str, *, use_command_correction: bool) -> None: ...

    async def warmup(self) -> None: ...

    def reset(self, instruction: str) -> None:
        """Start a new history with the task instruction."""
        ...

    async def correct_command(self, state: State, frames: Frames, draft: list[int]) -> Prediction:
        """Revise the draft or decode from scratch. Commit the observation and valid response."""
        ...

    async def forecast_command(self, target: State) -> Prediction:
        """Draft the next command from the latest images and estimated state without changing history."""
        ...

    def close(self) -> None: ...
