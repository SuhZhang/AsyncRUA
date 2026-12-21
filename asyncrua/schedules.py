"""SyncRUA and AsyncRUA on the logical clock of the paper."""

from __future__ import annotations

from typing import Any

from .command_correction import provisional_motion
from .controller import STEP_MS
from .libero import Episode, SimulatorCall
from .motion_blending import motion_blending
from .native_rua import NativeRUA, Prediction, State
from .speculative_forecasting import Forecast, estimate_target_state

MAX_TURNS = 100
TIMING_LIMIT_MS = 2000.0


def execute_turn(
    sim: SimulatorCall,
    state: State,
    update: Prediction,
    forecast: Forecast | None,
    next_prediction: Prediction | None,
    target: State,
) -> tuple[dict[str, Any], float, Forecast | None]:
    """Execute the measured events and carry the unfinished forecast time to the next turn."""
    assert update.command is not None
    prediction = forecast.prediction if forecast else None
    delay_ms = forecast.delay_ms if forecast else 0.0
    update_ms = update.duration_ms
    provisional = blend = None
    if update_ms <= TIMING_LIMIT_MS:
        if forecast and prediction and prediction.command is not None:
            provisional = provisional_motion(prediction.command, update, state, forecast.anchor)
        if next_prediction and next_prediction.command is not None:
            ready_ms = update_ms + next_prediction.duration_ms
            blend = motion_blending(update.command, next_prediction.command, target, ready_ms)

    # The simulator advances through R_t and W_t unless a request exceeds the timing limit.
    # Both intervals still contribute to the logical episode clock.
    paused = prediction is not None and prediction.duration_ms > TIMING_LIMIT_MS
    initial_idle_ms = 0.0 if paused else delay_ms
    if provisional is None and update_ms <= TIMING_LIMIT_MS:
        initial_idle_ms += update_ms
    result = sim(
        action=update.command,
        idle_ms=initial_idle_ms,
        update_ms=update_ms,
        provisional=provisional,
        blend=blend,
    )

    elapsed_ms = result["idle_before_ms"]
    if not paused and elapsed_ms < delay_ms:
        return result, elapsed_ms, None  # The episode ended while waiting for the forecast.
    if provisional is not None:
        update_wait_ms = result["idle_after_ms"]
    elif update_ms > TIMING_LIMIT_MS:
        update_wait_ms = update_ms
    else:
        update_wait_ms = elapsed_ms if paused else elapsed_ms - delay_ms

    # R_{t+1} = max(0, M_t + N_t - W_t - E_t * delta).
    following = None
    if next_prediction and not result["done"]:
        execution_ms = result["execution_steps"] * STEP_MS
        next_delay_ms = max(0.0, update_ms + next_prediction.duration_ms - update_wait_ms - execution_ms)
        anchor = target if result["outcome"] == "early_transition" else None
        following = Forecast(next_prediction, next_delay_ms, anchor)
    return result, delay_ms + update_wait_ms, following


class SyncRUA:
    """Wait for the updated command at every observation."""

    def __init__(self, policy: NativeRUA) -> None:
        self.policy = policy

    async def _forecast_command(self, target: State) -> Prediction | None:
        return None

    async def run(self, sim: SimulatorCall, episode: Episode, video: str | None = None) -> dict[str, Any]:
        """Run one closed-loop episode from observation through success or budget exhaustion."""
        suite, task, trial = episode
        obs = sim(suite=suite, task=task, trial=trial, video=video)
        self.policy.reset(obs["instruction"])
        forecast: Forecast | None = None
        idle_ms = 0.0
        counts = {k: 0 for k in ("execution_steps", "idle_steps", "provisional_steps", "braking_steps")}
        early_transitions = idle_free_transitions = 0
        success, reason = False, "turn_limit"
        for turn in range(1, MAX_TURNS + 1):
            state = obs["state"]
            draft = forecast.prediction.tokens if forecast else []
            update = await self.policy.correct_command(state, obs["frames"], draft)
            if update.command is None:
                idle_ms += (forecast.delay_ms if forecast else 0.0) + update.duration_ms
                reason = "invalid_command"
                break
            target = estimate_target_state(state, update.command)
            next_prediction = await self._forecast_command(target) if turn < MAX_TURNS else None
            obs, wait_ms, forecast = execute_turn(sim, state, update, forecast, next_prediction, target)
            idle_ms += wait_ms
            for key in counts:
                counts[key] += obs[key]
            idle_free_transitions += int(turn > 1 and wait_ms == 0)
            if obs["done"]:
                success = obs["success"]
                reason = "success" if success else "step_budget"
                break
            early_transitions += int(obs["outcome"] == "early_transition")
        return {
            "suite": suite,
            "task_id": task,
            "trial_id": trial,
            "success": success,
            "end_reason": reason,
            "num_turns": turn,
            "episode_ms": idle_ms + counts["execution_steps"] * STEP_MS,
            "idle_ms": idle_ms,
            **counts,
            "early_transitions": early_transitions,
            "transitions_without_idle_time": idle_free_transitions,
        }


class AsyncRUA(SyncRUA):
    """Forecast from the updated target and the latest views for the following turn."""

    async def _forecast_command(self, target: State) -> Prediction:
        return await self.policy.forecast_command(target)
