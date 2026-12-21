"""Fast-mode JSON actions on a streaming vLLM engine with per-field completion times."""

from __future__ import annotations

import itertools
import json
import os
import re
from importlib.resources import files
from pathlib import Path

from PIL import Image
from spar.edge_5090d import AnchoredVisualHistory, VisualTurnRecord
from spar.edge_5090d.fast_action_engine import IMG_PLACEHOLDER
from spar.inference import (
    DEFAULT_TURN_REMINDER,
    build_bpe_safe_json_header,
    format_robot_system_prompt,
    parse_and_validate_action,
)
from spar.rl_engine.envs import libero
from spar.rl_engine.envs.libero.controller import MotionController

from ..native_rua import Frames, Prediction, State

ENVIRONMENT = (files(libero) / "environment_prompt.md").read_text().strip()
SCHEMA = MotionController.SCHEMA
ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
HEADER = build_bpe_safe_json_header(SCHEMA)
FIELD = re.compile(r'"(\w+)":\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*[,}]')


class FastActionAdapter:
    """Decode relative commands and verify forecasts using the upstream Fast protocol."""

    def __init__(self, model: str, *, use_command_correction: bool) -> None:
        if not (Path(model) / "config.json").is_file():
            raise FileNotFoundError(f"Missing checkpoint at {model}. Run bash setup.sh model or use --model.")
        from nvidia import cu13

        cuda = next(iter(cu13.__path__))
        os.environ.setdefault("CUDA_HOME", cuda)
        os.environ["PATH"] = os.path.join(os.environ["CUDA_HOME"], "bin") + os.pathsep + os.environ["PATH"]
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
        os.environ.setdefault("FLASHINFER_NO_DOWNLOAD", "1")
        os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
        os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024**3))
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        from ..vllm_plugin import METHOD

        self.use_command_correction = use_command_correction
        self.ids = itertools.count()
        self.draft_key = METHOD
        self.engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=str(Path(model).resolve()),
                tensor_parallel_size=1,
                dtype="bfloat16",
                gpu_memory_utilization=0.88,
                max_model_len=131072,
                max_num_seqs=2,
                enable_prefix_caching=True,
                mamba_cache_mode="align",
                mm_processor_cache_gb=4.0,
                limit_mm_per_prompt={"image": 256},
                disable_log_stats=False,
                kernel_config={"enable_flashinfer_autotune": False},
                compilation_config={
                    "cudagraph_mode": "FULL_AND_PIECEWISE",
                    "cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16, 24, 32],
                    "cudagraph_mm_encoder": True,
                },
                speculative_config={
                    "method": METHOD if use_command_correction else "suffix",
                    "num_speculative_tokens": 24,
                    "suffix_decoding_max_cached_requests": 0,
                },
            )
        )

    def reset(self, instruction: str) -> None:
        self.history = AnchoredVisualHistory(format_robot_system_prompt(ENVIRONMENT, instruction))

    async def warmup(self) -> None:
        prompt = {
            "prompt": "<|im_start|>user\nWhat is the next action?<|im_end|>\n"
            + ASSISTANT
            + build_bpe_safe_json_header(None)
        }
        first, _ = await self._decode(prompt, [], 48)
        if self.use_command_correction:
            await self._decode(prompt, first.tokens, 48)

    async def _decode(self, prompt: dict, draft: list[int], limit: int = 160) -> tuple[Prediction, str]:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(
            temperature=0.0,
            max_tokens=limit,
            stop=["```"],
            include_stop_str_in_output=True,
            output_kind=RequestOutputKind.DELTA,
            extra_args={self.draft_key: draft} if draft else None,
        )
        tokens, fields = [], []
        text = HEADER
        elapsed = None
        async for piece in self.engine.generate(prompt, params, str(next(self.ids))):
            output, stats = piece.outputs[0], piece.metrics
            tokens.extend(output.token_ids)
            text += output.text
            if stats and stats.queued_ts and stats.last_token_ts:
                elapsed = 1000.0 * (stats.last_token_ts - stats.queued_ts)
            if draft:
                for name, raw in FIELD.findall(text)[len(fields) :]:
                    if elapsed is None:
                        raise RuntimeError("Missing vLLM field timestamp")
                    fields.append((name, float(raw), elapsed))
        if elapsed is None:
            raise RuntimeError("Missing vLLM timestamps. Check vLLM version and disable_log_stats.")
        try:
            action = parse_and_validate_action(text, SCHEMA)
        except (ValueError, OverflowError):
            action = None
        return Prediction(tokens, action, elapsed, tuple(fields)), text

    def _turn(self, state: State, images: list[Image.Image], image_ids: list[str]) -> VisualTurnRecord:
        compact = json.dumps(state) + "\n\n" + DEFAULT_TURN_REMINDER
        return VisualTurnRecord(
            user_compact_text=compact,
            user_full_text=compact + self.camera_labels,
            images=images,
            image_uuids=image_ids,
            assistant_text="",
        )

    async def _predict(self, turn: VisualTurnRecord, draft: list[int]) -> Prediction:
        """Decode against the committed prefix without changing the interaction history."""
        user = f"<|im_start|>user\n{turn.user_full_text}<|im_end|>\n"
        request = {
            "prompt": self.history.prompt_prefix + user + ASSISTANT + HEADER,
            "multi_modal_data": {"image": self.history.active_images + turn.images},
            "multi_modal_uuids": {"image": self.history.active_uuids + turn.image_uuids},
        }
        prediction, turn.assistant_text = await self._decode(request, draft)
        return prediction

    async def correct_command(self, state: State, frames: Frames, draft: list[int]) -> Prediction:
        self.camera_labels = "".join(f"[{name}]{IMG_PLACEHOLDER}" for name, _ in frames)
        images = [Image.fromarray(rgb) for _, rgb in frames]
        image_ids = [f"image-{next(self.ids)}" for _ in frames]
        turn = self._turn(state, images, image_ids)
        prediction = await self._predict(turn, draft)
        if prediction.command is not None:
            self.history.append_turn(turn)
        return prediction

    async def forecast_command(self, target: State) -> Prediction:
        # Reuse both the images and their cache keys. Never commit a hypothetical turn.
        latest = self.history.turns[-1]
        turn = self._turn(target, latest.images, latest.image_uuids)
        return await self._predict(turn, [])

    def close(self) -> None:
        self.engine.shutdown()
