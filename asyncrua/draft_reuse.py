"""Realign a forecast with the generated prefix, falling back to suffix proposals.

The model verifies all proposals. Reusing a later span never skips verification.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import SuffixSpeculator

from .vllm_plugin import METHOD

DMAX = 256
WINDOW = 6
MIN_MATCH = 2


@triton.jit
def _draft_kernel(
    token_ids_ptr,  # *int32 [max_num_reqs, token_ids_stride]: each slot's prompt and output
    token_ids_stride,
    idx_mapping_ptr,  # *int32 [B]: batch row -> slot
    total_len_ptr,  # *int32 [max_num_reqs]: prompt + output tokens, this step's sampled ones included
    out_start_ptr,  # *int32 [max_num_reqs]: the request's prompt length
    num_sampled_ptr,  # *int32 [B]: tokens sampled this step (accepted + 1); 0: none
    last_sampled_ptr,  # *int64 [max_num_reqs]
    draft_ptr,  # *int32 [max_num_reqs, DMAX]
    draft_len_ptr,  # *int32 [max_num_reqs]: 0 without a draft
    drafts_ptr,  # *int64 [B, K]: in, suffix decoding's proposals; out, the draft's where it lines up
    num_valid_ptr,  # *int32 [B]: likewise, the proposals' real (non-filler) tokens
    WINDOW: tl.constexpr,
    MIN_MATCH: tl.constexpr,
    DMAX: tl.constexpr,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    if req < 0:
        return
    num_sampled = tl.load(num_sampled_ptr + b).to(tl.int64)

    # Score each continuation q using the most recent output tokens.
    draft_len = tl.load(draft_len_ptr + req).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    n_out = seq_len - tl.load(out_start_ptr + req).to(tl.int64)
    row = token_ids_ptr + req * token_ids_stride
    drow = draft_ptr + req * DMAX
    q = tl.arange(0, DMAX).to(tl.int64) + 1
    score = tl.zeros([DMAX], dtype=tl.int64)
    for t in tl.static_range(WINDOW):
        out_pos = seq_len - 1 - t
        out_ok = (t < n_out) & (out_pos >= 0)
        out_tok = tl.load(row + tl.maximum(out_pos, 0), mask=out_ok, other=-2)
        d_idx = q - 1 - t
        d_ok = out_ok & (d_idx >= 0) & (d_idx < draft_len)
        d_tok = tl.load(drow + tl.maximum(d_idx, 0), mask=d_ok, other=-3)
        score += (d_ok & (d_tok == out_tok)).to(tl.int64)
    R: tl.constexpr = 2 * DMAX
    dist = tl.minimum(tl.abs(q - n_out), R - 1)
    fits = (q < draft_len) & (score > 0) & (score >= tl.minimum(n_out, MIN_MATCH))
    # Break ties by proximity to the current index, then by the later candidate.
    key = tl.where(fits, score * (R * R) + (R - 1 - dist) * R + q, -1)
    best = tl.max(key, axis=0)
    use = (draft_len > 0) & (num_sampled > 0) & (n_out > 0) & (best >= 0)
    q_best = tl.where(use, best % R, 0)

    # Keep the suffix proposal when no alignment meets the threshold.
    k = tl.arange(0, K_PO2).to(tl.int64)
    idx = q_best + k
    valid = use & (k < K) & (idx < draft_len)
    tokens = tl.load(drow + idx, mask=valid, other=0).to(tl.int64)
    filler = tl.load(last_sampled_ptr + req)
    tl.store(drafts_ptr + b * K + k, tl.where(valid, tokens, filler), mask=use & (k < K))
    tl.store(num_valid_ptr + b, tl.sum(valid.to(tl.int32), axis=0), mask=use)


class CommandCorrectionSpeculator(SuffixSpeculator):
    """Use the forecast where it aligns with the output and suffix proposals elsewhere."""

    def __init__(self, vllm_config: Any, device: torch.device, req_states: Any) -> None:
        super().__init__(vllm_config, device, req_states)
        if self.enable_adaptive_verification:
            raise ValueError("speculative method asyncrua: adaptive verification is not supported")
        n = self.max_num_reqs
        self.draft = torch.zeros((n, DMAX), dtype=torch.int32, device=device)
        self.draft_len = torch.zeros(n, dtype=torch.int32, device=device)
        self.out_start = torch.zeros(n, dtype=torch.int32, device=device)
        _wrap_add_requests()

    def set_request(self, slot: int, prompt_len: int, sampling_params: Any) -> None:
        extra = getattr(sampling_params, "extra_args", None) or {}
        draft = (extra.get(METHOD) or [])[:DMAX]
        if draft:
            async_tensor_h2d(draft, out=self.draft[slot, : len(draft)])
        self.draft_len[slot].fill_(len(draft))
        self.out_start[slot].fill_(prompt_len)

    def reset_state(self) -> None:
        super().reset_state()
        self.draft_len.zero_()

    @torch.inference_mode()
    def propose(
        self,
        input_batch: Any,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: Any,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        drafts = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            **kwargs,
        )
        num_reqs = input_batch.num_reqs
        if kwargs.get("dummy_run") or num_reqs == 0:
            return drafts
        token_ids = self.req_states.all_token_ids.gpu
        _draft_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            input_batch.idx_mapping,
            self.req_states.total_len.gpu,
            self.out_start,
            num_sampled,
            last_sampled.view(-1),
            self.draft,
            self.draft_len,
            self.drafts,
            self.num_valid,
            WINDOW=WINDOW,
            MIN_MATCH=MIN_MATCH,
            DMAX=DMAX,
            K=self.num_speculative_steps,
            K_PO2=max(1, triton.next_power_of_2(self.num_speculative_steps)),
            num_warps=4,
        )
        return self.drafts[:num_reqs]


def _wrap_add_requests() -> None:
    """Pass each new request's draft to its slot after vLLM assigns the slot."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(GPUModelRunner, "_asyncrua_hook", False):
        return
    add_requests = GPUModelRunner.add_requests

    @functools.wraps(add_requests)
    def add_requests_with_drafts(runner: Any, scheduler_output: Any) -> None:
        add_requests(runner, scheduler_output)
        speculator = getattr(runner, "speculator", None)
        if isinstance(speculator, CommandCorrectionSpeculator):
            for new in scheduler_output.scheduled_new_reqs:
                slot = runner.req_states.req_id_to_index.get(new.req_id)
                if slot is not None:
                    speculator.set_request(slot, new.prompt_len, new.sampling_params)

    GPUModelRunner.add_requests = add_requests_with_drafts  # type: ignore[method-assign]
    GPUModelRunner._asyncrua_hook = True  # type: ignore[attr-defined]
