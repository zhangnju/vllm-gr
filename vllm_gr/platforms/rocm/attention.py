# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam attention for the ROCm GR platform.

``RocmGRPlatform`` returns this module from ``get_attention_execution()`` and
``RocmBeamAttentionBackend`` from ``get_gr_attention_backend_cls()``. Both reuse
the shared GPU primitives and differ only where ROCm FlashAttention does:

* it has FA2 semantics only, so the version is fixed and there is no FA3 prefill;
* it has no attention sinks;
* it is reached through the adapter in ``flash_attn.py``, whose LSE already has the
  canonical layout (no single-query GQA reordering);
* the CK paged-KV kernel needs 128-token KV blocks.
"""

from __future__ import annotations

from functools import partial

from vllm.v1.attention.backend import MultipleOf

from vllm_gr.v1.attention.backends import beam_attn_gpu as gpu
from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionBackend

from .flash_attn import ROCM_PAGED_KV_BLOCK_SIZE, flash_attn_varlen_func

#: ROCm FlashAttention through the vLLM call contract.
ROCM_FLASH_ATTN = gpu.FlashAttnOps(varlen=flash_attn_varlen_func, swaps_single_query_gqa_lse=False)

DECODE_MODE = gpu.DECODE_MODE
is_available = gpu.is_available
reshape_and_cache = gpu.reshape_and_cache
cache_unshared_kv = gpu.cache_unshared_kv

prefill_attention = partial(gpu.prefill_attention, ops=ROCM_FLASH_ATTN)
cascade_attention = partial(gpu.cascade_attention, ops=ROCM_FLASH_ATTN)


def get_flash_attn_version(
    *,
    requires_alibi: bool = False,
    head_size: int | None = None,
) -> int | None:
    """ROCm FlashAttention implements FA2 (vLLM itself reports no version here)."""
    return 2 if is_available() else None


def supports_sinks() -> bool:
    return False


def resolve_prefill_flash_attn_version(
    requested: int | str | None,
    decode_version: int,
    **_: object,
) -> int:
    """Prefill uses the decode version: ROCm provides FlashAttention 2 only."""
    from vllm_gr.config.validation import validate_prefill_flash_attn_version

    validate_prefill_flash_attn_version(requested)
    if requested in (None, "auto", decode_version):
        return decode_version
    raise ValueError(
        f"Cannot select prefill FlashAttention {requested}: ROCm provides FlashAttention 2 only"
    )


class RocmBeamAttentionBackend(BeamAttentionBackend):
    """Beam attention backend whose KV blocks suit the ROCm CK paged kernel."""

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [MultipleOf(ROCM_PAGED_KV_BLOCK_SIZE)]
