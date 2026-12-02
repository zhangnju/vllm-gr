# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""ROCm platform extensions for GR.

ROCm tensors report ``device.type == "cuda"`` and vLLM's ROCm platform exposes
HIP through the ``torch.cuda`` API, so the CUDA Worker, ModelRunners, Beam
attention wrapper and constraint kernels are shared. This class inherits the
native ``RocmPlatform`` for hardware methods and reuses the CUDA GR methods.
What differs lives in this package: discovery, the accepted vLLM versions, and
the attention execution and backend class (``attention.py``) built on the ROCm
FlashAttention adapter (``flash_attn.py``).
"""

from __future__ import annotations

from importlib import import_module
from typing import cast

from vllm.platforms.rocm import RocmPlatform

from ..compat import SUPPORTED_ROCM_VLLM_VERSION_RANGE, check_vllm_runtime_range
from ..cuda.platform import CudaGRPlatform
from ..interface import BeamAttentionExecution, GRPlatform


class RocmGRPlatform(GRPlatform, RocmPlatform):
    native_platform_type = RocmPlatform
    backend_id = "rocm"
    beam_attention_layout = CudaGRPlatform.beam_attention_layout
    canonical_constraint_backend = CudaGRPlatform.canonical_constraint_backend
    default_use_v2_model_runner = CudaGRPlatform.default_use_v2_model_runner
    default_worker_decision = CudaGRPlatform.default_worker_decision
    supports_unconstrained = CudaGRPlatform.supports_unconstrained
    supports_dynamic_width = CudaGRPlatform.supports_dynamic_width
    # The fused short-suffix kernel needs NVIDIA Gluon; ROCm keeps the generic cascade.
    supports_short_suffix_attention = False

    # ROCm uses the CUDA-placement Worker, Runners and graphs.
    get_gr_worker_cls = CudaGRPlatform.get_gr_worker_cls
    check_and_update_gr_config = CudaGRPlatform.check_and_update_gr_config
    get_prefill_graph_runner_class = CudaGRPlatform.get_prefill_graph_runner_class

    @classmethod
    def get_gr_attention_backend_cls(
        cls, selected_backend, attn_selector_config, num_heads: int | None = None
    ) -> str:
        return "vllm_gr.platforms.rocm.attention.RocmBeamAttentionBackend"

    def get_attention_execution(self) -> BeamAttentionExecution:
        return cast(BeamAttentionExecution, import_module("vllm_gr.platforms.rocm.attention"))

    def check_environment(self) -> dict[str, str]:
        report = check_vllm_runtime_range(SUPPORTED_ROCM_VLLM_VERSION_RANGE)
        report["platform"] = "rocm"
        return report
