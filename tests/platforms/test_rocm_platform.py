# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Contracts for the built-in ROCm GR platform."""

from typing import Any

import pytest

from tests.helpers.native_platform import native_platform
from vllm_gr.platforms import compat

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _rocm() -> Any:
    from vllm_gr.platforms.rocm.platform import RocmGRPlatform

    return RocmGRPlatform


def test_rocm_probe_matches_only_the_native_rocm_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import cuda_platform_plugin, rocm_platform_plugin

    path = "vllm_gr.platforms.rocm.platform.RocmGRPlatform"
    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("ROCM", "cuda"))
    assert rocm_platform_plugin() == path
    assert cuda_platform_plugin() is None
    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("CUDA", "cuda"))
    assert rocm_platform_plugin() is None
    assert cuda_platform_plugin() is not None


def test_rocm_probe_ignores_platforms_without_is_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import vllm.platforms

    from vllm_gr.platforms import rocm_platform_plugin

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        SimpleNamespace(device_type="cuda", is_cuda=lambda: True),
    )
    assert rocm_platform_plugin() is None


def test_rocm_is_a_builtin_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import get_current_gr_platform

    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("ROCM", "cuda"))
    selected = get_current_gr_platform()
    assert type(selected) is _rocm()
    assert selected.backend_id == "rocm"


def test_rocm_reuses_the_cuda_gr_execution_paths() -> None:
    from vllm_gr.platforms.cuda.platform import CudaGRPlatform

    rocm = _rocm()()
    assert rocm.get_gr_worker_cls() == CudaGRPlatform().get_gr_worker_cls()
    assert rocm.canonical_constraint_backend == "cuda"


def test_rocm_platform_supplies_its_own_attention() -> None:
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_gr.platforms.cuda.platform import CudaGRPlatform
    from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionBackend

    rocm = _rocm()()
    assert rocm.get_attention_execution().__name__ == "vllm_gr.platforms.rocm.attention"
    path = rocm.get_gr_attention_backend_cls(None, None)
    backend = resolve_obj_by_qualname(path)
    assert issubclass(backend, BeamAttentionBackend) and backend is not BeamAttentionBackend
    assert not rocm.supports_short_suffix_attention
    assert CudaGRPlatform().supports_short_suffix_attention
    assert (
        CudaGRPlatform()
        .get_gr_attention_backend_cls(None, None)
        .endswith("beam_attn.BeamAttentionBackend")
    )


def test_shared_attention_code_has_no_rocm_branches() -> None:
    """ROCm differences belong to the ROCm platform package, not to shared GPU code."""
    from pathlib import Path

    from tests.helpers.paths import REPO_ROOT

    shared = [
        *Path(REPO_ROOT, "vllm_gr/v1/attention/backends").glob("*.py"),
        Path(REPO_ROOT, "vllm_gr/v1/worker/gr_context.py"),
        Path(REPO_ROOT, "vllm_gr/utils/accelerator.py"),
    ]
    markers = ("is_rocm", "platforms.rocm", "rocm_flash_attn")
    offenders = [
        path.name
        for path in shared
        if any(marker in path.read_text(encoding="utf-8") for marker in markers)
    ]
    assert offenders == []


@pytest.mark.parametrize(  # type: ignore[misc]
    ("installed", "accepted"),
    [
        ("0.30.0rc2+rocm101", True),
        ("0.30.0", True),
        ("0.30.0rc1", False),
        ("0.29.0", False),
        ("0.30.1", False),
    ],
)
def test_rocm_environment_check_accepts_rc2_and_release(
    monkeypatch: pytest.MonkeyPatch, installed: str, accepted: bool
) -> None:
    monkeypatch.setattr(compat, "installed_version", lambda name: installed)
    platform = _rocm()()
    if accepted:
        assert platform.check_environment() == {"vllm": installed, "platform": "rocm"}
    else:
        with pytest.raises(RuntimeError, match="Unsupported vllm version"):
            platform.check_environment()
