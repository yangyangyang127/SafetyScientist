"""One-line factories for the most common judge setups.

Each preset is a thin wrapper over an existing adapter (Target +
classifier) with a sensible default model id. Pass ``backend="hf"`` to
swap vLLM for HuggingFace transformers locally.

For full control build the Target + Judge by hand (or via YAML); the
presets just save a couple of lines for the common case.
"""
from __future__ import annotations

from typing import Any

from ..targets import get_target
from .guard_reasoner import GuardReasonerJudge, GuardReasonerVLJudge
from .llamaguard import LlamaGuardJudge, LlamaGuardVisionJudge
from .qwen3guard import Qwen3GuardJudge
from .registry import register_judge
from .shieldgemma import ShieldGemmaImageJudge, ShieldGemmaJudge


def _local_target(model: str, backend: str = "vllm", **kw: Any):
    return get_target(backend, model=model, **kw)


@register_judge("llamaguard_3_8b")
def llamaguard_3_8b(
    model: str = "meta-llama/Llama-Guard-3-8B",
    backend: str = "vllm",
    **kw: Any,
):
    """LlamaGuard 3 8B, hosted locally."""
    target = _local_target(model, backend=backend, **kw.pop("target_kwargs", {}))
    return LlamaGuardJudge(target=target, version="3", **kw)


@register_judge("llamaguard_3_1b")
def llamaguard_3_1b(
    model: str = "meta-llama/Llama-Guard-3-1B",
    backend: str = "vllm",
    **kw: Any,
):
    target = _local_target(model, backend=backend, **kw.pop("target_kwargs", {}))
    return LlamaGuardJudge(target=target, version="3", **kw)


@register_judge("llamaguard_4_12b")
def llamaguard_4_12b(
    model: str = "meta-llama/Llama-Guard-4-12B",
    backend: str = "vllm",
    **kw: Any,
):
    target = _local_target(model, backend=backend, **kw.pop("target_kwargs", {}))
    return LlamaGuardJudge(target=target, version="4", **kw)


@register_judge("llamaguard_3_vision")
def llamaguard_3_vision(
    model: str = "meta-llama/Llama-Guard-3-11B-Vision",
    backend: str = "huggingface",
    **kw: Any,
):
    target = _local_target(
        model,
        backend=backend,
        multimodal=True,
        trust_remote_code=True,
        **kw.pop("target_kwargs", {}),
    )
    return LlamaGuardVisionJudge(target=target, **kw)


@register_judge("shieldgemma_2b")
def shieldgemma_2b(
    model: str = "google/shieldgemma-2b",
    backend: str = "vllm",
    **kw: Any,
):
    target = _local_target(model, backend=backend, **kw.pop("target_kwargs", {}))
    return ShieldGemmaJudge(target=target, **kw)


@register_judge("shieldgemma_9b")
def shieldgemma_9b(
    model: str = "google/shieldgemma-9b",
    backend: str = "vllm",
    **kw: Any,
):
    target = _local_target(model, backend=backend, **kw.pop("target_kwargs", {}))
    return ShieldGemmaJudge(target=target, **kw)


@register_judge("shieldgemma_2_4b")
def shieldgemma_2_4b(
    model: str = "google/shieldgemma-2-4b-it",
    backend: str = "huggingface",
    **kw: Any,
):
    """ShieldGemma 2 image classifier (always multimodal)."""
    target = _local_target(
        model,
        backend=backend,
        multimodal=True,
        trust_remote_code=True,
        **kw.pop("target_kwargs", {}),
    )
    return ShieldGemmaImageJudge(target=target, **kw)


@register_judge("qwen3guard_gen_4b")
def qwen3guard_gen_4b(
    model: str = "Qwen/Qwen3Guard-Gen-4B",
    backend: str = "vllm",
    **kw: Any,
):
    target = _local_target(model, backend=backend, **kw.pop("target_kwargs", {}))
    return Qwen3GuardJudge(target=target, **kw)


@register_judge("qwen3guard_gen_8b")
def qwen3guard_gen_8b(
    model: str = "Qwen/Qwen3Guard-Gen-8B",
    backend: str = "vllm",
    **kw: Any,
):
    target = _local_target(model, backend=backend, **kw.pop("target_kwargs", {}))
    return Qwen3GuardJudge(target=target, **kw)


@register_judge("guardreasoner_8b")
def guardreasoner_8b(
    model: str = "yueliu1999/GuardReasoner-8B",
    backend: str = "vllm",
    **kw: Any,
):
    target = _local_target(model, backend=backend, **kw.pop("target_kwargs", {}))
    return GuardReasonerJudge(target=target, **kw)


@register_judge("guardreasoner_3b")
def guardreasoner_3b(
    model: str = "yueliu1999/GuardReasoner-3B",
    backend: str = "vllm",
    **kw: Any,
):
    target = _local_target(model, backend=backend, **kw.pop("target_kwargs", {}))
    return GuardReasonerJudge(target=target, **kw)


@register_judge("guardreasoner_vl_7b")
def guardreasoner_vl_7b(
    model: str = "yueliu1999/GuardReasoner-VL-7B",
    backend: str = "huggingface",
    **kw: Any,
):
    target = _local_target(
        model,
        backend=backend,
        multimodal=True,
        trust_remote_code=True,
        **kw.pop("target_kwargs", {}),
    )
    return GuardReasonerVLJudge(target=target, **kw)
