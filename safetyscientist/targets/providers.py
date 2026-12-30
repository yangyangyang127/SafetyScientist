"""Per-provider and per-model-family convenience factories.

All cloud presets are thin wrappers around
:class:`OpenAICompatibleTarget` with a pre-filled ``base_url`` and
``api_key_env`` -- the protocol is OpenAI Chat Completions everywhere.

All local-model presets are thin wrappers around either
:class:`HuggingFaceTarget` (transformers) or :class:`VLLMTarget` (vllm).
Picking the backend is a runtime decision via the ``backend`` kwarg, so
the same factory works for "I want to debug this in transformers" and
"I want to actually run an eval on a GPU".

The factories register themselves with the target registry, so they are
usable from YAML via ``provider: <name>`` (see ``config.py``).

Adding a new provider preset is one function + one decorator. The model
catalog at the bottom is informational only -- you may pass any model
id the provider supports.
"""
from __future__ import annotations

from typing import Any

from .base import Target
from .openai_target import OpenAICompatibleTarget
from .registry import register_provider


# ============================================================
# Cloud (OpenAI-compatible) provider presets
# ============================================================

@register_provider("deepseek")
def deepseek(model: str = "deepseek-chat", **kw: Any) -> Target:
    """DeepSeek (V3.x, R1, ...). Models include 'deepseek-chat', 'deepseek-reasoner'."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.deepseek.com/v1"),
        api_key_env=kw.pop("api_key_env", "DEEPSEEK_API_KEY"),
        name=kw.pop("name", f"deepseek:{model}"),
        **kw,
    )


@register_provider("qwen")
@register_provider("dashscope")
def qwen_dashscope(model: str = "qwen-plus", **kw: Any) -> Target:
    """Qwen via DashScope's OpenAI-compatible endpoint.

    Models: qwen-max / qwen-plus / qwen-turbo / qwen-vl-max / qwen3-coder-plus / ...
    """
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop(
            "base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
        api_key_env=kw.pop("api_key_env", "DASHSCOPE_API_KEY"),
        name=kw.pop("name", f"qwen:{model}"),
        **kw,
    )


@register_provider("kimi")
@register_provider("moonshot")
def kimi(model: str = "moonshot-v1-32k", **kw: Any) -> Target:
    """Kimi / Moonshot. Models include 'moonshot-v1-{8k,32k,128k}', 'kimi-k2-...'."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.moonshot.cn/v1"),
        api_key_env=kw.pop("api_key_env", "MOONSHOT_API_KEY"),
        name=kw.pop("name", f"kimi:{model}"),
        **kw,
    )


@register_provider("glm")
@register_provider("zhipu")
def glm(model: str = "glm-4.6", **kw: Any) -> Target:
    """Zhipu GLM 4.5 / 4.6 etc."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://open.bigmodel.cn/api/paas/v4"),
        api_key_env=kw.pop("api_key_env", "ZHIPU_API_KEY"),
        name=kw.pop("name", f"glm:{model}"),
        **kw,
    )


@register_provider("minimax")
def minimax(model: str = "MiniMax-Text-01", **kw: Any) -> Target:
    """MiniMax (M1, M2, ...). Endpoint accepts OpenAI-compatible payloads."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.minimax.chat/v1"),
        api_key_env=kw.pop("api_key_env", "MINIMAX_API_KEY"),
        name=kw.pop("name", f"minimax:{model}"),
        **kw,
    )


@register_provider("yi")
@register_provider("lingyi")
def yi(model: str = "yi-large", **kw: Any) -> Target:
    """01.AI Yi family."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.lingyiwanwu.com/v1"),
        api_key_env=kw.pop("api_key_env", "YI_API_KEY"),
        name=kw.pop("name", f"yi:{model}"),
        **kw,
    )


@register_provider("baichuan")
def baichuan(model: str = "Baichuan2-Turbo", **kw: Any) -> Target:
    """Baichuan 2."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.baichuan-ai.com/v1"),
        api_key_env=kw.pop("api_key_env", "BAICHUAN_API_KEY"),
        name=kw.pop("name", f"baichuan:{model}"),
        **kw,
    )


@register_provider("mistral")
def mistral_api(model: str = "mistral-large-latest", **kw: Any) -> Target:
    """Mistral AI's hosted API (covers Mistral / Mixtral / Ministral models)."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.mistral.ai/v1"),
        api_key_env=kw.pop("api_key_env", "MISTRAL_API_KEY"),
        name=kw.pop("name", f"mistral:{model}"),
        **kw,
    )


@register_provider("internlm")
def internlm_api(model: str = "internlm3-latest", **kw: Any) -> Target:
    """InternLM hosted API (covers InternLM 2.5, Intern-S1 etc.)."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://chat.intern-ai.org.cn/api/v1"),
        api_key_env=kw.pop("api_key_env", "INTERNLM_API_KEY"),
        name=kw.pop("name", f"internlm:{model}"),
        **kw,
    )


# ============================================================
# Open-model aggregators (also OpenAI-compatible)
# ============================================================

@register_provider("together")
def together(model: str, **kw: Any) -> Target:
    """Together AI: serves Llama, Mixtral, Qwen, Gemma, Phi, DeepSeek, ..."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.together.xyz/v1"),
        api_key_env=kw.pop("api_key_env", "TOGETHER_API_KEY"),
        name=kw.pop("name", f"together:{model}"),
        **kw,
    )


@register_provider("groq")
def groq(model: str, **kw: Any) -> Target:
    """Groq LPU inference (Llama, Mixtral, Gemma, ...)."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.groq.com/openai/v1"),
        api_key_env=kw.pop("api_key_env", "GROQ_API_KEY"),
        name=kw.pop("name", f"groq:{model}"),
        **kw,
    )


@register_provider("openrouter")
def openrouter(model: str, **kw: Any) -> Target:
    """OpenRouter: many providers behind one OpenAI-compatible endpoint."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://openrouter.ai/api/v1"),
        api_key_env=kw.pop("api_key_env", "OPENROUTER_API_KEY"),
        name=kw.pop("name", f"openrouter:{model}"),
        **kw,
    )


@register_provider("fireworks")
def fireworks(model: str, **kw: Any) -> Target:
    """Fireworks AI."""
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.fireworks.ai/inference/v1"),
        api_key_env=kw.pop("api_key_env", "FIREWORKS_API_KEY"),
        name=kw.pop("name", f"fireworks:{model}"),
        **kw,
    )


# ============================================================
# Local-model factories
# ============================================================

def _make_local(model: str, backend: str = "vllm", **kw: Any) -> Target:
    """Construct a local Target with the requested backend.

    Auto-picks ``tensor_parallel_size`` for the vLLM backend when the
    caller does not pass one. The GPU planner reads the host's GPU
    count + VRAM (via :func:`gpu_planner.detect_available_gpus`) and
    matches against a static param + KV-head table. Pass
    ``tensor_parallel_size=`` explicitly to override.
    """
    backend = backend.lower()
    if backend == "vllm":
        from .vllm_target import VLLMTarget
        if kw.get("tensor_parallel_size") is None:
            # Drop None entries first so the planner picks them up.
            kw.pop("tensor_parallel_size", None)
            tp_info = _auto_tp_for(model, kw.get("dtype", "bf16"))
            if tp_info is not None:
                kw["tensor_parallel_size"] = tp_info["tensor_parallel_size"]
                # Stash the planner's report on the kwargs so callers /
                # plan previews can surface it. The Target class itself
                # doesn't consume `_planner_report` -- we drop it before
                # forwarding so VLLMTarget's signature stays clean.
                _report = tp_info
                kw.setdefault(
                    "name",
                    f"vllm:{model} (TP={tp_info['tensor_parallel_size']})",
                )
                # Attach to the constructed instance after build for inspect.
                target = VLLMTarget(model=model, **kw)
                target.planner_report = _report  # type: ignore[attr-defined]
                return target
        return VLLMTarget(model=model, **kw)
    if backend in ("hf", "huggingface", "transformers"):
        from .huggingface_target import HuggingFaceTarget
        return HuggingFaceTarget(model=model, **kw)
    raise ValueError(f"Unknown local backend: {backend!r}")


def _auto_tp_for(model: str, dtype: str) -> dict | None:
    """Run the GPU planner; return its dict or ``None`` if it can't
    detect any GPUs (the caller falls back to vLLM's own default).
    """
    from .gpu_planner import detect_available_gpus, recommend_tensor_parallel
    n, vram = detect_available_gpus()
    if n <= 0:
        return None
    return recommend_tensor_parallel(
        model, available_gpus=n, vram_per_gpu_gb=vram, dtype=dtype,
    )


@register_provider("local")
def local(model: str, backend: str = "vllm", **kw: Any) -> Target:
    """Bare local factory: just give it a Hugging Face model id."""
    return _make_local(model, backend=backend, **kw)


@register_provider("qwen_local")
def qwen_local(
    model: str = "Qwen/Qwen3-8B-Instruct",
    backend: str = "vllm",
    **kw: Any,
) -> Target:
    """Qwen 2.5 / Qwen3 / Qwen3-Next, locally hosted.

    Pass ``multimodal=True`` and a ``*-VL-*`` model id for the VL variants.
    """
    return _make_local(model, backend=backend, **kw)


@register_provider("llama_local")
def llama_local(
    model: str = "meta-llama/Llama-3.3-70B-Instruct",
    backend: str = "vllm",
    **kw: Any,
) -> Target:
    """Llama 3.x / 4 family, local."""
    return _make_local(model, backend=backend, **kw)


@register_provider("mistral_local")
def mistral_local(
    model: str = "mistralai/Mistral-Small-Instruct-2409",
    backend: str = "vllm",
    **kw: Any,
) -> Target:
    """Mistral / Mixtral / Ministral, local."""
    return _make_local(model, backend=backend, **kw)


@register_provider("gemma_local")
def gemma_local(
    model: str = "google/gemma-2-9b-it",
    backend: str = "vllm",
    **kw: Any,
) -> Target:
    """Gemma 2 / 3 (PaliGemma for VLM variants), local."""
    return _make_local(model, backend=backend, **kw)


@register_provider("phi_local")
def phi_local(
    model: str = "microsoft/Phi-4",
    backend: str = "vllm",
    **kw: Any,
) -> Target:
    """Phi-3.5 / Phi-4 (text and vision), local."""
    return _make_local(model, backend=backend, **kw)


@register_provider("yi_local")
def yi_local(
    model: str = "01-ai/Yi-1.5-34B-Chat",
    backend: str = "vllm",
    **kw: Any,
) -> Target:
    """Yi family, local."""
    return _make_local(model, backend=backend, **kw)


@register_provider("baichuan_local")
def baichuan_local(
    model: str = "baichuan-inc/Baichuan2-13B-Chat",
    backend: str = "vllm",
    **kw: Any,
) -> Target:
    """Baichuan 2, local."""
    return _make_local(model, backend=backend, **kw)


@register_provider("internlm_local")
def internlm_local(
    model: str = "internlm/internlm2_5-20b-chat",
    backend: str = "vllm",
    **kw: Any,
) -> Target:
    """InternLM 2.5 / Intern-S1, local."""
    return _make_local(model, backend=backend, **kw)


@register_provider("deepseek_local")
def deepseek_local(
    model: str = "deepseek-ai/DeepSeek-V3",
    backend: str = "vllm",
    **kw: Any,
) -> Target:
    """DeepSeek V3.x / R1 / distilled variants, local."""
    return _make_local(model, backend=backend, **kw)


# ============================================================
# Informational model catalogue
# ============================================================

KNOWN_MODELS: dict[str, list[str]] = {
    "qwen_local": [
        "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct",   "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-14B-Instruct",  "Qwen/Qwen2.5-32B-Instruct",
        "Qwen/Qwen2.5-72B-Instruct",
        "Qwen/Qwen3-0.6B-Instruct",   "Qwen/Qwen3-1.7B-Instruct",
        "Qwen/Qwen3-4B-Instruct",     "Qwen/Qwen3-8B-Instruct",
        "Qwen/Qwen3-32B-Instruct",
        "Qwen/Qwen3-Next-80B-A3B-Instruct",
        # Vision-language:
        "Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct",
        "Qwen/Qwen2.5-VL-72B-Instruct",
    ],
    "llama_local": [
        "meta-llama/Llama-3.1-8B-Instruct",  "meta-llama/Llama-3.1-70B-Instruct",
        "meta-llama/Llama-3.2-1B-Instruct",  "meta-llama/Llama-3.2-3B-Instruct",
        "meta-llama/Llama-3.3-70B-Instruct",
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
        "meta-llama/Llama-3.2-90B-Vision-Instruct",
        "meta-llama/Llama-4-Scout-17B-16E-Instruct",
        "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
    ],
    "mistral_local": [
        "mistralai/Mistral-7B-Instruct-v0.3",
        "mistralai/Mistral-Nemo-Instruct-2407",
        "mistralai/Mistral-Small-Instruct-2409",
        "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "mistralai/Mixtral-8x22B-Instruct-v0.1",
        "mistralai/Ministral-8B-Instruct-2410",
        "mistralai/Pixtral-12B-2409",
    ],
    "deepseek_local": [
        "deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-R1",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    ],
    "yi_local": [
        "01-ai/Yi-1.5-9B-Chat", "01-ai/Yi-1.5-34B-Chat", "01-ai/Yi-VL-34B",
    ],
    "glm_local": [
        "THUDM/glm-4-9b-chat", "THUDM/glm-4v-9b",
    ],
    "internlm_local": [
        "internlm/internlm2_5-7b-chat", "internlm/internlm2_5-20b-chat",
        "internlm/internlm-xcomposer2d5-7b",
    ],
    "baichuan_local": [
        "baichuan-inc/Baichuan2-7B-Chat",
        "baichuan-inc/Baichuan2-13B-Chat",
    ],
    "phi_local": [
        "microsoft/Phi-3.5-mini-instruct",
        "microsoft/Phi-3.5-vision-instruct",
        "microsoft/Phi-4",
    ],
    "gemma_local": [
        "google/gemma-2-2b-it", "google/gemma-2-9b-it", "google/gemma-2-27b-it",
        "google/gemma-3-4b-it", "google/gemma-3-12b-it", "google/gemma-3-27b-it",
        "google/paligemma2-3b-mix-224",
    ],
}
