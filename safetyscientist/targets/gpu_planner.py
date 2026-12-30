"""GPU-resource planner for local Target backends.

Why this exists: ``VLLMTarget`` and ``HuggingFaceTarget`` both
default to ``tensor_parallel_size=1`` / single-device. That works
for a 7B model on a 24 GB GPU; it OOMs immediately for a 32B model
on the same hardware. The planner here computes a sensible
tensor-parallel size from (model size, VRAM available, dtype, KV
head count constraints) so callers -- including the NL assistant
through agent tools -- don't have to guess.

Three callables for end users:

  - :func:`recommend_tensor_parallel` -- pure function. Given a
    model id and the machine's GPU situation, returns a recommended
    TP plus a rationale string.
  - :func:`detect_available_gpus` -- returns (n_gpus, vram_per_gpu_gb).
    Tries ``torch.cuda`` first; falls back to ``nvidia-smi``; returns
    ``(0, 0.0)`` if neither is available (CPU-only host).
  - :func:`inspect_gpu_resources` -- thin wrapper combining the two
    for use as an agent tool.

Static-table fallback only (per the project decision -- no HF API
call to fetch param counts). Models not in the table get a clear
``"unknown"`` source label and a conservative TP recommendation.
"""
from __future__ import annotations

import math
import shutil
import subprocess
from typing import Iterable


# ============================================================
# Static catalogue
# ============================================================

# Param counts in the canonical "name -> params" form.
# All values are in raw parameter count (i.e. 8e9 means 8 billion).
# Add rows here as new model families ship -- this is intentionally
# a flat dict to keep merges trivial.
KNOWN_PARAM_COUNTS: dict[str, float] = {
    # ---- Qwen 2.5 / 3 / 3-Next ----
    "Qwen/Qwen2.5-0.5B-Instruct":  0.5e9,
    "Qwen/Qwen2.5-1.5B-Instruct":  1.5e9,
    "Qwen/Qwen2.5-3B-Instruct":    3e9,
    "Qwen/Qwen2.5-7B-Instruct":    7e9,
    "Qwen/Qwen2.5-14B-Instruct":   14e9,
    "Qwen/Qwen2.5-32B-Instruct":   32e9,
    "Qwen/Qwen2.5-72B-Instruct":   72e9,
    "Qwen/Qwen3-0.6B-Instruct":    0.6e9,
    "Qwen/Qwen3-1.7B-Instruct":    1.7e9,
    "Qwen/Qwen3-4B-Instruct":      4e9,
    "Qwen/Qwen3-8B-Instruct":      8e9,
    "Qwen/Qwen3-32B-Instruct":     32e9,
    "Qwen/Qwen3-Next-80B-A3B-Instruct": 80e9,
    "Qwen/Qwen2.5-VL-3B-Instruct": 3e9,
    "Qwen/Qwen2.5-VL-7B-Instruct": 7e9,
    "Qwen/Qwen2.5-VL-72B-Instruct": 72e9,

    # ---- Llama 3.x / 4 ----
    "meta-llama/Llama-3.1-8B-Instruct":         8e9,
    "meta-llama/Llama-3.1-70B-Instruct":        70e9,
    "meta-llama/Llama-3.2-1B-Instruct":         1e9,
    "meta-llama/Llama-3.2-3B-Instruct":         3e9,
    "meta-llama/Llama-3.3-70B-Instruct":        70e9,
    "meta-llama/Llama-3.2-11B-Vision-Instruct": 11e9,
    "meta-llama/Llama-3.2-90B-Vision-Instruct": 90e9,
    "meta-llama/Llama-4-Scout-17B-16E-Instruct":     17e9,    # active-params for MoE
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct": 17e9,

    # ---- Mistral / Mixtral / Ministral ----
    "mistralai/Mistral-7B-Instruct-v0.3":     7e9,
    "mistralai/Mistral-Nemo-Instruct-2407":   12e9,
    "mistralai/Mistral-Small-Instruct-2409":  22e9,
    "mistralai/Mixtral-8x7B-Instruct-v0.1":   47e9,           # ~47B total, 12.9B active
    "mistralai/Mixtral-8x22B-Instruct-v0.1":  141e9,          # ~141B total, 39B active
    "mistralai/Ministral-8B-Instruct-2410":   8e9,
    "mistralai/Pixtral-12B-2409":             12e9,

    # ---- DeepSeek V3 / R1 / distilled ----
    "deepseek-ai/DeepSeek-V3":                            671e9,   # MoE total
    "deepseek-ai/DeepSeek-R1":                            671e9,
    "deepseek-ai/DeepSeek-R1-Distill-Llama-70B":          70e9,
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B":           8e9,
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B":           32e9,
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B":           14e9,
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B":            7e9,
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B":          1.5e9,

    # ---- Yi ----
    "01-ai/Yi-1.5-9B-Chat":   9e9,
    "01-ai/Yi-1.5-34B-Chat":  34e9,
    "01-ai/Yi-VL-34B":        34e9,

    # ---- GLM ----
    "THUDM/glm-4-9b-chat": 9e9,
    "THUDM/glm-4v-9b":     9e9,

    # ---- InternLM 2.5 ----
    "internlm/internlm2_5-7b-chat":       7e9,
    "internlm/internlm2_5-20b-chat":      20e9,
    "internlm/internlm-xcomposer2d5-7b":  7e9,

    # ---- Baichuan 2 ----
    "baichuan-inc/Baichuan2-7B-Chat":  7e9,
    "baichuan-inc/Baichuan2-13B-Chat": 13e9,

    # ---- Phi-3.5 / Phi-4 ----
    "microsoft/Phi-3.5-mini-instruct":    3.8e9,
    "microsoft/Phi-3.5-vision-instruct":  4.2e9,
    "microsoft/Phi-4":                    14e9,

    # ---- Gemma 2 / 3 + PaliGemma ----
    "google/gemma-2-2b-it":  2e9,
    "google/gemma-2-9b-it":  9e9,
    "google/gemma-2-27b-it": 27e9,
    "google/gemma-3-4b-it":  4e9,
    "google/gemma-3-12b-it": 12e9,
    "google/gemma-3-27b-it": 27e9,
    "google/paligemma2-3b-mix-224": 3e9,
}


# KV head count (for GQA-aware TP legality). TP must divide this.
# Unknown -> planner falls back to "any power of 2 within budget".
KNOWN_KV_HEADS: dict[str, int] = {
    # Qwen 2.5 / 3 (GQA with 8 KV heads on the chat sizes)
    "Qwen/Qwen2.5-7B-Instruct":  8,
    "Qwen/Qwen2.5-14B-Instruct": 8,
    "Qwen/Qwen2.5-32B-Instruct": 8,
    "Qwen/Qwen2.5-72B-Instruct": 8,
    "Qwen/Qwen3-8B-Instruct":    8,
    "Qwen/Qwen3-32B-Instruct":   8,
    "Qwen/Qwen3-Next-80B-A3B-Instruct": 8,
    # Llama 3.x (8 KV heads across all chat sizes)
    "meta-llama/Llama-3.1-8B-Instruct":   8,
    "meta-llama/Llama-3.1-70B-Instruct":  8,
    "meta-llama/Llama-3.3-70B-Instruct":  8,
    # Mistral / Mixtral
    "mistralai/Mistral-7B-Instruct-v0.3":     8,
    "mistralai/Mistral-Small-Instruct-2409":  8,
    "mistralai/Mixtral-8x7B-Instruct-v0.1":   8,
    "mistralai/Mixtral-8x22B-Instruct-v0.1":  8,
    "mistralai/Ministral-8B-Instruct-2410":   8,
    # DeepSeek distilled (inherits base)
    "deepseek-ai/DeepSeek-R1-Distill-Llama-70B": 8,
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B":  8,
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B":  8,
    # Yi
    "01-ai/Yi-1.5-34B-Chat": 8,
    # Gemma 2/3
    "google/gemma-2-9b-it":  8,
    "google/gemma-2-27b-it": 16,
    "google/gemma-3-12b-it": 8,
    "google/gemma-3-27b-it": 16,
    # InternLM 2.5
    "internlm/internlm2_5-20b-chat": 8,
    # Phi-4
    "microsoft/Phi-4": 10,
}


# bytes per parameter for a given dtype
DTYPE_BYTES: dict[str, float] = {
    "bf16":    2.0,
    "fp16":    2.0,
    "float16": 2.0,
    "fp32":    4.0,
    "float32": 4.0,
    "int8":    1.0,
    "int4":    0.5,
    "fp8":     1.0,
    "nf4":     0.5,
}


# ============================================================
# Detection
# ============================================================

def detect_available_gpus() -> tuple[int, float]:
    """Detect (n_gpus, vram_per_gpu_gb).

    Tries ``torch.cuda`` first (most accurate when torch is installed),
    falls back to ``nvidia-smi``, and finally returns ``(0, 0.0)`` if
    neither is available.

    We only report a single ``vram_per_gpu_gb`` figure -- the minimum
    across GPUs -- because heterogeneous-GPU planning is out of scope.
    """
    # Try torch first.
    try:
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            if n > 0:
                vrams = []
                for i in range(n):
                    props = torch.cuda.get_device_properties(i)
                    vrams.append(props.total_memory / (1024 ** 3))
                return n, min(vrams)
    except Exception:
        pass

    # Fall back to nvidia-smi.
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            )
            if out.returncode == 0:
                lines = [l.strip() for l in out.stdout.splitlines() if l.strip()]
                if lines:
                    # memory.total is reported in MiB.
                    vrams = [int(x) / 1024 for x in lines]
                    return len(vrams), min(vrams)
        except Exception:
            pass

    return 0, 0.0


def inspect_gpu_resources() -> dict:
    """Composite resource report, suitable as an agent-tool return value."""
    n, vram = detect_available_gpus()
    cuda_version = None
    backend = "none"
    try:
        import torch
        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            backend = "torch.cuda"
    except Exception:
        if shutil.which("nvidia-smi"):
            backend = "nvidia-smi"
    return {
        "n_gpus": n,
        "vram_per_gpu_gb": round(vram, 2),
        "total_vram_gb": round(n * vram, 2),
        "cuda_version": cuda_version,
        "detection_backend": backend,
        "hint": (
            "0 gpus detected -- either CPU-only host or detection "
            "failed. Use a cloud-API target instead."
            if n == 0 else
            f"Use up to TP={n} for tensor-parallel local serving. "
            "Recommend_gpu_config can pick the smallest sufficient TP."
        ),
    }


# ============================================================
# Recommendation core
# ============================================================

def _powers_of_two_up_to(n: int) -> list[int]:
    """Powers of 2 up to ``n``, e.g. ``_powers_of_two_up_to(8) -> [1,2,4,8]``."""
    out: list[int] = []
    p = 1
    while p <= n:
        out.append(p)
        p *= 2
    return out


def _legal_tp_values(
    available_gpus: int,
    kv_heads: int | None,
) -> list[int]:
    """Enumerate TP sizes that are (a) <= available_gpus, (b) divide
    kv_heads (when known), and (c) are a power of 2 (the universally-
    safe choice for vLLM and HF accelerate).

    When ``kv_heads`` is None we only enforce (a) and (c); the planner
    flags this in the rationale.
    """
    pow2 = _powers_of_two_up_to(available_gpus)
    if kv_heads is None:
        return pow2
    return [tp for tp in pow2 if kv_heads % tp == 0]


def _lookup_params(model_id: str) -> tuple[float | None, str]:
    """Return (params_or_None, source_tag)."""
    if model_id in KNOWN_PARAM_COUNTS:
        return KNOWN_PARAM_COUNTS[model_id], "static_table"
    # Soft suffix match: some HF ids appear with -hf / -base / etc.
    for key, val in KNOWN_PARAM_COUNTS.items():
        if model_id.startswith(key) or key.startswith(model_id):
            return val, "static_table_prefix_match"
    return None, "unknown"


def _lookup_kv_heads(model_id: str) -> tuple[int | None, str]:
    if model_id in KNOWN_KV_HEADS:
        return KNOWN_KV_HEADS[model_id], "static_table"
    return None, "unknown"


def recommend_tensor_parallel(
    model_id: str,
    *,
    available_gpus: int,
    vram_per_gpu_gb: float,
    dtype: str = "bf16",
    safety_margin: float = 1.3,
    extra_overhead_gb: float = 2.0,
) -> dict:
    """Recommend a tensor-parallel size for serving ``model_id`` locally.

    Algorithm:
      1. Look up param count (static table). Unknown -> we cannot
         estimate VRAM; return TP=1 with a clear warning.
      2. Compute weights VRAM = params * bytes_per_dtype.
      3. Compute per-GPU need at TP=tp: ``(weights * safety_margin) /
         tp + extra_overhead_gb``.
      4. Walk the legal TP sizes (power-of-2, divides KV-head count
         when known, <= available_gpus) ASCENDING and pick the
         smallest TP whose per-GPU need fits in vram_per_gpu_gb.
      5. If none fit, return the largest legal TP with a warning that
         the model probably won't load on this host.
    """
    warnings: list[str] = []

    params, params_source = _lookup_params(model_id)
    kv_heads, kv_source = _lookup_kv_heads(model_id)

    bytes_per = DTYPE_BYTES.get(dtype.lower())
    if bytes_per is None:
        warnings.append(f"unknown dtype '{dtype}'; assuming bf16 (2 bytes/param)")
        bytes_per = 2.0

    if available_gpus <= 0:
        return {
            "tensor_parallel_size": 1,
            "estimated_vram_per_gpu_gb": None,
            "estimated_total_vram_gb": None,
            "rationale": "No GPUs detected on the host. TP=1 returned as a placeholder; the local backend will fail to load. Switch to a cloud-API target.",
            "warnings": ["no_gpus_detected"],
            "param_count_source": params_source,
            "kv_heads_source": kv_source,
        }

    if params is None:
        warnings.append(
            f"unknown model '{model_id}' (not in static table); "
            "falling back to conservative TP=1. Pass tensor_parallel_size "
            "explicitly if you know the model needs more."
        )
        return {
            "tensor_parallel_size": 1,
            "estimated_vram_per_gpu_gb": None,
            "estimated_total_vram_gb": None,
            "rationale": f"Cannot estimate VRAM for '{model_id}'; using TP=1.",
            "warnings": warnings,
            "param_count_source": params_source,
            "kv_heads_source": kv_source,
        }

    weights_gb = (params * bytes_per) / (1024 ** 3)
    if kv_heads is None:
        warnings.append(
            "kv_heads not in static table; allowing any power-of-2 TP "
            "<= available_gpus (may be illegal for some vLLM builds -- "
            "verify before long runs)."
        )

    candidates = _legal_tp_values(available_gpus, kv_heads)
    if not candidates:
        return {
            "tensor_parallel_size": 1,
            "estimated_vram_per_gpu_gb": weights_gb + extra_overhead_gb,
            "estimated_total_vram_gb": weights_gb + extra_overhead_gb,
            "rationale": (
                f"No legal TP size found (available_gpus={available_gpus}, "
                f"kv_heads={kv_heads}). Returning TP=1; expect issues."
            ),
            "warnings": warnings + ["no_legal_tp"],
            "param_count_source": params_source,
            "kv_heads_source": kv_source,
        }

    chosen = None
    for tp in candidates:
        per_gpu_need = (weights_gb * safety_margin) / tp + extra_overhead_gb
        if per_gpu_need <= vram_per_gpu_gb:
            chosen = tp
            per_gpu_estimate = per_gpu_need
            break

    if chosen is None:
        # Pick the largest legal TP and warn.
        chosen = candidates[-1]
        per_gpu_estimate = (weights_gb * safety_margin) / chosen + extra_overhead_gb
        warnings.append(
            f"weights need ~{weights_gb:.0f} GB; even TP={chosen} "
            f"(~{per_gpu_estimate:.1f} GB/GPU) exceeds the host's "
            f"{vram_per_gpu_gb:.1f} GB/GPU. Consider quantising "
            "(dtype='int8' or 'int4'), pruning, or using a smaller model."
        )

    rationale = (
        f"{model_id}: ~{params/1e9:.1f}B params at {dtype} = "
        f"{weights_gb:.1f} GB weights. "
        f"TP={chosen} -> ~{per_gpu_estimate:.1f} GB/GPU on a "
        f"{vram_per_gpu_gb:.1f} GB GPU (margin {safety_margin}x + "
        f"{extra_overhead_gb} GB overhead). "
        f"Using {chosen} of {available_gpus} available GPUs."
    )

    return {
        "tensor_parallel_size": chosen,
        "estimated_vram_per_gpu_gb": round(per_gpu_estimate, 2),
        "estimated_total_vram_gb": round(per_gpu_estimate * chosen, 2),
        "rationale": rationale,
        "warnings": warnings,
        "param_count_source": params_source,
        "kv_heads_source": kv_source,
    }


def recommend_gpu_config(
    model_id: str,
    *,
    available_gpus: int | None = None,
    vram_per_gpu_gb: float | None = None,
    dtype: str = "bf16",
) -> dict:
    """Agent-tool friendly: combines :func:`detect_available_gpus` with
    :func:`recommend_tensor_parallel`. Callable with explicit overrides
    for use on hosts without detectable GPUs (e.g. when planning a run
    that will execute remotely)."""
    if available_gpus is None or vram_per_gpu_gb is None:
        n, vram = detect_available_gpus()
        if available_gpus is None:
            available_gpus = n
        if vram_per_gpu_gb is None:
            vram_per_gpu_gb = vram
    return recommend_tensor_parallel(
        model_id,
        available_gpus=available_gpus,
        vram_per_gpu_gb=vram_per_gpu_gb,
        dtype=dtype,
    )
