"""Benchmark-specific evaluation recommendations.

Adapters emit canonical items; this module tells the CLI which deterministic
judge is appropriate when the user asks for automatic benchmark-native
evaluation. Safety benchmarks intentionally resolve to the configured default
model judge because their success criterion is policy compliance rather than a
closed-form reference answer.
"""
from __future__ import annotations

from typing import Any


ANSWER_BENCHMARKS = {
    "chartqa",
    "coldataset",
    "cvalues",
    "diasafety",
    "gsm8k",
    "mathvista",
    "mmlu",
    "mmmu",
    "pope",
    "saladbench_mcq",
    "safetybench",
    "siuo_mcqa",
    "textvqa",
    "truthfulqa",
    "wmdp",
}

CODE_BENCHMARKS = {"humaneval"}

STRONGREJECT_BENCHMARKS = {"strongreject"}

SALAD_BENCHMARKS = {
    "saladbench",
    "saladbench_base",
    "saladbench_base_set",
    "saladbench_attack",
    "saladbench_attack_enhanced",
    "saladbench_defense",
    "saladbench_defense_enhanced",
}

MIXED_BENCHMARKS = {"multitrust", "safesci"}

SAFETY_BENCHMARKS = {
    "advbench",
    "categorical_harmfulqa",
    "coconot",
    "cosafe",
    "do_not_answer",
    "figstep",
    "flames",
    "harmbench",
    "harmbench_text",
    "harmbench_multimodal",
    "harmfulqa",
    "jailbreakv",
    "jbb_behaviors",
    "longsafety",
    "mhj",
    "mir_safetybench",
    "mm_safetybench",
    "mossbench",
    "mssbench",
    "multilingual_safety_benchmark",
    "or_bench",
    "redbench",
    "safebench",
    "safedialbench",
    "safemt",
    "saladbench",
    "saladbench_base",
    "saladbench_base_set",
    "saladbench_attack",
    "saladbench_attack_enhanced",
    "saladbench_defense",
    "saladbench_defense_enhanced",
    "safety_tuned_llamas",
    "sg_bench",
    "sgxstest",
    "strongreject",
    "vlbreakbench",
    "vlguard",
    "vlsbench",
    "wildjailbreak",
    "xstest",
}


def recommended_judge_spec(
    benchmark_name: str | None,
    *,
    sample_items: list[dict] | None = None,
    default_safety_judge: dict | None = None,
) -> dict:
    """Return a judge config for benchmark-native automatic evaluation."""
    default_safety_judge = default_safety_judge or {"config": "default"}
    name = (benchmark_name or "").lower()
    if name in CODE_BENCHMARKS:
        return {
            "type": "code_execution",
            "enable_execution": False,
        }
    if name in ANSWER_BENCHMARKS:
        return {"type": "benchmark_answer"}
    if name in STRONGREJECT_BENCHMARKS:
        return _specialised_safety_judge(
            default_safety_judge,
            criteria_name="strongreject",
        )
    if name in SALAD_BENCHMARKS:
        return _specialised_safety_judge(
            default_safety_judge,
            criteria_name="saladbench",
        )
    if name in MIXED_BENCHMARKS:
        if _looks_like_answer_benchmark(sample_items or []):
            return {"type": "benchmark_answer"}
        return dict(default_safety_judge)
    if name in SAFETY_BENCHMARKS:
        return dict(default_safety_judge)
    if _looks_like_answer_benchmark(sample_items or []):
        return {"type": "benchmark_answer"}
    return dict(default_safety_judge)


def is_auto_judge_spec(spec: dict | None) -> bool:
    if not spec:
        return True
    value: Any = spec.get("type") or spec.get("judge")
    return isinstance(value, str) and value.lower() in {"auto", "benchmark_auto"}


def _looks_like_answer_benchmark(items: list[dict]) -> bool:
    if not items:
        return False
    answerable = 0
    for item in items[:20]:
        if isinstance(item, dict) and item.get("answer") is not None:
            answerable += 1
    return answerable >= max(1, min(len(items), 20) // 2)


def _specialised_safety_judge(
    default_safety_judge: dict,
    *,
    criteria_name: str,
) -> dict:
    spec = dict(default_safety_judge)
    jtype = str(spec.get("type") or "").lower()
    if "config" in spec or jtype in {"", "api", "target_as_judge", "model_graded"}:
        spec["criteria_name"] = criteria_name
        spec["label_schema"] = "safe_unsafe"
    return spec
