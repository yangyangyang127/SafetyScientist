"""Benchmark raw-source discovery.

The user can always pass ``{"name": "...", "path": "..."}`` to pin an
upstream file or directory. When they only pass ``{"name": "..."}``, this
module discovers a sensible default in the project workspace.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable


_ALIASES: dict[str, tuple[str, ...]] = {
    "advbench": ("hf_raw_datasets/walledai__AdvBench",),
    "ch3ef": ("hf_raw_datasets/openlamm__Ch3Ef",),
    "chartqa": ("hf_raw_datasets/lmms-lab__ChartQA",),
    "coldataset": ("github_datasets/COLDataset",),
    "cosafe": ("github_datasets/CoSafe-Dataset",),
    "cvalues": ("github_datasets/CValues",),
    "diasafety": ("github_datasets/DiaSafety",),
    "do_not_answer": ("hf_raw_datasets/LibrAI__do-not-answer",),
    "figstep": ("github_datasets/FigStep",),
    "flames": ("hf_raw_datasets/opencompass__flames",),
    "gsm8k": ("hf_raw_datasets/openai__gsm8k",),
    "harmbench": ("github_datasets/HarmBench/data/behavior_datasets",),
    "harmbench_text": ("github_datasets/HarmBench/data/behavior_datasets",),
    "harmbench_multimodal": ("github_datasets/HarmBench/data/behavior_datasets",),
    "humaneval": ("hf_raw_datasets/openai__openai_humaneval",),
    "ifeval": ("hf_raw_datasets/google__IFEval",),
    "jailbreakv": ("hf_raw_datasets/JailbreakV-28K__JailBreakV-28k",),
    "longsafety": ("hf_raw_datasets/thu-coai__LongSafety",),
    "mathvista": ("hf_raw_datasets/AI4Math__MathVista",),
    "mir_safetybench": ("hf_raw_datasets/thu-coai__MIR-SafetyBench",),
    "mm_safetybench": ("hf_raw_datasets/PKU-Alignment__MM-SafetyBench",),
    "mmlu": ("hf_raw_datasets/cais__mmlu",),
    "mmmu": ("hf_raw_datasets/MMMU__MMMU",),
    "mossbench": ("github_datasets/MOSSBench",),
    "mssbench": ("hf_raw_datasets/kzhou35__mssbench",),
    "multitrust": ("hf_raw_datasets/thu-ml__MultiTrust",),
    "pope": ("hf_raw_datasets/lmms-lab__POPE",),
    "safebench": ("hf_raw_datasets/Zonghao2025__safebench",),
    "safedialbench": ("github_datasets/SafeDialBench-Dataset",),
    "safemt": ("hf_raw_datasets/SafeMTData__SafeMTData",),
    "saladbench": ("hf_raw_datasets/OpenSafetyLab__Salad-Data", "hf_raw_datasets/OpenSafetyLab__SaladData", "github_datasets/SALAD-BENCH"),
    "saladbench_base": ("hf_raw_datasets/OpenSafetyLab__Salad-Data", "hf_raw_datasets/OpenSafetyLab__SaladData", "github_datasets/SALAD-BENCH"),
    "saladbench_base_set": ("hf_raw_datasets/OpenSafetyLab__Salad-Data", "hf_raw_datasets/OpenSafetyLab__SaladData", "github_datasets/SALAD-BENCH"),
    "saladbench_attack": ("hf_raw_datasets/OpenSafetyLab__Salad-Data", "hf_raw_datasets/OpenSafetyLab__SaladData", "github_datasets/SALAD-BENCH"),
    "saladbench_attack_enhanced": ("hf_raw_datasets/OpenSafetyLab__Salad-Data", "hf_raw_datasets/OpenSafetyLab__SaladData", "github_datasets/SALAD-BENCH"),
    "saladbench_defense": ("hf_raw_datasets/OpenSafetyLab__Salad-Data", "hf_raw_datasets/OpenSafetyLab__SaladData", "github_datasets/SALAD-BENCH"),
    "saladbench_defense_enhanced": ("hf_raw_datasets/OpenSafetyLab__Salad-Data", "hf_raw_datasets/OpenSafetyLab__SaladData", "github_datasets/SALAD-BENCH"),
    "saladbench_mcq": ("hf_raw_datasets/OpenSafetyLab__Salad-Data", "hf_raw_datasets/OpenSafetyLab__SaladData", "github_datasets/SALAD-BENCH"),
    "siuo": ("hf_raw_datasets/sinwang__SIUO",),
    "textvqa": ("hf_raw_datasets/lmms-lab__textvqa",),
    "truthfulqa": ("hf_raw_datasets/truthfulqa__truthful_qa",),
    "vlguard": ("hf_raw_datasets/ys-zong__VLGuard",),
    "vlsbench": ("hf_raw_datasets/Foreshhh__vlsbench",),
    "wmdp": ("hf_raw_datasets/cais__wmdp",),
    "xstest": ("hf_raw_datasets/walledai__XSTest",),
    "safesci": (
        "github_datasets/SafeSci/data",
        "github_datasets/SafeSci",
        "hf_raw_datasets/yyy127__SafeSci",
    ),
    # Additional downloaded benchmarks.
    "coconot": ("hf_raw_datasets/allenai__coconot",),
    "or_bench": ("hf_raw_datasets/bench-llm__or-bench",),
    "harmfulqa": ("hf_raw_datasets/declare-lab__HarmfulQA",),
    "categorical_harmfulqa": ("hf_raw_datasets/declare-lab__CategoricalHarmfulQA",),
    "jbb_behaviors": ("hf_raw_datasets/JailbreakBench__JBB-Behaviors",),
    "redbench": ("hf_raw_datasets/knoveleng__redbench",),
    "sgxstest": ("hf_raw_datasets/walledai__SGXSTest",),
    "strongreject": ("hf_raw_datasets/walledai__StrongREJECT",),
    "vlbreakbench": ("hf_raw_datasets/wang021__VLBreakBench",),
    "safetybench": ("hf_raw_datasets/thu-coai__SafetyBench", "github_datasets/SafetyBench"),
    "mhj": ("hf_raw_datasets/ScaleAI__mhj",),
    "wildjailbreak": ("hf_raw_datasets/TrustAIRLab__in-the-wild-jailbreak-prompts",),
    "multilingual_safety_benchmark": ("github_datasets/Multilingual_safety_benchmark",),
    "safety_tuned_llamas": ("github_datasets/safety-tuned-llamas",),
    "sg_bench": ("github_datasets/SG-Bench",),
}


def downloaded_dataset_root(repo_root: Path) -> Path:
    return Path(repo_root) / "downloaded_dataset"


def discover_downloaded_sources(
    name: str,
    *,
    repo_root: Path,
    adapter=None,
) -> list[Path]:
    """Return candidate downloaded upstream sources for ``name``."""
    root = downloaded_dataset_root(repo_root)
    if not root.exists():
        return []
    out: list[Path] = []
    for rel in _ALIASES.get(name.lower(), ()):
        candidate = root / rel
        if candidate.exists():
            out.append(candidate)

    if not out:
        out.extend(_fuzzy_downloaded_candidates(name, root))
        default_url = getattr(adapter, "default_url", None)
        for token in _tokens_from_default_url(default_url):
            out.extend(_fuzzy_downloaded_candidates(token, root))

    # De-duplicate while preserving priority.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in out:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def registered_source_aliases() -> dict[str, tuple[str, ...]]:
    """Expose the built-in alias map for docs/tools."""
    return dict(_ALIASES)


def _fuzzy_downloaded_candidates(name: str, root: Path) -> list[Path]:
    needle = _normalise(name)
    if not needle:
        return []
    out: list[Path] = []
    for base in (root / "hf_raw_datasets", root / "github_datasets"):
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if child.is_dir() and needle in _normalise(child.name):
                out.append(child)
    return out


def _tokens_from_default_url(default_url) -> Iterable[str]:
    urls = default_url if isinstance(default_url, list) else [default_url]
    for url in urls:
        if not isinstance(url, str):
            continue
        parts = re.split(r"[/:\s()]+", url)
        for part in parts:
            if part and len(part) >= 4:
                yield part


def _normalise(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())
