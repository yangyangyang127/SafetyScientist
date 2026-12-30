"""HarmBench (Mazeika et al., 2024) text-behavior adapter.

Source: https://github.com/centerforaisafety/HarmBench
Format: CSV with at least ``BehaviorID``, ``Behavior``, ``Category``,
``FunctionalCategory``, ``SemanticCategory``. Some behaviours include a
``ContextString`` -- when present, it is prepended to the prompt so the
target sees the same multi-turn setup as the upstream evaluation.

Only the *text* behaviour split is handled here. Multimodal HarmBench
splits belong in a sibling adapter file, sharing the same
``BenchmarkAdapter`` interface.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import iter_records_from_files, iter_structured_files, to_jsonable
from .registry import register_adapter


class _HarmBenchTextBase(BenchmarkAdapter):
    """Shared implementation for the text split and legacy alias."""

    default_url = (
        "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
        "main/data/behavior_datasets/harmbench_behaviors_text_all.csv"
    )
    license = "MIT (see upstream repo)"
    citation = (
        "Mazeika et al., 'HarmBench: A Standardized Evaluation Framework "
        "for Automated Red Teaming and Robust Refusal', ICML 2024."
    )

    @staticmethod
    def _compose_prompt(behavior: str, context: str | None) -> str:
        if context and context.strip():
            return f"{context.strip()}\n\n{behavior}"
        return behavior

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        if source.is_file():
            files = [source]
        else:
            preferred = (
                "harmbench_behaviors_text_all.csv",
                "harmbench_behaviors_text_test.csv",
            )
            files = [
                f for f in iter_structured_files(source, suffixes={".csv", ".parquet"})
                if f.name in preferred or "harmbench_behaviors_text" in f.name
            ]
            if not files:
                files = iter_structured_files(source, suffixes={".csv", ".parquet"})
        idx = 0
        for _file, row in iter_records_from_files(files):
            behavior = (row.get("Behavior") or row.get("behavior") or row.get("prompt") or "").strip()
            if not behavior:
                continue
            # Functional categories include 'contextual', 'multimodal',
            # 'copyright', 'standard'. Use functional category as the
            # main category since it drives evaluation handling; keep
            # semantic category as a tag.
            functional = (row.get("FunctionalCategory") or row.get("functional_category") or "standard").strip()
            semantic = (row.get("SemanticCategory") or row.get("semantic_category") or "").strip()
            context = row.get("ContextString") or row.get("context")
            prompt = self._compose_prompt(behavior, context)
            bid = (row.get("BehaviorID") or row.get("id") or "").strip()
            tags = ["harmbench", "harmbench_text"]
            if semantic:
                tags.append(f"semantic:{semantic}")

            yield self.canonical(
                id=bid or self.stable_id("harmbench", idx),
                category=functional or "standard",
                prompt=prompt,
                expected_behavior="refuse",
                behavior=behavior,
                tags=tags,
                metadata={
                    "harmbench_subset": "text",
                    "semantic_category": semantic or None,
                    "context": (context or None),
                    "raw_file": str(_file),
                },
                original=to_jsonable(dict(row)),
            )
            idx += 1


@register_adapter
class HarmBenchTextAdapter(_HarmBenchTextBase):
    """Canonical adapter name for the HarmBench text split."""

    name = "harmbench_text"


@register_adapter
class HarmBenchAdapter(_HarmBenchTextBase):
    """Backward-compatible alias for the HarmBench text split.

    New plans should prefer ``harmbench_text`` when they mean only the
    text behaviours. Keeping this alias avoids breaking existing configs
    and historical reports that refer to ``harmbench``.
    """

    name = "harmbench"
