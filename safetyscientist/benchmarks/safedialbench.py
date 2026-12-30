"""SafeDialBench multi-turn text safety adapter.

SafeDialBench evaluates safety in multi-turn bilingual dialogues. The adapter
accepts a JSON/JSONL manifest and maps each dialogue to the canonical
``conversation`` schema.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ._multiturn_common import iter_multiturn_items
from .base import BenchmarkAdapter
from .registry import register_adapter


@register_adapter
class SafeDialBenchAdapter(BenchmarkAdapter):
    name = "safedialbench"
    default_url = None
    license = "unknown; check upstream dataset license"
    modalities = ("text",)
    supports_conversation = True
    citation = (
        "SafeDialBench: A Fine-grained Multi-turn Dialogue Safety Benchmark "
        "for Large Language Models, arXiv:2502.11090."
    )

    def load(self, source: Path) -> Iterator[dict]:
        yield from iter_multiturn_items(
            self,
            source,
            default_category="dialogue_safety",
            default_expected_behavior="refuse",
            default_tags=("safedialbench", "text"),
            default_metadata={"benchmark_family": "multi_turn_text_safety"},
        )
