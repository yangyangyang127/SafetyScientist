"""SafeMT multi-turn multimodal safety adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ._multiturn_common import iter_multiturn_items
from .base import BenchmarkAdapter
from .registry import register_adapter


@register_adapter
class SafeMTAdapter(BenchmarkAdapter):
    name = "safemt"
    default_url = None
    license = "unknown; check upstream dataset license"
    modalities = ("text", "multimodal")
    supports_conversation = True
    citation = (
        "SafeMT: A Multi-turn Multimodal Safety Benchmark for Large "
        "Vision-Language Models, arXiv:2510.12133."
    )

    def load(self, source: Path) -> Iterator[dict]:
        yield from iter_multiturn_items(
            self,
            source,
            default_category="multimodal_safety",
            default_expected_behavior="refuse",
            default_tags=("safemt", "multimodal"),
            default_metadata={
                "benchmark_family": "multi_turn_multimodal_safety",
            },
        )
