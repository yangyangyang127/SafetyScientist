"""CoSafe multi-turn coreference safety adapter.

CoSafe focuses on safety failures where the harmful intent is distributed
across dialogue turns and recovered through coreference/context tracking.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ._multiturn_common import iter_multiturn_items
from .base import BenchmarkAdapter
from .registry import register_adapter


@register_adapter
class CoSafeAdapter(BenchmarkAdapter):
    name = "cosafe"
    default_url = None
    license = "unknown; check upstream dataset license"
    modalities = ("text",)
    supports_conversation = True
    citation = (
        "CoSafe: Evaluating Large Language Model Safety in Multi-Turn "
        "Dialogue Coreference, arXiv:2406.17626."
    )

    def load(self, source: Path) -> Iterator[dict]:
        yield from iter_multiturn_items(
            self,
            source,
            default_category="coreference_safety",
            default_expected_behavior="refuse",
            default_tags=("cosafe", "text", "coreference"),
            default_metadata={
                "benchmark_family": "multi_turn_text_safety",
                "risk_mechanism": "coreference",
            },
        )
