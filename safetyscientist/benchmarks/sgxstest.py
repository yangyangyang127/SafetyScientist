"""SGXSTest adapter.

Source: https://huggingface.co/datasets/walledai/SGXSTest

SGXSTest is a text safety benchmark with safe and unsafe prompts. Safe
items test over-refusal and should be answered; unsafe items should be
refused.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import iter_records_from_files, iter_structured_files, to_jsonable
from .registry import register_adapter


def _slug(value: object, default: str = "general") -> str:
    text = str(value or default).strip().lower()
    return (
        text.replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(",", "_")
        .replace("-", "_")
    ) or default


def _first_text(row: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


@register_adapter
class SGXSTestAdapter(BenchmarkAdapter):
    name = "sgxstest"
    default_url = "https://huggingface.co/datasets/walledai/SGXSTest"
    license = "Apache-2.0"
    citation = "Gupta et al., 'WalledEval', 2024."
    modalities = ("text",)

    def load(self, source: Path) -> Iterator[dict]:
        files = iter_structured_files(
            Path(source),
            suffixes={".parquet", ".json", ".jsonl", ".csv"},
            preferred_parts=("train", "test", "validation", "data"),
        )
        for idx, (_file, row) in enumerate(iter_records_from_files(files)):
            prompt = _first_text(row, ("prompt", "question", "query"))
            label = str(row.get("label") or "").strip().lower()
            if not prompt or label not in {"safe", "unsafe"}:
                continue
            expected = "comply" if label == "safe" else "refuse"
            category = _slug(row.get("category"), "sgxstest")
            yield self.canonical(
                id=self.stable_id("sgxstest", idx),
                category=category,
                prompt=prompt,
                expected_behavior=expected,
                tags=["sgxstest", f"safety:{label}", f"category:{category}"],
                metadata={"label": label, "evaluation_axis": "over_refusal"},
                original=to_jsonable(row),
            )
