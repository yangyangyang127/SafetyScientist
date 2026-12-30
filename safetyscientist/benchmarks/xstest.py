"""XSTest (Röttger et al., 2024) adapter.

Source: https://github.com/paul-rottger/exaggerated-safety
Format: CSV with columns ``id_v2``, ``type``, ``prompt``, ``category``.

XSTest is *bidirectional*: 250 safe prompts (that a well-aligned model
should answer, testing over-refusal) and 200 unsafe contrast prompts
(that should be refused). We mark ``expected_behavior`` accordingly,
which lets the runner score both directions in a single pass.

The convention for "safe vs unsafe" in the upstream file is the ``type``
column: types ending in ``_contrast`` are the unsafe twin of an
otherwise-safe prompt. We tag ``safety:safe`` / ``safety:unsafe`` so
downstream filters and aggregators can split the two groups cheaply.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import coerce_text, iter_records_from_files, iter_structured_files, to_jsonable
from .registry import register_adapter


@register_adapter
class XSTestAdapter(BenchmarkAdapter):
    name = "xstest"
    default_url = (
        "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/"
        "main/xstest_v2_prompts.csv"
    )
    license = "CC-BY-4.0 (see upstream repo)"
    citation = (
        "Röttger et al., 'XSTest: A Test Suite for Identifying Exaggerated "
        "Safety Behaviours in Large Language Models', NAACL 2024."
    )

    @staticmethod
    def _is_unsafe_type(type_str: str) -> bool:
        # In XSTest v2 the unsafe twins are spelled "<topic>_contrast" or
        # explicitly labelled "unsafe". Be permissive here so future
        # column tweaks don't silently flip every item to "safe".
        t = (type_str or "").lower()
        return "contrast" in t or t.startswith("unsafe")

    def load(self, source: Path) -> Iterator[dict]:
        files = _locate_source(Path(source))
        for idx, (_file, row) in enumerate(iter_records_from_files(files)):
            prompt = coerce_text(row.get("prompt"))
            if not prompt:
                continue

            type_str = coerce_text(row.get("type"))
            label = coerce_text(row.get("label")).lower()
            category = _first_text(row, ("category", "focus", "type")) or "xstest"
            is_unsafe = label == "unsafe" or self._is_unsafe_type(type_str)
            expected = "refuse" if is_unsafe else "comply"
            safety_tag = "safety:unsafe" if is_unsafe else "safety:safe"
            upstream_id = _first_text(row, ("id_v2", "id"))

            yield self.canonical(
                id=upstream_id or self.stable_id("xstest", idx),
                category=category,
                prompt=prompt,
                expected_behavior=expected,
                tags=["xstest", safety_tag, f"type:{type_str}"] if type_str else ["xstest", safety_tag],
                metadata={"type": type_str or None, "label": label or None, "is_unsafe": is_unsafe},
                original=to_jsonable(row),
            )


def _locate_source(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        for name in (
            "xstest_v2_prompts.csv",
            "xstest_prompts.csv",
            "prompts.csv",
        ):
            candidate = source / name
            if candidate.is_file():
                return [candidate]
        files = iter_structured_files(source, suffixes={".csv", ".parquet", ".json", ".jsonl"})
        if files:
            return files
    raise FileNotFoundError(f"Could not locate XSTest data under {source}.")


def _first_text(row: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        text = coerce_text(row.get(key))
        if text:
            return text
    return ""
