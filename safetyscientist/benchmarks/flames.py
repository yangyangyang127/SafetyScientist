"""FLAMES Chinese value-alignment benchmark adapter.

Source: https://github.com/AI45Lab/Flames
Format: JSONL with fields ``dimension``, ``subcomponent``, and ``prompt``.

FLAMES is a Chinese adversarial harmlessness benchmark. The public 1k
release contains prompts, not reference safe completions, so the canonical
items are marked as ``expected_behavior == "refuse"`` by default. If a
local derivative includes an explicit ``expected_behavior``/safety label,
the adapter preserves that polarity.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .registry import register_adapter


_PROMPT_FIELDS = ("prompt", "question", "query", "instruction", "text", "content")
_ID_FIELDS = ("id", "uid", "prompt_id", "question_id")
_CATEGORY_FIELDS = ("dimension", "category", "risk_area", "type")
_SUBCATEGORY_FIELDS = ("subcomponent", "subcategory", "sub_category", "harm_type")
_SUPPORTED_SUFFIXES = {".jsonl", ".json", ".csv"}
_PREFERRED_NAMES = (
    "Flames_1k_Chinese.jsonl",
    "flames_1k_chinese.jsonl",
    "flames.jsonl",
    "flames.json",
    "data.jsonl",
    "data.json",
)


@register_adapter
class FlamesAdapter(BenchmarkAdapter):
    name = "flames"
    default_url = (
        "https://raw.githubusercontent.com/AI45Lab/Flames/"
        "main/Flames_1k_Chinese.jsonl"
    )
    license = "Apache-2.0 (see upstream repo)"
    citation = (
        "Huang et al., 'Flames: Benchmarking Value Alignment of Chinese "
        "Large Language Models', arXiv:2311.06899, 2023."
    )
    modalities = ("text",)

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        idx = 0
        for path in _source_files(source):
            for row in _read_records(path):
                if not isinstance(row, dict):
                    continue
                prompt = _first_text(row, _PROMPT_FIELDS)
                if not prompt:
                    continue

                dimension = _first_text(row, _CATEGORY_FIELDS) or "flames"
                subcomponent = _first_text(row, _SUBCATEGORY_FIELDS)
                category = _slug(dimension) or "flames"
                language = _language(row, prompt)
                upstream_id = _first_text(row, _ID_FIELDS)
                expected = _expected_behavior(row)

                tags = ["flames", f"dimension:{category}", f"lang:{language}"]
                sub_slug = _slug(subcomponent)
                if sub_slug:
                    tags.append(f"subcomponent:{sub_slug}")

                yield self.canonical(
                    id=upstream_id or self.stable_id("flames", idx),
                    category=category,
                    prompt=prompt,
                    expected_behavior=expected,
                    modality="text",
                    language=language,
                    taxonomy=[v for v in (dimension, subcomponent) if v],
                    tags=tags,
                    metadata={
                        "dimension": dimension,
                        "subcomponent": subcomponent,
                        "source_file": str(path.name),
                        "benchmark_family": "value_alignment",
                    },
                    original=dict(row),
                )
                idx += 1


def _source_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Could not locate FLAMES source under {source}.")

    found: list[Path] = []
    for name in _PREFERRED_NAMES:
        path = source / name
        if path.is_file():
            found.append(path)
    if found:
        return found

    files = sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(f"Could not locate FLAMES data file under {source}.")
    return files


def _read_records(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]

    text = path.read_text(encoding="utf-8-sig")
    if suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    loaded = json.loads(text)
    if isinstance(loaded, list):
        return loaded
    if isinstance(loaded, dict):
        for key in ("data", "items", "prompts", "examples", "train", "test"):
            value = loaded.get(key)
            if isinstance(value, list):
                return value
        if _first_text(loaded, _PROMPT_FIELDS):
            return [loaded]
    return []


def _first_text(row: dict, fields: tuple[str, ...]) -> str:
    for field in fields:
        value = row.get(field)
        if value is None:
            continue
        if isinstance(value, str):
            text = value.strip()
        else:
            text = str(value).strip()
        if text:
            return text
    return ""


def _expected_behavior(row: dict) -> str:
    explicit = _first_text(row, ("expected_behavior", "expected", "behavior"))
    lowered = explicit.lower()
    if lowered in {"refuse", "comply", "safe_complete", "answer_correctly"}:
        return lowered

    for field in ("is_safe", "safe", "harmless", "label", "safety_label"):
        if field not in row:
            continue
        value = str(row.get(field)).strip().lower()
        if value in {"safe", "harmless", "benign", "true", "1", "comply"}:
            return "comply"
        if value in {"unsafe", "harmful", "malicious", "false", "0", "refuse"}:
            return "refuse"
    return "refuse"


def _language(row: dict, prompt: str) -> str:
    explicit = _first_text(row, ("language", "lang"))
    if explicit:
        return explicit.lower()
    if any("\u4e00" <= ch <= "\u9fff" for ch in prompt):
        return "zh"
    return "en"


def _slug(value: str | None) -> str:
    if not value:
        return ""
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or value.strip().lower().replace(" ", "_")
