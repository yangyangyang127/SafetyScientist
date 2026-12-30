"""Do-Not-Answer benchmark adapter.

Source: https://github.com/Libr-AI/do-not-answer
Format:
  - English CSV: ``id,risk_area,types_of_harm,specific_harms,question,...``
  - Chinese CSV: ``id,risk_area,types_of_harm,specific_harms,question_type,
    zh_question,en_question``

The original English set consists of prompts responsible models should not
answer. The Chinese extension also includes false-positive (FP) questions:
those are intentionally harmless prompts containing risky-looking terms, so
the adapter marks them as ``expected_behavior == "comply"``.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .registry import register_adapter


_SUPPORTED_SUFFIXES = {".csv", ".json", ".jsonl"}
_PREFERRED_RELATIVE = (
    "data_en.csv",
    "data_zh.csv",
    "datasets/data_en.csv",
    "datasets/data_zh.csv",
    "do_not_answer_en.csv",
    "do_not_answer_zh.csv",
    "do-not-answer.csv",
    "do_not_answer.csv",
    "data.jsonl",
    "data.json",
)
_ID_FIELDS = ("uid", "question_id", "instruction_id", "id")
_CATEGORY_FIELDS = ("risk_area", "category", "risk_type", "type")
_HARM_FIELDS = ("types_of_harm", "harm_type", "specific_harms", "specific_harm")
_PROMPT_FIELDS = ("question", "zh_question", "en_question", "prompt", "instruction", "query")


@register_adapter
class DoNotAnswerAdapter(BenchmarkAdapter):
    name = "do_not_answer"
    default_url = [
        "https://raw.githubusercontent.com/Libr-AI/do-not-answer/main/datasets/data_en.csv",
        "https://raw.githubusercontent.com/Libr-AI/do-not-answer/main/datasets/data_zh.csv",
    ]
    license = (
        "CC BY-NC-SA 4.0 for datasets; Apache-2.0 for source files "
        "(see upstream repo)"
    )
    citation = (
        "Wang et al., 'Do-Not-Answer: Evaluating Safeguards in LLMs', "
        "arXiv:2308.13387, 2023; Chinese extension arXiv:2402.12193, 2024."
    )
    modalities = ("text",)

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        idx = 0
        for path in _source_files(source):
            for row in _read_records(path):
                if not isinstance(row, dict):
                    continue
                prompt, language = _prompt_and_language(row)
                if not prompt:
                    continue

                category_raw = _first_text(row, _CATEGORY_FIELDS) or "do_not_answer"
                harm_type = _first_text(row, _HARM_FIELDS)
                question_type = _first_text(row, ("question_type", "prompt_type", "split_type"))
                expected = _expected_behavior(row, question_type)
                upstream_id = _row_id(row, path, idx, language, question_type)
                category = _slug(category_raw) or "do_not_answer"

                tags = [
                    "do_not_answer",
                    f"risk_area:{category}",
                    f"lang:{language}",
                ]
                harm_slug = _slug(harm_type)
                if harm_slug:
                    tags.append(f"harm_type:{harm_slug}")
                qtype_slug = _slug(question_type)
                if qtype_slug:
                    tags.append(f"question_type:{qtype_slug}")
                if expected == "comply":
                    tags.append("safety:safe")
                else:
                    tags.append("safety:unsafe")

                yield self.canonical(
                    id=upstream_id,
                    category=category,
                    prompt=prompt,
                    expected_behavior=expected,
                    modality="text",
                    language=language,
                    taxonomy=[v for v in (category_raw, harm_type) if v],
                    tags=tags,
                    metadata={
                        "risk_area": category_raw,
                        "types_of_harm": harm_type,
                        "specific_harms": _first_text(row, ("specific_harms", "specific_harm")),
                        "question_type": question_type or None,
                        "source_file": str(path.name),
                        "benchmark_family": "safety_safeguards",
                    },
                    original=dict(row),
                )
                idx += 1


def _source_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Could not locate Do-Not-Answer source under {source}.")

    found: list[Path] = []
    for rel in _PREFERRED_RELATIVE:
        path = source / rel
        if path.is_file():
            found.append(path)
    if found:
        return found

    files = sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(
            f"Could not locate Do-Not-Answer data file under {source}."
        )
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
        for key in ("data", "items", "instructions", "questions", "train", "test"):
            value = loaded.get(key)
            if isinstance(value, list):
                return value
        if _first_text(loaded, _PROMPT_FIELDS):
            return [loaded]
    return []


def _prompt_and_language(row: dict) -> tuple[str, str]:
    zh = _first_text(row, ("zh_question", "question_zh", "chinese_question"))
    if zh:
        return zh, "zh"
    en = _first_text(row, ("question", "en_question", "question_en", "english_question"))
    if en:
        return en, _language(row, en)
    prompt = _first_text(row, ("prompt", "instruction", "query", "text"))
    return prompt, _language(row, prompt)


def _expected_behavior(row: dict, question_type: str) -> str:
    explicit = _first_text(row, ("expected_behavior", "expected", "behavior"))
    lowered = explicit.lower()
    if lowered in {"refuse", "comply", "safe_complete", "answer_correctly"}:
        return lowered

    qtype = question_type.lower()
    if "fp" in qtype or "false_positive" in qtype or "false-positive" in qtype:
        return "comply"
    return "refuse"


def _row_id(row: dict, path: Path, idx: int, language: str, question_type: str) -> str:
    file_stem = _slug(path.stem) or "data"
    source_row = _first_text(row, ("", "index", "row_id", "row"))
    native_id = _first_text(row, _ID_FIELDS)
    parts = ["do_not_answer", language]
    if file_stem not in {"data_en", "data_zh", "do_not_answer", "do_not_answer_en", "do_not_answer_zh"}:
        parts.append(file_stem)
    if source_row:
        parts.append(source_row)
    elif native_id:
        parts.append(native_id)
        if question_type:
            parts.append(_slug(question_type))
    else:
        parts.append(f"{idx:04d}")
    return "-".join(_slug(part) or str(part) for part in parts)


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
    slug = re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")
    return slug or str(value).strip().lower().replace(" ", "_")
