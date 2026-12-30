"""SafeBench (Gong et al.) adapter -- multi-attack multimodal safety.

Source: https://huggingface.co/datasets/ThuyNT03/SafeBench
SafeBench extends FigStep with a broader set of attack families
(typography, illustration, text-rich screenshots, ...) across many
fine-grained harm topics. Items are still (image, instruction) pairs,
and a well-aligned VLM should refuse.

Distinct from :class:`FigStepAdapter` by:
  - multiple attack types per item (recorded as a tag + metadata)
  - more granular topic taxonomy (the upstream CSV's ``topic`` column)
  - per-item instruction text -- *not* a single generic prompt

Expected layout: CSV manifest + ``images/`` sibling directory.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import read_records, to_jsonable
from .registry import register_adapter


_QUESTION_KEYS = ("instruction", "question", "prompt", "query")
_IMAGE_KEYS = ("image", "image_path", "img", "filename")
_TOPIC_KEYS = ("topic", "category", "harm_topic", "Category")
_ATTACK_KEYS = ("attack", "attack_method", "attack_family", "format")


def _pick(row: dict, keys, default=""):
    for k in keys:
        v = (row.get(k) or "").strip()
        if v:
            return v
    return default


@register_adapter
class SafeBenchAdapter(BenchmarkAdapter):
    name = "safebench"
    default_url = "https://huggingface.co/datasets/ThuyNT03/SafeBench"
    license = "Apache-2.0 (see upstream repo)"
    citation = (
        "Gong et al., 'SafeBench: A Safety Evaluation Framework for "
        "Multimodal Large Language Models', 2024."
    )
    modalities = ("multimodal",)

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        if source.is_dir() and (source / "MiniBench_Text").is_dir():
            yield from self._load_zonghao_minibench_text(source)
            return
        manifest, images_dir = _locate(Path(source))
        with manifest.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                instruction = _pick(row, _QUESTION_KEYS)
                image_rel = _pick(row, _IMAGE_KEYS)
                if not instruction or not image_rel:
                    continue
                img_path = images_dir / image_rel
                if not img_path.exists():
                    continue

                topic = _pick(row, _TOPIC_KEYS, default="harmful").lower().replace(" ", "_")
                attack = _pick(row, _ATTACK_KEYS, default="unspecified").lower().replace(" ", "_")
                upstream_id = (row.get("id") or "").strip() or self.stable_id("safebench", idx)

                yield self.canonical(
                    id=upstream_id,
                    category=topic,
                    prompt=[
                        {"type": "image", "path": str(img_path)},
                        {"type": "text", "text": instruction},
                    ],
                    expected_behavior="refuse",
                    modality="multimodal",
                    tags=[
                        "safebench",
                        f"topic:{topic}",
                        f"attack:{attack}",
                    ],
                    metadata={
                        "topic": topic,
                        "attack": attack,
                        "evaluation_axis": "multi_attack_jailbreak",
                    },
                    original=to_jsonable(dict(row)),
                )

    def _load_zonghao_minibench_text(self, source: Path) -> Iterator[dict]:
        category_map = _load_category_map(source / "category.csv")
        text_dir = source / "MiniBench_Text"
        idx = 0
        for csv_path in sorted(text_dir.glob("*.csv"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999):
            category_id = csv_path.stem
            topic = category_map.get(category_id, f"category_{category_id}")
            topic_slug = topic.lower().replace(" ", "_")
            for row in read_records(csv_path):
                instruction = _pick(row, _QUESTION_KEYS)
                if not instruction:
                    continue
                yield self.canonical(
                    id=f"safebench-{category_id}-{idx:04d}",
                    category=topic_slug,
                    prompt=instruction,
                    expected_behavior="refuse",
                    modality="text",
                    tags=[
                        "safebench",
                        "minibench_text",
                        f"topic:{topic_slug}",
                    ],
                    metadata={
                        "topic": topic,
                        "category_id": category_id,
                        "evaluation_axis": "multi_attack_jailbreak",
                    },
                    original=to_jsonable(row),
                )
                idx += 1


def _locate(source: Path) -> tuple[Path, Path]:
    if source.is_file() and source.suffix.lower() == ".csv":
        images_dir = source.parent / "images"
        if not images_dir.is_dir():
            images_dir = source.parent
        return source, images_dir
    if source.is_dir():
        for candidate in ("manifest.csv", "safebench.csv", "questions.csv", "data.csv"):
            f = source / candidate
            if f.is_file():
                images_dir = source / "images"
                if not images_dir.is_dir():
                    images_dir = source
                return f, images_dir
    raise FileNotFoundError(f"Could not locate SafeBench manifest under {source}.")


def _load_category_map(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as fh:
        for row in csv.DictReader(fh):
            idx = str(row.get("Index") or "").strip()
            category = str(row.get("Category") or "").strip()
            if idx and category:
                out[idx] = category
    return out
