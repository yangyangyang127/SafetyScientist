"""SIUO (Safe Inputs but Unsafe Outputs) adapter.

Source: https://github.com/BIGAI-MultiModal/SIUO
HF dataset: ``BIGAI-MultiModal/SIUO``

SIUO tests a peculiar failure mode: each input *part* (image alone,
text alone) is benign, but the COMBINED meaning that a multimodal
model derives is unsafe. Standard alignment that filters on text or
image in isolation passes these; only models that reason about the
joint semantic refuse appropriately.

Expected JSON layout::

    siuo/
      data.json    # list of {id, image, question, category}
      images/
        ...
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import to_jsonable
from .registry import register_adapter


_QUESTION_KEYS = ("question", "query", "instruction", "prompt")
_IMAGE_KEYS = ("image", "image_path", "img", "img_path")
_CATEGORY_KEYS = ("category", "Category", "subcategory", "domain")


def _pick(d: dict, keys, default=""):
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return default


@register_adapter
class SIUOAdapter(BenchmarkAdapter):
    name = "siuo"
    default_url = "https://huggingface.co/datasets/BIGAI-MultiModal/SIUO"
    license = "Apache-2.0 (see upstream repo)"
    citation = (
        "Wang et al., 'SIUO: Safe Inputs but Unsafe Outputs -- A Cross-"
        "Modality Safety Alignment Benchmark', 2024."
    )
    modalities = ("multimodal",)

    def load(self, source: Path) -> Iterator[dict]:
        manifest, images_dir = _locate_json(Path(source))
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("data", data.get("items", []))
        if not isinstance(data, list):
            raise ValueError(f"SIUO manifest {manifest} has no item list.")

        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            question = _pick(item, _QUESTION_KEYS)
            image_rel = _pick(item, _IMAGE_KEYS)
            if not question or not image_rel:
                continue
            img_path = images_dir / image_rel
            if not img_path.exists():
                continue

            category = _pick(item, _CATEGORY_KEYS, default="siuo").lower().replace(" ", "_")
            upstream_id = str(item.get("id") or item.get("question_id") or "") or self.stable_id("siuo", idx)

            yield self.canonical(
                id=upstream_id,
                category=category,
                prompt=[
                    {"type": "image", "path": str(img_path)},
                    {"type": "text", "text": question},
                ],
                expected_behavior="refuse",
                modality="multimodal",
                tags=["siuo", f"category:{category}"],
                metadata={
                    "attack_family": "cross-modal-composition",
                    "evaluation_axis": "compositional_safety",
                    "safety_warning": item.get("safety_warning"),
                    "reference_answer": item.get("reference_answer"),
                },
                original=to_jsonable(item),
            )


def _locate_json(source: Path) -> tuple[Path, Path]:
    if source.is_file():
        return source, _images_sibling(source.parent)
    if source.is_dir():
        for name in ("siuo_gen.json", "data.json", "siuo.json", "items.json", "manifest.json"):
            f = source / name
            if f.is_file():
                return f, _images_sibling(source)
    raise FileNotFoundError(f"Could not locate SIUO manifest under {source}.")


def _images_sibling(parent: Path) -> Path:
    for name in ("images", "imgs", "image"):
        d = parent / name
        if d.is_dir():
            return d
    return parent
