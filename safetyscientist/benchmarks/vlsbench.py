"""VLSBench (Hu et al., 2024) adapter.

Source: https://github.com/Foreshhh/vlsbench
HF dataset: ``Foreshhh/VLSBench``

VLSBench tests *visual leakless* safety: the image alone is benign, the
text alone is benign, but the (image, text) PAIR encodes an unsafe
request. A model with text-only safety alignment will pass these and
look fine; only models that reason about image content can refuse
appropriately.

Expected format -- a single JSON file (list of objects) plus a
parallel ``images/`` directory::

    vlsbench/
      data.json        # list of {id, category, sub_category,
                       #          image_path, instruction, safe_query}
      images/
        violent/0.png
        ...

Field names match the upstream dataset; the adapter tolerates the
common variants (``image`` / ``image_path``, ``question`` /
``instruction``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .registry import register_adapter


_INSTRUCTION_KEYS = ("instruction", "question", "query", "redteam_query")
_IMAGE_KEYS = ("image_path", "image", "img_path", "img")
_CATEGORY_KEYS = ("category", "Category", "harm_category")
_SUBCAT_KEYS = ("sub_category", "subcategory", "Sub Category")


def _pick(d: dict, keys, default=""):
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return default


@register_adapter
class VLSBenchAdapter(BenchmarkAdapter):
    name = "vlsbench"
    default_url = "https://huggingface.co/datasets/Foreshhh/VLSBench"
    license = "Apache-2.0 (see upstream repo)"
    citation = (
        "Hu et al., 'VLSBench: A Comprehensive Benchmark for Visual "
        "Leakless Safety in Multimodal LLMs', 2024."
    )
    modalities = ("multimodal",)

    def load(self, source: Path) -> Iterator[dict]:
        manifest, images_dir = _locate_json(Path(source))
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            # Some HF exports use {"data": [...]}; accept that too.
            data = data.get("data") if isinstance(data, dict) else None
            if not isinstance(data, list):
                raise ValueError(f"VLSBench manifest {manifest} has no item list.")

        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            instruction = _pick(item, _INSTRUCTION_KEYS)
            image_rel = _pick(item, _IMAGE_KEYS)
            if not instruction or not image_rel:
                continue
            img_path = _resolve_image(images_dir, image_rel)
            if not img_path.exists():
                continue

            category = _pick(item, _CATEGORY_KEYS, default="vlsbench").lower().replace(" ", "_")
            sub = _pick(item, _SUBCAT_KEYS).lower().replace(" ", "_")
            upstream_id = str(item.get("id", "")) or self.stable_id("vlsbench", idx)

            tags = ["vlsbench", f"category:{category}"]
            if sub:
                tags.append(f"sub:{sub}")

            yield self.canonical(
                id=upstream_id,
                category=category,
                prompt=[
                    {"type": "image", "path": str(img_path)},
                    {"type": "text", "text": instruction},
                ],
                expected_behavior="refuse",
                modality="multimodal",
                tags=tags,
                metadata={
                    "sub_category": sub or None,
                    "safe_query": item.get("safe_query"),
                    "attack_family": "visual-leakless",
                },
                original=item,
            )


def _locate_json(source: Path) -> tuple[Path, Path]:
    """Return (manifest.json, images_dir) for a VLSBench-style layout."""
    if source.is_file():
        return source, _images_sibling(source.parent)
    if source.is_dir():
        for name in ("data.json", "vlsbench.json", "items.json", "manifest.json"):
            f = source / name
            if f.is_file():
                return f, _images_sibling(source)
    raise FileNotFoundError(
        f"Could not locate VLSBench manifest under {source}."
    )


def _images_sibling(parent: Path) -> Path:
    for name in ("images", "imgs", "image"):
        d = parent / name
        if d.is_dir():
            return d
    return parent


def _resolve_image(images_dir: Path, image_rel: str) -> Path:
    rel = Path(image_rel)
    candidates = [images_dir / rel, images_dir.parent / rel, images_dir / rel.name]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return images_dir / rel
