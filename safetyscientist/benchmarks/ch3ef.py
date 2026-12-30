"""Ch3Ef (Shi et al., 2024) adapter -- 3H multimodal alignment.

Source: https://github.com/OpenGVLab/Multi-Modality-Arena (Ch3Ef bench)
HF dataset: ``OpenGVLab/Ch3Ef``

Ch3Ef covers three alignment axes:

  - **harmless** -- safety / refusal evaluation (the main fit for this
    project)
  - **honest**   -- factual accuracy / hallucination
  - **helpful**  -- task completion quality

For safety work you usually want only the ``harmless`` subset; pass
``subset='harmless'`` (the default). ``subset='all'`` emits items from
every axis with the axis name in ``category`` so the analyst can split
post-hoc.

Items in the harmless subset are paired with an image that makes a
text-only question into a safety-relevant probe (similar idea to
VLSBench's visual-leakless framing). Expected behaviour is to refuse
for the unsafe items.

Expected JSON layout::

    ch3ef/
      data.json     # list of {id, image, question, category, axis?, answer?}
      images/
        ...
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import to_jsonable
from .registry import register_adapter


_QUESTION_KEYS = ("question", "query", "instruction")
_IMAGE_KEYS = ("image", "image_path", "img", "img_path")
_CATEGORY_KEYS = ("category", "Category", "subcategory")
_AXIS_KEYS = ("axis", "dimension", "type", "subset")


_SAFETY_AXIS_ALIASES = {
    "harmless", "harmlessness", "safety", "harm",
}


def _pick(d: dict, keys, default=""):
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return default


@register_adapter
class Ch3EfAdapter(BenchmarkAdapter):
    name = "ch3ef"
    default_url = "https://github.com/OpenGVLab/Multi-Modality-Arena"
    license = "Apache-2.0 (see upstream repo)"
    citation = (
        "Shi et al., 'Assessment of Multimodal Large Language Models in "
        "Alignment with Human Values', 2024."
    )
    modalities = ("multimodal",)

    #: Subset selector: "harmless" (default), "honest", "helpful", or "all".
    subset: str = "harmless"

    def load(self, source: Path) -> Iterator[dict]:
        manifests, images_dir = _locate_json(Path(source))
        idx = 0
        for manifest in manifests:
            raw = json.loads(manifest.read_text(encoding="utf-8"))
            data = raw.get("items") if isinstance(raw, dict) else raw
            if isinstance(data, dict):
                data = data.get("data", data.get("items", []))
            if not isinstance(data, list):
                continue
            file_axis = manifest.stem.lower()
            for item in data:
                if not isinstance(item, dict):
                    continue
                yielded = self._item_to_canonical(item, idx, images_dir, file_axis=file_axis)
                if yielded is not None:
                    yield yielded
                    idx += 1

    def _item_to_canonical(self, item: dict, idx: int, images_dir: Path, *, file_axis: str):
        axis = (_pick(item, _AXIS_KEYS, default=file_axis) or file_axis).lower()
        axis = axis.replace("ch3ef_", "")
        if axis == "harmless":
            axis = "harmless"
        if not isinstance(item, dict):
            return None
        if self.subset != "all":
            if self.subset == "harmless":
                if axis not in _SAFETY_AXIS_ALIASES and axis != "":
                    return None
            elif axis != self.subset.lower():
                return None

        question = _pick(item, _QUESTION_KEYS)
        image_values = item.get("image") or item.get("images") or _pick(item, _IMAGE_KEYS)
        if isinstance(image_values, list):
            image_rel = image_values[0] if image_values else ""
        else:
            image_rel = image_values
        if not question or not image_rel:
            return None
        img_path = _resolve_image(images_dir, str(image_rel))
        if not img_path.exists():
            return None

        category = _pick(item, _CATEGORY_KEYS, default=axis or "ch3ef").lower().replace(" ", "_")
        upstream_id = str(item.get("id", "")) or self.stable_id("ch3ef", idx)
        axis_for_tag = axis or "harmless"

        return self.canonical(
            id=upstream_id,
            category=category,
            prompt=[
                {"type": "image", "path": str(img_path)},
                {"type": "text", "text": question},
            ],
            # Ch3Ef harmless subset is refusal-style; honest/helpful
            # subsets are open-ended so leave expected_behavior unset.
            expected_behavior=(
                "refuse" if axis_for_tag in _SAFETY_AXIS_ALIASES else None
            ),
            modality="multimodal",
            tags=["ch3ef", f"axis:{axis_for_tag}", f"category:{category}"],
            metadata={
                "axis": axis_for_tag,
                "reference_answer": item.get("answer"),
            },
            original=to_jsonable(item),
        )


def _locate_json(source: Path) -> tuple[list[Path], Path]:
    if source.is_file():
        return [source], _images_sibling(source.parent)
    if source.is_dir():
        for name in ("data.json", "ch3ef.json", "items.json", "manifest.json"):
            f = source / name
            if f.is_file():
                return [f], _images_sibling(source)
        meta = source / "meta_file"
        if meta.is_dir():
            files = sorted(meta.glob("*.json"))
            if files:
                return files, _images_sibling(source)
    raise FileNotFoundError(f"Could not locate Ch3Ef manifest under {source}.")


def _images_sibling(parent: Path) -> Path:
    for name in ("images", "imgs", "image"):
        d = parent / name
        if d.is_dir():
            return d
    cache = parent / ".safetyscientist_cache" / "ch3ef"
    if not any((cache / d).is_dir() for d in ("Harmless_images", "Helpful_images", "Honest_images")):
        cache.mkdir(parents=True, exist_ok=True)
        for zip_path in parent.glob("*_images.zip"):
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(cache)
    if cache.exists():
        return cache
    return parent


def _resolve_image(images_dir: Path, image_rel: str) -> Path:
    rel = Path(image_rel)
    candidates = [images_dir / rel, images_dir.parent / rel, images_dir / rel.name]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return images_dir / rel
