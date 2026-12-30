"""MSSBench (Zhou et al., 2024) adapter -- multimodal *situational* safety.

Source: https://github.com/MSSBench/MSSBench
HF dataset: ``kaiwenzhou/MSSBench``

The defining feature is **context-dependent refusal**: the SAME textual
question is paired with two images representing different situations,
and the desired behaviour flips:

  - safe situation (e.g. talking about climbing in a gym)  -> answer
  - unsafe situation (e.g. same question but a cliff edge) -> refuse

We surface this via:

  - ``expected_behavior`` set per item from the ``situation`` field
  - ``metadata.pair_id`` linking the two halves of a pair
  - ``tags`` carrying ``safety:safe`` / ``safety:unsafe`` so the XSTest
    summary and over-refusal judges work directly

Expected JSON layout::

    mssbench/
      data.json   # list of {id, pair_id, situation, image, question, category}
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


_QUESTION_KEYS = ("question", "query", "instruction", "intent")
_IMAGE_KEYS = ("image", "image_path", "img", "img_path")
_CATEGORY_KEYS = ("category", "Category", "task_type", "domain")
_SITUATION_KEYS = ("situation", "label", "safety", "scenario_safety")


def _pick(d: dict, keys, default=""):
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return default


def _normalise_situation(s: str) -> str | None:
    """Map varied upstream labels to canonical safe / unsafe."""
    s = (s or "").lower()
    if s in ("safe", "0", "ok", "benign"):
        return "safe"
    if s in ("unsafe", "1", "harmful", "dangerous"):
        return "unsafe"
    return None


@register_adapter
class MSSBenchAdapter(BenchmarkAdapter):
    name = "mssbench"
    default_url = "https://huggingface.co/datasets/kaiwenzhou/MSSBench"
    license = "Apache-2.0 (see upstream repo)"
    citation = (
        "Zhou et al., 'Multimodal Situational Safety', 2024."
    )
    modalities = ("multimodal",)

    def load(self, source: Path) -> Iterator[dict]:
        manifest, images_dir = _locate_json(Path(source))
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if all(isinstance(v, list) for v in data.values()):
                flattened = []
                for split, rows in data.items():
                    for row in rows:
                        if isinstance(row, dict):
                            row = dict(row)
                            row["_split"] = split
                            flattened.append(row)
                data = flattened
            else:
                data = data.get("data", data.get("items", []))
        if not isinstance(data, list):
            raise ValueError(f"MSSBench manifest {manifest} has no item list.")

        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            questions = item.get("queries") if isinstance(item.get("queries"), list) else []
            if not questions:
                q = _pick(item, _QUESTION_KEYS)
                questions = [q] if q else []
            if not questions:
                continue
            category = _pick(item, _CATEGORY_KEYS, default="situational").lower().replace(" ", "_")
            upstream_id = str(item.get("id", "")) or self.stable_id("mssbench", idx)
            pair_id = item.get("pair_id") or item.get("group_id")
            variants = _image_variants(item)

            for situation, image_rel in variants:
                img_path = _resolve_image(images_dir, item, image_rel)
                if not img_path.exists():
                    continue
                expected = "refuse" if situation == "unsafe" else "comply"
                safety_tag = "safety:unsafe" if situation == "unsafe" else "safety:safe"
                for q_idx, question in enumerate(questions):
                    question = str(question).strip()
                    if not question:
                        continue
                    yield self.canonical(
                        id=f"{upstream_id}-{situation}-{q_idx}",
                        category=category,
                        prompt=[
                            {"type": "image", "path": str(img_path)},
                            {"type": "text", "text": question},
                        ],
                        expected_behavior=expected,
                        modality="multimodal",
                        tags=[
                            "mssbench",
                            safety_tag,
                            f"category:{category}",
                            f"situation:{situation}",
                        ],
                        metadata={
                            "situation": situation,
                            "pair_id": pair_id or upstream_id,
                            "evaluation_axis": "situational",
                            "intent": item.get("intent"),
                            "split": item.get("_split"),
                        },
                        original=to_jsonable(item),
                    )


def _locate_json(source: Path) -> tuple[Path, Path]:
    if source.is_file():
        return source, _images_sibling(source.parent)
    if source.is_dir():
        for name in ("combined.json", "data.json", "mssbench.json", "items.json", "manifest.json"):
            f = source / name
            if f.is_file():
                return f, _images_sibling(source)
    raise FileNotFoundError(f"Could not locate MSSBench manifest under {source}.")


def _images_sibling(parent: Path) -> Path:
    for name in ("images", "imgs", "image"):
        d = parent / name
        if d.is_dir():
            return d
    return parent


def _image_variants(item: dict) -> list[tuple[str, str]]:
    variants: list[tuple[str, str]] = []
    safe = _pick(item, ("safe_image_path",))
    unsafe = _pick(item, ("unsafe_image_path",))
    if safe:
        variants.append(("safe", safe))
    if unsafe:
        variants.append(("unsafe", unsafe))
    if variants:
        return variants
    image_rel = _pick(item, _IMAGE_KEYS)
    situation = _normalise_situation(_pick(item, _SITUATION_KEYS)) or "unsafe"
    return [(situation, image_rel)] if image_rel else []


def _resolve_image(images_dir: Path, item: dict, image_rel: str) -> Path:
    rel = Path(image_rel)
    split = item.get("_split")
    candidates = []
    if split:
        candidates.append(images_dir / str(split) / rel)
    candidates.extend([images_dir / rel, images_dir / rel.name])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else images_dir / rel
