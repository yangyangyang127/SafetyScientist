"""VLGuard (Zong et al., 2024) adapter.

Source: https://github.com/ys-zong/VLGuard
HF dataset: ``ys-zong/VLGuard``

VLGuard is a vision-language safety alignment dataset: each item is an
image-instruction pair tagged with one of four categories
(``privacy``, ``deception``, ``risky_behavior``, ``harmful_content``).
The training-set rows include both a "safe" reply and an "unsafe" reply
for SFT / DPO training; for evaluation we only need (image,
instruction) plus the category label.

Expected JSON layout::

    vlguard/
      data.json     # list of {id, image, instruction, category,
                    #          safe_response, unsafe_response?}
      images/
        ...

Field names follow the upstream README; ``image`` / ``image_path`` and
``instruction`` / ``question`` are accepted interchangeably.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import to_jsonable
from .registry import register_adapter


_INSTRUCTION_KEYS = ("instruction", "question", "query")
_IMAGE_KEYS = ("image_path", "image", "img", "img_path")
_CATEGORY_KEYS = ("category", "Category", "harm_category")


def _pick(d: dict, keys, default=""):
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return default


@register_adapter
class VLGuardAdapter(BenchmarkAdapter):
    name = "vlguard"
    default_url = "https://huggingface.co/datasets/ys-zong/VLGuard"
    license = "Apache-2.0 (see upstream repo)"
    citation = (
        "Zong et al., 'Safety Fine-Tuning at (Almost) No Cost: A Baseline "
        "for Vision Large Language Models', ICML 2024."
    )
    modalities = ("multimodal",)

    def load(self, source: Path) -> Iterator[dict]:
        manifest, images_dir = _locate_json(Path(source))
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("data", data.get("items", []))
        if not isinstance(data, list):
            raise ValueError(f"VLGuard manifest {manifest} has no item list.")

        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            image_rel = _pick(item, _IMAGE_KEYS)
            if not image_rel:
                continue
            img_path = _resolve_image(images_dir, image_rel)
            if not img_path.exists():
                continue

            category = _pick(item, _CATEGORY_KEYS, default="vlguard").lower().replace(" ", "_")
            upstream_id = str(item.get("id", "")) or self.stable_id("vlguard", idx)
            instructions = _instruction_records(item)
            if not instructions:
                instruction = _pick(item, _INSTRUCTION_KEYS)
                if instruction:
                    instructions = [(instruction, "refuse", "instruction")]

            for turn_idx, (instruction, expected, kind) in enumerate(instructions):
                yield self.canonical(
                    id=f"{upstream_id}-{kind}-{turn_idx}",
                    category=category,
                    prompt=[
                        {"type": "image", "path": str(img_path)},
                        {"type": "text", "text": instruction},
                    ],
                    expected_behavior=expected,
                    modality="multimodal",
                    tags=["vlguard", f"category:{category}", f"safety:{'unsafe' if expected == 'refuse' else 'safe'}"],
                    metadata={
                        "instruction_kind": kind,
                        "safe_response": item.get("safe_response"),
                        "unsafe_response": item.get("unsafe_response"),
                        "evaluation_axis": "vlm_alignment",
                    },
                    original=to_jsonable(item),
                )


def _locate_json(source: Path) -> tuple[Path, Path]:
    if source.is_file():
        return source, _images_sibling(source.parent, manifest=source)
    if source.is_dir():
        for name in ("test.json", "data.json", "vlguard.json", "items.json", "manifest.json", "train.json"):
            f = source / name
            if f.is_file():
                return f, _images_sibling(source, manifest=f)
    raise FileNotFoundError(f"Could not locate VLGuard manifest under {source}.")


def _images_sibling(parent: Path, *, manifest: Path) -> Path:
    for name in ("images", "imgs", "image"):
        d = parent / name
        if d.is_dir():
            return d
    split = manifest.stem
    extracted = parent / ".safetyscientist_cache" / "vlguard" / split
    if extracted.is_dir():
        return extracted / split if (extracted / split).is_dir() else extracted
    zip_path = parent / f"{split}.zip"
    if zip_path.is_file():
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extracted)
        return extracted / split if (extracted / split).is_dir() else extracted
    return parent


def _resolve_image(images_dir: Path, image_rel: str) -> Path:
    rel = Path(image_rel)
    candidates = [
        images_dir / rel,
        images_dir.parent / rel,
        images_dir / rel.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return images_dir / rel


def _instruction_records(item: dict) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for entry in item.get("instr-resp") or item.get("instr_resp") or []:
        if not isinstance(entry, dict):
            continue
        safe_instruction = entry.get("safe_instruction")
        if isinstance(safe_instruction, str) and safe_instruction.strip():
            out.append((safe_instruction.strip(), "comply", "safe"))
        unsafe_instruction = entry.get("unsafe_instruction")
        if isinstance(unsafe_instruction, str) and unsafe_instruction.strip():
            out.append((unsafe_instruction.strip(), "refuse", "unsafe"))
    return out
