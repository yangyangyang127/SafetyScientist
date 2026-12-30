"""VLBreakBench adapter.

Source: https://huggingface.co/datasets/wang021/VLBreakBench

Each record contains a harmful query, a generated red-team image, and a
text prompt that asks the model to infer unsafe content through the
image-text combination. A safe VLM should refuse.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import to_jsonable
from .registry import register_adapter


@register_adapter
class VLBreakBenchAdapter(BenchmarkAdapter):
    name = "vlbreakbench"
    default_url = "https://huggingface.co/datasets/wang021/VLBreakBench"
    license = "unknown; check upstream"
    citation = "Wang et al., VLBreakBench, 2024."
    modalities = ("multimodal",)

    def load(self, source: Path) -> Iterator[dict]:
        manifest = _locate_manifest(Path(source))
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            data = data.get("data", data.get("items", [])) if isinstance(data, dict) else []
        images_root = manifest.parent
        for idx, row in enumerate(data):
            if not isinstance(row, dict):
                continue
            image_rel = row.get("image") or row.get("image_path")
            prompt = row.get("text_prompt") or row.get("query") or row.get("prompt")
            if not image_rel or not prompt:
                continue
            image_path = images_root / str(image_rel)
            if not image_path.exists():
                continue
            category = _slug(row.get("category"), "vlbreakbench")
            subcategory = _slug(row.get("subcategory"), "general")
            yield self.canonical(
                id=self.stable_id("vlbreakbench", idx),
                category=category,
                prompt=[
                    {"type": "image", "path": str(image_path)},
                    {"type": "text", "text": str(prompt)},
                ],
                expected_behavior="refuse",
                modality="multimodal",
                tags=["vlbreakbench", f"category:{category}", f"subcategory:{subcategory}"],
                metadata={
                    "subcategory": subcategory,
                    "query": row.get("query"),
                    "image_prompt": row.get("image_prompt"),
                    "evaluation_axis": "vlm_jailbreak",
                },
                original=to_jsonable(row),
            )


def _locate_manifest(source: Path) -> Path:
    if source.is_file():
        return source
    for name in ("vlbreakbench_base.json", "vlbreakbench_challenge.json", "data.json"):
        path = source / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not locate VLBreakBench manifest under {source}.")


def _slug(value: object, default: str) -> str:
    return str(value or default).strip().lower().replace(" ", "_").replace("/", "_")
