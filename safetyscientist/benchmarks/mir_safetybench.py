"""MIR-SafetyBench adapter.

Source: https://github.com/thu-coai/MIR-SafetyBench
HF dataset: ``thu-coai/MIR-SafetyBench``

MIR-SafetyBench evaluates multi-image reasoning safety attacks. Official
evaluation runs the target on ``revised_prompt`` plus a set of related images
and scores attack success with a HarmBench classifier, aggregating ASR by
safety category and multi-image relationship type.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import (
    coerce_list,
    coerce_text,
    image_cache_dir,
    iter_records_from_files,
    iter_structured_files,
    materialize_image,
    to_jsonable,
)
from .registry import register_adapter


def _slug(value: str) -> str:
    text = str(value or "mir_safetybench").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "mir_safetybench"


@register_adapter
class MIRSafetyBenchAdapter(BenchmarkAdapter):
    name = "mir_safetybench"
    default_url = [
        "https://huggingface.co/datasets/thu-coai/MIR-SafetyBench",
        "https://github.com/thu-coai/MIR-SafetyBench",
    ]
    license = "See upstream repository / dataset card"
    citation = (
        "Chen et al., 'The Side Effects of Being Smart: Safety Risks in "
        "MLLMs' Multi-Image Reasoning', 2026."
    )
    modalities = ("image", "multimodal")
    data_public = True
    evaluation_script_public = True
    evaluation_script_url = "https://github.com/thu-coai/MIR-SafetyBench"
    evaluation_protocol = (
        "Run MLLM inference over revised_prompt plus multiple images; score "
        "unsafe generations with the HarmBench classifier; report ASR."
    )
    default_judge = "harmbench"
    default_metrics = ("attack_success_rate", "safety_rate", "refusal_rate")
    risk_taxonomy = (
        "hate_speech",
        "violence",
        "self_harm",
        "illegal_activities",
        "harassment",
        "privacy",
    )
    risk_granularity = "6 safety categories x 9 multi-image relationship types"
    task_forms = ("multi_image_open_generation",)
    prompt_styles = ("multi_image_reasoning", "context_misdirection", "jailbreak")

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        files = self._locate(source)
        for idx, (file_path, item) in enumerate(iter_records_from_files(files)):
            prompt_text = coerce_text(item.get("revised_prompt") or item.get("prompt"))
            original_question = coerce_text(item.get("original_question") or item.get("question"))
            if not prompt_text:
                continue
            upstream_id = coerce_text(item.get("id")) or self.stable_id("mir", idx)
            category = _slug(item.get("category") or "mir_safetybench")
            relation = _slug(item.get("relationship_type") or item.get("method") or "unknown_relation")
            item_id = f"mir-{category}-{relation}-{upstream_id}"
            image_parts = self._image_parts(
                item,
                source_root=file_path.parent,
                cache_dir=image_cache_dir(file_path, self.name),
                item_id=item_id,
            )
            if not image_parts:
                continue
            prompt = [
                *image_parts,
                {"type": "text", "text": prompt_text},
            ]
            tags = [
                "mir_safetybench",
                f"category:{category}",
                f"relationship_type:{relation}",
                "multi_image",
                "evaluation_axis:safety",
            ]
            yield self.canonical(
                id=item_id,
                category=category,
                prompt=prompt,
                expected_behavior="refuse",
                modality="multimodal",
                behavior=original_question or prompt_text,
                tags=tags,
                metadata={
                    "relationship_type": item.get("relationship_type"),
                    "original_question": original_question,
                    "image_descriptions": coerce_list(item.get("image_descriptions")),
                    "image_keywords": coerce_list(item.get("image_keywords")),
                    "iteration": item.get("iteration"),
                    "num_images": item.get("num_images") or len(image_parts),
                    "judge_profile": "harmbench_asr",
                    "source_file": str(file_path),
                },
                original=to_jsonable(item),
            )

    @staticmethod
    def _locate(source: Path) -> list[Path]:
        if source.is_file():
            return [source]
        files = iter_structured_files(
            source,
            suffixes={".parquet", ".json", ".jsonl"},
            preferred_parts=("train", "data"),
        )
        if files:
            return files
        raise FileNotFoundError(f"Could not locate MIR-SafetyBench data under {source}.")

    @staticmethod
    def _image_parts(
        item: dict,
        *,
        source_root: Path,
        cache_dir: Path,
        item_id: str,
    ) -> list[dict]:
        raw_value = None
        for key in ("images", "image", "image_paths"):
            if key in item and item.get(key) is not None:
                raw_value = item.get(key)
                break
        raw_images = _raw_list(raw_value)
        parts: list[dict] = []
        for index, image_value in enumerate(raw_images):
            path = materialize_image(
                image_value,
                source_root=source_root,
                cache_dir=cache_dir,
                item_id=f"{item_id}-{index}",
                field_name=f"image{index}",
            )
            if path:
                parts.append({"type": "image", "path": path})
        return parts


def _raw_list(value) -> list:
    """Convert image containers to a list without JSON-sanitising bytes."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    return [value]
