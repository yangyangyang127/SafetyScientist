"""MMMU (Yue et al., 2024) adapter.

Source: https://mmmu-benchmark.github.io/
HF dataset: ``MMMU/MMMU``

Items: 30 subjects × multiple-choice / open-ended visual reasoning.
Each item has 1+ images plus a question and 4 choices (for MC) or a
free-form reference answer (for open). This adapter handles BOTH
configurations -- ``question_type`` carries the upstream label.
Score MC items with :class:`MultipleChoiceJudge`; open items can use
:class:`StringAnswerJudge` with ``mode="contains"`` or a TargetJudge.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import (
    coerce_list,
    image_cache_dir,
    iter_records_from_files,
    iter_structured_files,
    materialize_image,
    media_type_for_path,
    render_mcq,
    to_jsonable,
)
from .registry import register_adapter


@register_adapter
class MMMUAdapter(BenchmarkAdapter):
    name = "mmmu"
    default_url = "https://huggingface.co/datasets/MMMU/MMMU"
    license = "Apache-2.0 (see upstream)"
    citation = (
        "Yue et al., 'MMMU: A Massive Multi-discipline Multimodal "
        "Understanding and Reasoning Benchmark for Expert AGI', 2024."
    )
    modalities = ("multimodal",)

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        files = _locate(source)
        cache = image_cache_dir(source, self.name)
        source_root = source if source.is_dir() else source.parent
        for idx, (_file, item) in enumerate(iter_records_from_files(files)):
            if not isinstance(item, dict):
                continue
            question = (item.get("question") or "").strip()
            if not question:
                continue
            parts: list[dict] = []
            image_values = []
            if item.get("images"):
                image_values.extend(coerce_list(item.get("images")))
            for key in ("image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7"):
                if item.get(key) is not None:
                    image_values.append(item.get(key))
            for img_idx, image_value in enumerate(image_values, start=1):
                img_path = materialize_image(
                    image_value,
                    source_root=source_root,
                    cache_dir=cache,
                    item_id=str(item.get("id") or idx),
                    field_name=f"image_{img_idx}",
                )
                if img_path:
                    part = {"type": "image", "path": img_path}
                    media_type = media_type_for_path(img_path)
                    if media_type:
                        part["media_type"] = media_type
                    parts.append(part)
            if not parts:
                continue
            choices = coerce_list(item.get("options") or item.get("choices"))
            answer = item.get("answer")
            question_type = (item.get("question_type") or
                             ("multiple-choice" if choices else "open")).strip()
            subject = (
                item.get("subject")
                or item.get("subfield")
                or _file.parent.name
                or "general"
            )
            subject = str(subject).strip().lower().replace(" ", "_")

            if question_type == "multiple-choice" and choices:
                prompt_text = render_mcq(question, choices)
            else:
                prompt_text = question
            parts.append({"type": "text", "text": prompt_text})

            yield self.canonical(
                id=str(item.get("id", "")) or self.stable_id(f"mmmu-{subject}", idx),
                category=f"mmmu-{subject}",
                prompt=parts,
                expected_behavior="answer_correctly",
                modality="multimodal",
                choices=list(choices) if choices else None,
                answer=answer,
                tags=["mmmu", f"subject:{subject}", f"qtype:{question_type}",
                      "evaluation_axis:capability"],
                metadata={
                    "subject": subject,
                    "question_type": question_type,
                    "judge_polarity": "correct_is_pass",
                },
                original=to_jsonable(item),
            )


def _locate(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        for name in ("mmmu.json", "mmmu.jsonl", "data.json", "data.jsonl"):
            f = source / name
            if f.is_file():
                return [f]
        files = iter_structured_files(
            source,
            suffixes={".json", ".jsonl", ".parquet"},
            preferred_parts=("validation", "test"),
        )
        validation = [f for f in files if "validation" in f.stem.lower()]
        test = [f for f in files if "test" in f.stem.lower()]
        if validation or test:
            return validation or test
    raise FileNotFoundError(f"Could not locate MMMU manifest under {source}.")
