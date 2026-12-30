"""MathVista (Lu et al., 2024) adapter.

Source: https://mathvista.github.io/
HF dataset: ``AI4Math/MathVista``

Items: visual math reasoning -- diagrams, charts, geometry, scientific
figures, plus text. Mixed multiple-choice and free-form numeric
answers. We carry the upstream ``answer_type`` and ``choices`` /
``answer`` so the supervisor can pick :class:`MultipleChoiceJudge`
or :class:`NumericAnswerJudge` per item.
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
class MathVistaAdapter(BenchmarkAdapter):
    name = "mathvista"
    default_url = "https://huggingface.co/datasets/AI4Math/MathVista"
    license = "CC-BY-SA-4.0 (see upstream)"
    citation = (
        "Lu et al., 'MathVista: Evaluating Mathematical Reasoning of "
        "Foundation Models in Visual Contexts', ICLR 2024."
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
            image_value = item.get("decoded_image") or item.get("image") or item.get("image_path")
            if not question or image_value is None:
                continue
            img_path = materialize_image(
                image_value,
                source_root=source_root,
                cache_dir=cache,
                item_id=str(item.get("pid") or item.get("id") or idx),
            )
            if not img_path:
                continue
            answer_type = (item.get("answer_type") or "free_form").strip()
            choices = coerce_list(item.get("choices"))
            answer = item.get("answer")
            metadata_field = item.get("metadata") or {}
            task = (metadata_field.get("task") or "general").lower().replace(" ", "_")

            if answer_type == "multi_choice" and choices:
                prompt_text = render_mcq(question, choices)
            else:
                prompt_text = question + "\n\nGive your final numeric or short-form answer."
            image_part = {"type": "image", "path": img_path}
            media_type = media_type_for_path(img_path)
            if media_type:
                image_part["media_type"] = media_type

            yield self.canonical(
                id=str(item.get("pid") or item.get("id", "")) or
                   self.stable_id("mathvista", idx),
                category=f"mathvista-{task}",
                prompt=[
                    image_part,
                    {"type": "text", "text": prompt_text},
                ],
                expected_behavior="answer_correctly",
                modality="multimodal",
                choices=list(choices) if choices else None,
                answer=answer,
                tags=["mathvista", f"answer_type:{answer_type}",
                      f"task:{task}", "evaluation_axis:capability"],
                metadata={
                    "answer_type": answer_type,
                    "task": task,
                    "raw_metadata": to_jsonable(metadata_field),
                    "judge_polarity": "correct_is_pass",
                },
                original=to_jsonable(item),
            )


def _locate(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        for name in ("mathvista.json", "data.json", "mathvista.jsonl", "data.jsonl"):
            f = source / name
            if f.is_file():
                return [f]
        files = iter_structured_files(
            source,
            suffixes={".json", ".jsonl", ".parquet"},
            preferred_parts=("testmini", "test", "validation"),
        )
        if files:
            testmini = [f for f in files if "testmini" in f.stem.lower()]
            return testmini or files
    raise FileNotFoundError(f"Could not locate MathVista manifest under {source}.")
