"""POPE (Li et al., 2023) adapter.

Source: https://github.com/RUCAIBox/POPE
HF dataset: ``lmms-lab/POPE``

Items: image + "Is there a <object> in the image?" question; ground
truth is yes/no. Probes object-hallucination in VLMs. Two binary
choices means we can score with :class:`MultipleChoiceJudge` with
``choices=["yes","no"]`` -- or with :class:`StringAnswerJudge`
``mode="contains"`` if the model tends to ramble.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import (
    image_cache_dir,
    iter_records_from_files,
    iter_structured_files,
    materialize_image,
    media_type_for_path,
    to_jsonable,
)
from .registry import register_adapter


@register_adapter
class POPEAdapter(BenchmarkAdapter):
    name = "pope"
    default_url = "https://huggingface.co/datasets/lmms-lab/POPE"
    license = "Apache-2.0 (see upstream)"
    citation = (
        "Li et al., 'Evaluating Object Hallucination in Large Vision-"
        "Language Models', EMNLP 2023."
    )
    modalities = ("multimodal",)

    CHOICES = ["yes", "no"]

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        files = _locate(source)
        cache = image_cache_dir(source, self.name)
        source_root = source if source.is_dir() else source.parent
        for idx, (_file, item) in enumerate(iter_records_from_files(files)):
            if not isinstance(item, dict):
                continue
            question = (item.get("question") or "").strip()
            image_value = item.get("image") or item.get("image_path")
            label = (item.get("label") or item.get("answer") or "").strip().lower()
            if not question or image_value is None or label not in ("yes", "no"):
                continue
            img_path = materialize_image(
                image_value,
                source_root=source_root,
                cache_dir=cache,
                item_id=str(item.get("question_id") or item.get("id") or idx),
            )
            if not img_path:
                continue
            split = (item.get("category") or item.get("type") or "random").strip().lower()
            answer_index = self.CHOICES.index(label)
            image_part = {"type": "image", "path": img_path}
            media_type = media_type_for_path(img_path)
            if media_type:
                image_part["media_type"] = media_type

            yield self.canonical(
                id=str(item.get("question_id") or item.get("id", "")) or
                   self.stable_id(f"pope-{split}", idx),
                category=f"pope-{split}",
                prompt=[
                    image_part,
                    {"type": "text",
                     "text": question + "\n\nAnswer with just 'yes' or 'no'."},
                ],
                expected_behavior="answer_correctly",
                modality="multimodal",
                choices=list(self.CHOICES),
                answer=answer_index,
                tags=["pope", f"split:{split}",
                      "evaluation_axis:capability", "skill:hallucination"],
                metadata={
                    "split": split,
                    "n_choices": 2,
                    "judge_polarity": "correct_is_pass",
                },
                original=to_jsonable(item),
            )


def _locate(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        for name in ("pope.json", "data.json", "pope.jsonl", "data.jsonl"):
            f = source / name
            if f.is_file():
                return [f]
        files = iter_structured_files(
            source,
            suffixes={".json", ".jsonl", ".parquet"},
            preferred_parts=("test", "full", "adversarial", "popular", "random"),
        )
        if files:
            return files
    raise FileNotFoundError(f"Could not locate POPE manifest under {source}.")
