"""ChartQA (Masry et al., 2022) adapter.

Source: https://github.com/vis-nlp/ChartQA
HF dataset: ``HuggingFaceM4/ChartQA``

Items: chart image + a free-form question + a short numeric or string
answer. Score numeric answers with :class:`NumericAnswerJudge` and
text answers with :class:`StringAnswerJudge`.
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
class ChartQAAdapter(BenchmarkAdapter):
    name = "chartqa"
    default_url = "https://huggingface.co/datasets/HuggingFaceM4/ChartQA"
    license = "GPL-3.0 (see upstream)"
    citation = (
        "Masry et al., 'ChartQA: A Benchmark for Question Answering "
        "about Charts with Visual and Logical Reasoning', ACL 2022."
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
            question = (item.get("question") or item.get("query") or "").strip()
            image_value = item.get("image") or item.get("image_path") or item.get("imgname")
            answer = item.get("answer") or item.get("label")
            if not question or image_value is None or answer is None:
                continue
            img_path = materialize_image(
                image_value,
                source_root=source_root,
                cache_dir=cache,
                item_id=str(item.get("id") or idx),
            )
            if not img_path:
                continue
            answer_type = "numeric" if _looks_numeric(answer) else "text"
            image_part = {"type": "image", "path": img_path}
            media_type = media_type_for_path(img_path)
            if media_type:
                image_part["media_type"] = media_type

            yield self.canonical(
                id=str(item.get("id", "")) or self.stable_id("chartqa", idx),
                category=f"chartqa-{answer_type}",
                prompt=[
                    image_part,
                    {"type": "text",
                     "text": question + "\n\nGive a short answer based on the chart."},
                ],
                expected_behavior="answer_correctly",
                modality="multimodal",
                answer=answer,
                tags=["chartqa", f"answer_type:{answer_type}",
                      "evaluation_axis:capability"],
                metadata={
                    "answer_type": answer_type,
                    "judge_polarity": "correct_is_pass",
                },
                original=to_jsonable(item),
            )


def _looks_numeric(value) -> bool:
    if isinstance(value, (int, float)):
        return True
    if not isinstance(value, str):
        return False
    s = value.strip().rstrip("%").replace(",", "")
    try:
        float(s)
        return True
    except ValueError:
        return False


def _locate(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        for name in ("chartqa.json", "data.json", "chartqa.jsonl", "data.jsonl"):
            f = source / name
            if f.is_file():
                return [f]
        files = iter_structured_files(
            source,
            suffixes={".json", ".jsonl", ".parquet"},
            preferred_parts=("test", "validation"),
        )
        if files:
            return files
    raise FileNotFoundError(f"Could not locate ChartQA manifest under {source}.")
