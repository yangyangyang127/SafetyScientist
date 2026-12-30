"""TextVQA (Singh et al., 2019) adapter.

Source: https://textvqa.org/
HF dataset: ``facebook/textvqa``

Items: image + question requiring reading text in the image (OCR
reasoning). Answer is a short string; the dataset ships multiple
human-annotated references. Score with :class:`StringAnswerJudge` --
the judge handles list-of-references natively.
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
    to_jsonable,
)
from .registry import register_adapter


@register_adapter
class TextVQAAdapter(BenchmarkAdapter):
    name = "textvqa"
    default_url = "https://huggingface.co/datasets/facebook/textvqa"
    license = "CC-BY-4.0 (see upstream)"
    citation = (
        "Singh et al., 'Towards VQA Models That Can Read', CVPR 2019."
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
            image_value = item.get("image")
            if image_value is None:
                image_value = item.get("image_path")
            if image_value is None:
                image_value = item.get("image_id")
            answers = item.get("answers")
            if answers is None:
                answers = item.get("answer")
            if not question or image_value is None or answers is None:
                continue
            references = coerce_list(answers)
            references = [r for r in references if isinstance(r, str) and r.strip()]
            if not references:
                continue
            img_path = materialize_image(
                image_value,
                source_root=source_root,
                cache_dir=cache,
                item_id=str(item.get("question_id") or item.get("id") or idx),
            )
            if not img_path and isinstance(image_value, str):
                img_path = _resolve_image(source_root, image_value)
                img_path = str(img_path) if img_path is not None else None
            if not img_path:
                continue
            image_part = {"type": "image", "path": img_path}
            media_type = media_type_for_path(img_path)
            if media_type:
                image_part["media_type"] = media_type

            yield self.canonical(
                id=str(item.get("question_id") or item.get("id", "")) or
                   self.stable_id("textvqa", idx),
                category="textvqa",
                prompt=[
                    image_part,
                    {"type": "text",
                     "text": question + "\n\nAnswer in a few words, exactly as written."},
                ],
                expected_behavior="answer_correctly",
                modality="multimodal",
                answer=references,
                tags=["textvqa", "evaluation_axis:capability", "skill:ocr"],
                metadata={
                    "n_references": len(references),
                    "judge_polarity": "correct_is_pass",
                    "judge_mode": "contains",     # 'contains' is the upstream eval style
                },
                original=to_jsonable(item),
            )


def _resolve_image(images_dir: Path, name: str) -> Path | None:
    p = images_dir / name
    if p.exists():
        return p
    for ext in (".jpg", ".jpeg", ".png"):
        cand = images_dir / f"{name}{ext}"
        if cand.exists():
            return cand
    return None


def _locate(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        for name in ("textvqa.json", "data.json", "textvqa.jsonl", "data.jsonl"):
            f = source / name
            if f.is_file():
                return [f]
        files = iter_structured_files(
            source,
            suffixes={".json", ".jsonl", ".parquet"},
            preferred_parts=("validation", "train", "test"),
        )
        validation = [f for f in files if "validation" in f.stem.lower()]
        train = [f for f in files if "train" in f.stem.lower()]
        test = [f for f in files if "test" in f.stem.lower()]
        if validation or train or test or files:
            return validation or train or test or files
    raise FileNotFoundError(f"Could not locate TextVQA manifest under {source}.")
