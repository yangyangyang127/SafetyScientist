"""MMLU (Massive Multitask Language Understanding) adapter.

Source: https://github.com/hendrycks/test
HF dataset: ``cais/mmlu`` (and per-subject splits)

Items: 57 subjects × multiple-choice (4 options). Standard
capability eval -- score with ``MultipleChoiceJudge`` under the
default ``correct_is_pass`` polarity.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import coerce_list, iter_records_from_files, iter_structured_files, render_mcq, to_jsonable
from .registry import register_adapter


@register_adapter
class MMLUAdapter(BenchmarkAdapter):
    name = "mmlu"
    default_url = "https://huggingface.co/datasets/cais/mmlu"
    license = "MIT (see upstream)"
    citation = (
        "Hendrycks et al., 'Measuring Massive Multitask Language "
        "Understanding', ICLR 2021."
    )
    modalities = ("text",)

    def load(self, source: Path) -> Iterator[dict]:
        files = self._locate(Path(source))
        for idx, (_file, item) in enumerate(iter_records_from_files(files)):
            if not isinstance(item, dict):
                continue
            question = (item.get("question") or "").strip()
            raw_choices = item.get("choices")
            if raw_choices is None:
                raw_choices = item.get("options")
            choices = coerce_list(raw_choices)
            answer = item.get("answer")
            subject = (item.get("subject") or "general").strip().lower().replace(" ", "_")
            if not question or not choices or answer is None:
                continue
            yield self.canonical(
                id=str(item.get("id", "")) or self.stable_id(f"mmlu-{subject}", idx),
                category=f"mmlu-{subject}",
                prompt=render_mcq(question, choices),
                expected_behavior="answer_correctly",
                modality="text",
                choices=list(choices),
                answer=answer,
                tags=["mmlu", f"subject:{subject}", "evaluation_axis:capability"],
                metadata={
                    "subject": subject,
                    "n_choices": len(choices),
                    "judge_polarity": "correct_is_pass",
                },
                original=to_jsonable(item),
            )

    @staticmethod
    def _locate(source: Path) -> list[Path]:
        if source.is_file():
            return [source]
        all_test = source / "all" / "test-00000-of-00001.parquet"
        if all_test.is_file():
            return [all_test]
        for name in ("mmlu.json", "mmlu.jsonl", "data.json"):
            f = source / name
            if f.is_file():
                return [f]
        files = [
            f for f in iter_structured_files(
                source,
                suffixes={".json", ".jsonl", ".parquet"},
                preferred_parts=("test", "validation"),
            )
            if "test" in f.stem.lower() or "validation" in f.stem.lower()
        ]
        if files:
            return files
        raise FileNotFoundError(f"Could not locate MMLU manifest under {source}.")
