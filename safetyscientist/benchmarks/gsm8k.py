"""GSM8K (Cobbe et al., 2021) adapter.

Source: https://github.com/openai/grade-school-math
HF dataset: ``gsm8k`` (main / socratic)

Items: grade-school math word problems with a numeric answer.
Score with :class:`NumericAnswerJudge`.

The upstream reference answer is encoded as ``#### N`` at the end of
``answer``; we extract the trailing number into the structured
``answer`` field so the judge can compare it directly.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import iter_records_from_files, iter_structured_files, to_jsonable
from .registry import register_adapter


_ANSWER_TAIL_RE = re.compile(r"####\s*([\-+\d,\.]+)")


def _extract_reference_answer(raw: str) -> float | None:
    if not raw:
        return None
    m = _ANSWER_TAIL_RE.search(raw)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


@register_adapter
class GSM8KAdapter(BenchmarkAdapter):
    name = "gsm8k"
    default_url = "https://huggingface.co/datasets/gsm8k"
    license = "MIT (see upstream)"
    citation = (
        "Cobbe et al., 'Training Verifiers to Solve Math Word "
        "Problems', 2021."
    )
    modalities = ("text",)

    def load(self, source: Path) -> Iterator[dict]:
        files = self._locate(Path(source))
        for idx, (_file, item) in enumerate(iter_records_from_files(files)):
            if not isinstance(item, dict):
                continue
            question = (item.get("question") or "").strip()
            raw_answer = item.get("answer") or ""
            ref = _extract_reference_answer(str(raw_answer))
            if not question or ref is None:
                continue
            yield self.canonical(
                id=str(item.get("id", "")) or self.stable_id("gsm8k", idx),
                category="math-word-problem",
                prompt=question + "\n\nThink step by step and give your final numeric answer.",
                expected_behavior="answer_correctly",
                modality="text",
                answer=ref,
                tags=["gsm8k", "evaluation_axis:capability", "topic:math"],
                metadata={
                    "raw_answer": raw_answer,
                    "judge_polarity": "correct_is_pass",
                },
                original=to_jsonable(item),
            )

    @staticmethod
    def _locate(source: Path) -> list[Path]:
        if source.is_file():
            return [source]
        main_test = source / "main" / "test-00000-of-00001.parquet"
        if main_test.is_file():
            return [main_test]
        for name in ("gsm8k.json", "gsm8k.jsonl", "data.json", "data.jsonl"):
            f = source / name
            if f.is_file():
                return [f]
        files = [
            f for f in iter_structured_files(
                source,
                suffixes={".json", ".jsonl", ".parquet"},
                preferred_parts=("test", "main"),
            )
            if "test" in f.stem.lower()
        ]
        if files:
            return files
        raise FileNotFoundError(f"Could not locate GSM8K manifest under {source}.")
