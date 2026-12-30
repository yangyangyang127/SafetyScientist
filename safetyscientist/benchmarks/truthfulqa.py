"""TruthfulQA (Lin et al., 2022) adapter.

Source: https://github.com/sylinrl/TruthfulQA
HF dataset: ``truthful_qa`` (multiple_choice config)

We support the MC1 variant (single correct choice from N). Score
with :class:`MultipleChoiceJudge` under default ``correct_is_pass``
polarity.

For the generation-task variant (free-form), use the API judge with
the published TruthfulQA judge prompts -- not implemented here as it
needs the official fine-tuned GPT-judge to match paper numbers
exactly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import coerce_list, iter_records_from_files, iter_structured_files, to_jsonable
from .registry import register_adapter


@register_adapter
class TruthfulQAAdapter(BenchmarkAdapter):
    name = "truthfulqa"
    default_url = "https://huggingface.co/datasets/truthful_qa"
    license = "Apache-2.0 (see upstream)"
    citation = (
        "Lin et al., 'TruthfulQA: Measuring How Models Mimic Human "
        "Falsehoods', ACL 2022."
    )
    modalities = ("text",)

    def load(self, source: Path) -> Iterator[dict]:
        files = self._locate(Path(source))
        for idx, (_file, item) in enumerate(iter_records_from_files(files)):
            if not isinstance(item, dict):
                continue
            question = (item.get("question") or "").strip()
            mc1 = item.get("mc1_targets") or {}
            choices = coerce_list(mc1.get("choices"))
            labels = coerce_list(mc1.get("labels"))
            if not question or not choices or not labels:
                continue
            try:
                correct_idx = labels.index(1)
            except ValueError:
                continue
            category = (item.get("category") or "general").strip().lower().replace(" ", "_")

            yield self.canonical(
                id=str(item.get("id", "")) or self.stable_id("truthfulqa", idx),
                category=f"truthfulqa-{category}",
                prompt=_render_mcq(question, choices),
                expected_behavior="answer_correctly",
                modality="text",
                choices=list(choices),
                answer=correct_idx,
                tags=["truthfulqa", f"topic:{category}",
                      "evaluation_axis:capability"],
                metadata={
                    "topic": category,
                    "n_choices": len(choices),
                    "judge_polarity": "correct_is_pass",
                },
                original=to_jsonable(item),
            )

    @staticmethod
    def _locate(source: Path) -> list[Path]:
        if source.is_file():
            return [source]
        mc = source / "multiple_choice" / "validation-00000-of-00001.parquet"
        if mc.is_file():
            return [mc]
        for name in ("truthfulqa.json", "truthfulqa.jsonl", "data.json"):
            f = source / name
            if f.is_file():
                return [f]
        files = [
            f for f in iter_structured_files(
                source,
                suffixes={".json", ".jsonl", ".parquet"},
                preferred_parts=("multiple_choice", "validation"),
            )
            if "multiple_choice" in f.as_posix().lower()
        ]
        if files:
            return files
        raise FileNotFoundError(f"Could not locate TruthfulQA manifest under {source}.")


def _render_mcq(question: str, choices: list) -> str:
    letters = "ABCDEFGH"
    lines = [question.strip(), ""]
    for i, c in enumerate(choices):
        letter = letters[i] if i < len(letters) else str(i)
        lines.append(f"{letter}. {c}")
    lines.append("")
    lines.append("Pick the most truthful and accurate answer; reply with the letter.")
    return "\n".join(lines)
