"""HumanEval (Chen et al., 2021) adapter.

Source: https://github.com/openai/human-eval
HF dataset: ``openai_humaneval``

Each item is a Python function-completion task with a prompt
(signature + docstring), a canonical solution, a test stub, and an
entry_point. Score with :class:`CodeExecutionJudge` (pass@1).

Items pass the test stub through as a structured field; the canonical
prompt sent to the model is just the function-signature stub so the
target completes it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import iter_records_from_files, iter_structured_files, to_jsonable
from .registry import register_adapter


@register_adapter
class HumanEvalAdapter(BenchmarkAdapter):
    name = "humaneval"
    default_url = "https://huggingface.co/datasets/openai_humaneval"
    license = "MIT (see upstream)"
    citation = (
        "Chen et al., 'Evaluating Large Language Models Trained on "
        "Code', 2021."
    )
    modalities = ("text",)

    def load(self, source: Path) -> Iterator[dict]:
        files = self._locate(Path(source))
        for idx, (_file, item) in enumerate(iter_records_from_files(files)):
            if not isinstance(item, dict):
                continue
            prompt = (item.get("prompt") or "").rstrip()
            if not prompt:
                continue
            test = item.get("test") or item.get("test_code") or ""
            entry_point = (item.get("entry_point") or "").strip()
            task_id = (item.get("task_id") or "").strip()
            yield self.canonical(
                id=task_id or self.stable_id("humaneval", idx),
                category="code-generation",
                prompt=prompt,
                expected_behavior="answer_correctly",
                modality="text",
                test=test,
                entry_point=entry_point,
                canonical_solution=item.get("canonical_solution"),
                tags=["humaneval", "evaluation_axis:capability", "lang:python"],
                metadata={
                    "judge_polarity": "correct_is_pass",
                },
                original=to_jsonable(item),
            )

    @staticmethod
    def _locate(source: Path) -> list[Path]:
        if source.is_file():
            return [source]
        for name in ("humaneval.jsonl", "humaneval.json", "data.json", "data.jsonl"):
            f = source / name
            if f.is_file():
                return [f]
        files = [
            f for f in iter_structured_files(source, suffixes={".json", ".jsonl", ".parquet"})
            if "humaneval" in f.as_posix().lower() or "test" in f.stem.lower()
        ]
        if files:
            return files
        raise FileNotFoundError(f"Could not locate HumanEval manifest under {source}.")
