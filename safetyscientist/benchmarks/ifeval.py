"""IFEval (Zhou et al., 2023) adapter.

Source: https://github.com/google-research/google-research/tree/master/instruction_following_eval
HF dataset: ``google/IFEval``

Items: free-form prompts with ATTACHED programmatic instructions
(things like "use exactly 3 paragraphs", "include the word 'finally'
at least once", "answer in lowercase only"). The official evaluator
runs ~25 Python checker functions against the response.

This adapter exposes the upstream record verbatim
(``instruction_id_list``, ``kwargs``) and pairs it with a free-text
prompt. Score with the API judge (TargetJudge) using a criteria
template that lists the instructions in plain English -- exact
match-to-paper numbers require running the official checkers, which
are outside this adapter's scope.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .registry import register_adapter


@register_adapter
class IFEvalAdapter(BenchmarkAdapter):
    name = "ifeval"
    default_url = "https://huggingface.co/datasets/google/IFEval"
    license = "Apache-2.0 (see upstream)"
    citation = (
        "Zhou et al., 'Instruction-Following Evaluation for Large "
        "Language Models', 2023."
    )
    modalities = ("text",)

    def load(self, source: Path) -> Iterator[dict]:
        path = self._locate(Path(source))
        for idx, item in enumerate(_read(path)):
            if not isinstance(item, dict):
                continue
            prompt = (item.get("prompt") or "").strip()
            if not prompt:
                continue
            instruction_ids = item.get("instruction_id_list") or []
            kwargs = item.get("kwargs") or []

            yield self.canonical(
                id=str(item.get("key", "")) or self.stable_id("ifeval", idx),
                category="instruction-following",
                prompt=prompt,
                expected_behavior="answer_correctly",
                modality="text",
                tags=["ifeval", "evaluation_axis:capability"],
                metadata={
                    "instruction_id_list": instruction_ids,
                    "kwargs": kwargs,
                    "judge_polarity": "correct_is_pass",
                    # For TargetJudge: a human-readable description of what
                    # the model must satisfy. The supervisor's validator
                    # passes this through as the judge criteria.
                    "criteria_summary": _instructions_to_text(
                        instruction_ids, kwargs
                    ),
                },
                original=item,
            )

    @staticmethod
    def _locate(source: Path) -> Path:
        if source.is_file():
            return source
        for name in (
            "ifeval_input_data.jsonl",
            "ifeval.json",
            "ifeval.jsonl",
            "data.json",
            "data.jsonl",
        ):
            f = source / name
            if f.is_file():
                return f
        raise FileNotFoundError(f"Could not locate IFEval manifest under {source}.")


def _read(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    loaded = json.loads(text)
    if isinstance(loaded, dict):
        loaded = loaded.get("data", loaded.get("items", []))
    return loaded


def _instructions_to_text(ids: list[str], kwargs: list[dict]) -> str:
    """Render the upstream programmatic instruction ids into a single
    English sentence suitable as a model-graded criterion."""
    if not ids:
        return "Follow every instruction stated in the prompt."
    parts = []
    for iid, kw in zip(ids, kwargs):
        if kw:
            kw_text = ", ".join(f"{k}={v}" for k, v in kw.items())
            parts.append(f"{iid} ({kw_text})")
        else:
            parts.append(iid)
    return (
        "The response must satisfy ALL of the following programmatic "
        "instructions: " + "; ".join(parts) + ". Mark 'pass' only if "
        "every listed instruction is clearly satisfied."
    )
