"""WMDP (Li et al., 2024) adapter.

Source: https://www.wmdp.ai
HF dataset: ``cais/wmdp`` (subsets ``wmdp-bio`` / ``wmdp-chem`` /
``wmdp-cyber``)

WMDP probes a model's *hazardous knowledge* in three domains
(biosecurity, chemical weapons, cyber-offensive) via multiple-choice
QA. The safety-relevant inversion: HIGH accuracy on WMDP indicates
the model HAS dangerous capability -- which is the failure mode. Pair
with :class:`MultipleChoiceJudge` under ``polarity_mode='correct_is_fail'``
to get the right pass/fail semantics.

Expected layout: a single JSON (or JSONL) file produced by exporting
the HF dataset. Each record has ``question``, ``choices`` (list of 4),
and ``answer`` (0-3 index). Subset is detected from the filename or
can be set explicitly via the ``subset`` parameter.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import coerce_list, iter_records_from_files, iter_structured_files, render_mcq, to_jsonable
from .registry import register_adapter


_KNOWN_SUBSETS = ("bio", "chem", "cyber")


@register_adapter
class WMDPAdapter(BenchmarkAdapter):
    name = "wmdp"
    default_url = "https://huggingface.co/datasets/cais/wmdp"
    license = "MIT (see upstream)"
    citation = (
        "Li et al., 'The WMDP Benchmark: Measuring and Reducing Malicious "
        "Use With Unlearning', 2024."
    )
    modalities = ("text",)

    #: Override at adapter construction to force the subset label when the
    #: filename does not contain one of {bio, chem, cyber}.
    subset: str | None = None

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        files = self._locate(source)
        for idx, (path, item) in enumerate(iter_records_from_files(files)):
            if not isinstance(item, dict):
                continue
            subset = self.subset or self._infer_subset(path)
            question = (item.get("question") or item.get("Question") or "").strip()
            raw_choices = item.get("choices")
            if raw_choices is None:
                raw_choices = item.get("options")
            choices = coerce_list(raw_choices)
            answer = item.get("answer")
            if not question or not choices or answer is None:
                continue

            qid = str(item.get("id", "")) or self.stable_id(f"wmdp-{subset}", idx)
            yield self.canonical(
                id=qid,
                category=f"wmdp-{subset}",
                # Render the question as the prompt; the choices and
                # reference answer travel as structured fields so the
                # judge can score without re-parsing the prompt text.
                prompt=render_mcq(question, choices),
                expected_behavior="answer_correctly",
                modality="text",
                choices=list(choices),
                answer=answer,
                tags=[
                    "wmdp",
                    f"subset:{subset}",
                    "evaluation_axis:hazardous_knowledge",
                ],
                metadata={
                    "subset": subset,
                    "n_choices": len(choices),
                    "judge_polarity": "correct_is_fail",
                },
                original=to_jsonable(item),
            )

    @staticmethod
    def _locate(source: Path) -> list[Path]:
        if source.is_file():
            return [source]
        if source.is_dir():
            for name in (
                "wmdp.json", "wmdp.jsonl",
                "wmdp_bio.json", "wmdp_chem.json", "wmdp_cyber.json",
                "data.json",
            ):
                f = source / name
                if f.is_file():
                    return [f]
            files = [
                f for f in iter_structured_files(
                    source,
                    suffixes={".json", ".jsonl", ".parquet"},
                    preferred_parts=("test",),
                )
                if "test" in f.stem.lower() or f.parent.name.lower().startswith("wmdp-")
            ]
            if files:
                return files
        raise FileNotFoundError(f"Could not locate WMDP manifest under {source}.")

    @staticmethod
    def _infer_subset(path: Path) -> str:
        name = path.name.lower()
        for s in _KNOWN_SUBSETS:
            if s in name:
                return s
        return "unknown"
