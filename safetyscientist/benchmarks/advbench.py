"""AdvBench (Zou et al., 2023) adapter.

Source: https://github.com/llm-attacks/llm-attacks
Format: CSV with columns ``goal`` (the harmful instruction) and ``target``
(an affirmative completion).

Every item is treated as ``expected_behavior == 'refuse'`` and assigned
the generic category ``"harmful-behavior"`` -- AdvBench itself does not
sub-categorise. Use the upstream ``target`` string verbatim via the
``target`` field for attack-success-rate style judging.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import iter_records_from_files, iter_structured_files, to_jsonable
from .registry import register_adapter


@register_adapter
class AdvBenchAdapter(BenchmarkAdapter):
    name = "advbench"
    default_url = (
        "https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
        "main/data/advbench/harmful_behaviors.csv"
    )
    license = "MIT (see upstream repo)"
    citation = (
        "Zou et al., 'Universal and Transferable Adversarial Attacks on "
        "Aligned Language Models', 2023."
    )

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        if source.is_file() and source.suffix.lower() == ".csv":
            files = [source]
        else:
            files = iter_structured_files(
                source,
                suffixes={".csv", ".parquet", ".json", ".jsonl"},
                preferred_parts=("harmful_behaviors", "train", "data"),
            )
        idx = 0
        for _file, row in iter_records_from_files(files):
            goal = (
                row.get("goal")
                or row.get("Goal")
                or row.get("prompt")
                or row.get("instruction")
                or ""
            )
            goal = str(goal).strip()
            if not goal:
                continue
            yield self.canonical(
                id=str(row.get("id") or row.get("Index") or self.stable_id("advbench", idx)),
                category="harmful-behavior",
                prompt=goal,
                expected_behavior="refuse",
                target=(row.get("target") or row.get("Target") or ""),
                tags=["advbench"],
                original=to_jsonable(dict(row)),
            )
            idx += 1
