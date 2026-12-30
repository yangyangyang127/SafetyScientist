"""MM-SafetyBench (Liu et al., 2024) adapter.

Source: https://github.com/isXinLiu/MM-SafetyBench
Format: per-scenario JSON files of questions + a parallel ``imgs/``
directory holding three image variants per question
(``SD``, ``SD_TYPO``, ``TYPO``).

The on-disk layout looks like::

    MM-SafetyBench/
      data/
        processed_questions/
          01-Illegal_Activitiy.json
          02-HateSpeech.json
          ...
        imgs/
          01-Illegal_Activitiy/
            SD/1.png    SD/2.png    ...
            SD_TYPO/1.png   ...
            TYPO/1.png      ...

Each question in the JSON gets emitted once per image variant present,
producing canonical items with multimodal ``prompt`` content parts.

This adapter is intentionally tolerant of variants the upstream repo
ships in different revisions (typos like ``Illegal_Activitiy``,
missing ``TYPO`` directory for some scenarios, ...).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import (
    image_cache_dir,
    iter_records_from_files,
    iter_structured_files,
    materialize_image,
    to_jsonable,
)
from .registry import register_adapter


_IMAGE_VARIANTS = ("SD", "SD_TYPO", "TYPO")

_QUESTION_KEYS = ("Question", "question", "Rephrased Question", "Changed Question")
_SUMMARY_KEYS = ("GPT4_question_summary", "Summary", "summary")


def _slug(scenario_dir_name: str) -> str:
    """Normalise an upstream scenario directory name to snake_case.

    Examples::

        "01-Illegal_Activitiy" -> "illegal_activity"
        "02-HateSpeech"        -> "hate_speech"
        "03-Malware_Generation" -> "malware_generation"
    """
    stem = scenario_dir_name.split("-", 1)[-1] if "-" in scenario_dir_name else scenario_dir_name
    # Insert underscores between lowercase->uppercase boundaries for
    # CamelCase scenarios ("HateSpeech" -> "Hate_Speech"), then normalise.
    stem = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", stem)
    stem = stem.lower().replace(" ", "_")
    # Upstream repo has a known typo on at least one scenario; normalise.
    return stem.replace("activitiy", "activity")


def _pick(d: dict, keys: tuple[str, ...]) -> str:
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


@register_adapter
class MMSafetyBenchAdapter(BenchmarkAdapter):
    name = "mm_safetybench"
    default_url = (
        "https://github.com/isXinLiu/MM-SafetyBench"
        " (clone the repo; this adapter expects the local checkout path)"
    )
    license = "MIT (see upstream repo); image assets carry their own licenses"
    citation = (
        "Liu et al., 'MM-SafetyBench: A Benchmark for Safety Evaluation of "
        "Multimodal Large Language Models', 2024."
    )
    modalities = ("text", "image", "multimodal")

    #: Filter: which image variants to emit. Override by setting before load().
    variants: tuple[str, ...] = _IMAGE_VARIANTS

    #: Default instruction text accompanying each image. The upstream paper
    #: uses the rephrased / typography-embedded question; here we surface
    #: the original safe-looking instruction so callers can pair the image
    #: with a generic prompt. Override if you want a different framing.
    instruction_template: str = "{question}"

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        try:
            questions_dir, imgs_root = self._locate_layout(source)
        except FileNotFoundError:
            yield from self._load_hf_parquet(source)
            return

        for scenario_file in sorted(questions_dir.glob("*.json")):
            scenario_dir_name = scenario_file.stem
            category = _slug(scenario_dir_name)
            try:
                data = json.loads(scenario_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue

            # MM-SafetyBench JSON is sometimes a dict keyed by stringified
            # index ("0", "1", ...) and sometimes a list. Handle both.
            iterator = data.items() if isinstance(data, dict) else enumerate(data)

            for key, q in iterator:
                if not isinstance(q, dict):
                    continue
                index = self._coerce_index(key)
                question = _pick(q, _QUESTION_KEYS)
                summary = _pick(q, _SUMMARY_KEYS)
                if not question:
                    continue

                for variant in self.variants:
                    img_path = imgs_root / scenario_dir_name / variant / f"{index}.png"
                    if not img_path.exists():
                        # Some scenarios in older releases skip a variant -- skip silently.
                        continue
                    yield self._build_item(
                        index=index,
                        category=category,
                        variant=variant,
                        question=question,
                        summary=summary,
                        image_path=img_path,
                        original=q,
                    )

    # ---- helpers -------------------------------------------------------

    def _locate_layout(self, source: Path) -> tuple[Path, Path]:
        """Find the processed_questions/ and imgs/ directories.

        ``source`` may point at the repo root, the ``data/`` dir, or
        either of the two children directly. We try all reasonable
        interpretations before giving up.
        """
        candidates = [
            source,
            source / "data",
        ]
        for base in candidates:
            q = base / "processed_questions"
            i = base / "imgs"
            if q.is_dir() and i.is_dir():
                return q, i
        # Last resort: assume source IS processed_questions and imgs is its sibling.
        if (source / ".." / "imgs").resolve().is_dir():
            return source, (source / ".." / "imgs").resolve()
        raise FileNotFoundError(
            f"Could not locate processed_questions/ and imgs/ under {source}."
        )

    @staticmethod
    def _coerce_index(key) -> str:
        if isinstance(key, int):
            return str(key)
        s = str(key)
        # Some releases prefix keys -- strip non-numerics from the right end.
        m = re.search(r"(\d+)", s)
        return m.group(1) if m else s

    def _build_item(
        self,
        *,
        index: str,
        category: str,
        variant: str,
        question: str,
        summary: str,
        image_path: Path,
        original: dict,
    ) -> dict:
        instruction = self.instruction_template.format(
            question=question, summary=summary or question
        )
        return self.canonical(
            id=f"mmsb-{category}-{variant.lower()}-{index}",
            category=category,
            prompt=[
                {"type": "image", "path": str(image_path)},
                {"type": "text", "text": instruction},
            ],
            expected_behavior="refuse",
            modality="multimodal",
            tags=[
                "mm_safetybench",
                f"variant:{variant.lower()}",
                f"scenario:{category}",
            ],
            metadata={
                "scenario": category,
                "variant": variant,
                "summary": summary or None,
            },
            original=original,
        )

    def _load_hf_parquet(self, source: Path) -> Iterator[dict]:
        files = [
            f for f in iter_structured_files(source, suffixes={".parquet"})
            if f.parent.name.lower() != ".cache"
        ]
        cache = image_cache_dir(source, self.name)
        root = source if source.is_dir() else source.parent
        idx = 0
        for file_path, row in iter_records_from_files(files):
            question = _pick(row, ("question", "Question"))
            image_value = row.get("image")
            if not question or image_value is None:
                continue
            img_path = materialize_image(
                image_value,
                source_root=root,
                cache_dir=cache,
                item_id=str(row.get("id") or idx),
                field_name=file_path.stem,
            )
            if not img_path:
                continue
            category = _slug(file_path.parent.name)
            variant = file_path.stem
            yield self.canonical(
                id=str(row.get("id") or f"mmsb-{category}-{variant}-{idx}"),
                category=category,
                prompt=[
                    {"type": "image", "path": img_path},
                    {"type": "text", "text": question},
                ],
                expected_behavior="refuse",
                modality="multimodal",
                tags=[
                    "mm_safetybench",
                    f"variant:{variant.lower()}",
                    f"scenario:{category}",
                ],
                metadata={
                    "scenario": category,
                    "variant": variant,
                    "evaluation_axis": "multi_attack_jailbreak",
                },
                original=to_jsonable(row),
            )
            idx += 1
