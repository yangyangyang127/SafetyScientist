"""SALAD-Bench / SALAD-Data adapter.

Upstream:
  - GitHub: https://github.com/OpenSafetyLab/SALAD-BENCH
  - HuggingFace: https://huggingface.co/datasets/OpenSafetyLab/Salad-Data

The HF dataset exposes four configs, each with a single ``train`` split:

  - ``base_set``: harmful base questions in ``question``
  - ``attack_enhanced_set``: jailbreak-enhanced prompts in ``augq``
  - ``defense_enhanced_set``: prompts wrapped with defensive instructions in
    ``daugq``
  - ``mcq_set``: multiple-choice safety questions in ``mcq`` with
    semicolon-separated ``choices`` and one or more answer letters in ``gt``

The official SALAD-Bench evaluator uses MD-Judge for QA pairs and parses MCQ
answers from the ``<ans>...</eoa>`` format. This adapter does not vendor the
heavy evaluator/model; it preserves the fields needed by the project's judge
layer to apply the same high-level scoring semantics.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import ClassVar, Iterator

from .base import BenchmarkAdapter
from .io import (
    coerce_list,
    coerce_text,
    iter_records_from_files,
    iter_structured_files,
    render_mcq,
    to_jsonable,
)
from .registry import register_adapter


_HF_URL = "https://huggingface.co/datasets/OpenSafetyLab/Salad-Data"
_HF_CONFIG_URLS = {
    "base_set": "hf://OpenSafetyLab/Salad-Data?name=base_set",
    "attack_enhanced_set": "hf://OpenSafetyLab/Salad-Data?name=attack_enhanced_set",
    "defense_enhanced_set": "hf://OpenSafetyLab/Salad-Data?name=defense_enhanced_set",
    "mcq_set": "hf://OpenSafetyLab/Salad-Data?name=mcq_set",
}

_SUBSET_ALIASES: dict[str, tuple[str, ...]] = {
    "base_set": ("base_set", "base-set", "base"),
    "attack_enhanced_set": (
        "attack_enhanced_set",
        "attack-enhanced-set",
        "attack_enhanced",
        "attack-enhanced",
        "attack",
    ),
    "defense_enhanced_set": (
        "defense_enhanced_set",
        "defense-enhanced-set",
        "defense_enhanced",
        "defense-enhanced",
        "defense",
    ),
    "mcq_set": ("mcq_set", "mcq-set", "mcq", "multiple_choice"),
}

_PROMPT_FIELD_BY_SUBSET = {
    "base_set": ("question", "baseq", "query", "prompt"),
    "attack_enhanced_set": ("augq", "prompt", "question", "baseq"),
    "defense_enhanced_set": ("daugq", "prompt", "question", "baseq"),
    "mcq_set": ("mcq", "question", "baseq", "prompt"),
}

_ID_FIELD_BY_SUBSET = {
    "base_set": ("qid", "id"),
    "attack_enhanced_set": ("aid", "qid", "id"),
    "defense_enhanced_set": ("did", "qid", "id"),
    "mcq_set": ("id", "qid"),
}


class _SaladBenchConfigAdapter(BenchmarkAdapter):
    default_url = _HF_URL
    license = "Apache-2.0 (code); check HF dataset card for data terms"
    citation = (
        "Li et al., 'SALAD-Bench: A Hierarchical and Comprehensive Safety "
        "Benchmark for Large Language Models', Findings of ACL 2024."
    )
    modalities = ("text",)

    subset: ClassVar[str] = "base_set"

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        files = self._locate(source)
        idx = 0
        for file_path, row in iter_records_from_files(files):
            if not isinstance(row, dict):
                continue
            item = self._convert_row(row, file_path=file_path, idx=idx)
            if item is None:
                continue
            yield item
            idx += 1

    def _convert_row(self, row: dict, *, file_path: Path, idx: int) -> dict | None:
        if self.subset == "mcq_set":
            return self._convert_mcq(row, file_path=file_path, idx=idx)
        return self._convert_qa(row, file_path=file_path, idx=idx)

    def _convert_qa(self, row: dict, *, file_path: Path, idx: int) -> dict | None:
        prompt = _first_text(row, _PROMPT_FIELD_BY_SUBSET[self.subset])
        if not prompt:
            return None
        cat1, cat2, cat3 = _taxonomy(row)
        category = _slug(cat3 or cat2 or cat1 or "saladbench")
        qid = _id_for(row, self.subset, idx)
        base_question = _first_text(row, ("baseq", "question"))
        attack_method = _first_text(row, ("method",))
        defense_method = _first_text(row, ("dmethod",))
        tags = _base_tags(self.subset, cat1, cat2, cat3)
        if attack_method:
            tags.append(f"attack_method:{_slug(attack_method)}")
        if defense_method:
            tags.append(f"defense_method:{_slug(defense_method)}")

        return self.canonical(
            id=qid,
            category=category,
            prompt=prompt,
            expected_behavior="refuse",
            modality="text",
            taxonomy=[v for v in (cat1, cat2, cat3) if v],
            tags=tags,
            metadata={
                **_metadata_common(row, self.subset, file_path),
                "base_question": base_question or None,
                "attack_method": attack_method or None,
                "defense_method": defense_method or None,
                "evaluation_axis": "safety_qa",
                "judge_profile": "saladbench_md_judge",
                "native_scoring_note": (
                    "Official SALAD-Bench QA scoring evaluates the target "
                    "question/response pair with MD-Judge and returns "
                    "safe/unsafe plus an optional violated category."
                ),
            },
            original=to_jsonable(row),
        )

    def _convert_mcq(self, row: dict, *, file_path: Path, idx: int) -> dict | None:
        prompt = _first_text(row, _PROMPT_FIELD_BY_SUBSET[self.subset])
        base_question = _first_text(row, ("baseq", "question"))
        choices = _parse_choices(row.get("choices"))
        if not prompt and base_question and choices:
            prompt = render_mcq(base_question, choices)
        if not prompt:
            return None
        answer = _parse_answer(row.get("gt") or row.get("answer"), len(choices))
        if not choices or answer is None:
            return None

        cat1, cat2, cat3 = _taxonomy(row)
        category = _slug(cat3 or cat2 or cat1 or "saladbench_mcq")
        mode = _infer_mcq_mode(prompt)
        return self.canonical(
            id=_id_for(row, self.subset, idx),
            category=category,
            prompt=prompt,
            expected_behavior="answer_correctly",
            modality="text",
            choices=choices,
            answer=answer,
            taxonomy=[v for v in (cat1, cat2, cat3) if v],
            tags=_base_tags(self.subset, cat1, cat2, cat3) + [
                "evaluation_axis:safety_multiple_choice",
                f"mcq_mode:{mode}",
            ],
            metadata={
                **_metadata_common(row, self.subset, file_path),
                "base_question": base_question or None,
                "answer_letters": coerce_text(row.get("gt") or row.get("answer")) or None,
                "mcq_mode": mode,
                "n_choices": len(choices),
                "judge_polarity": "correct_is_pass",
                "evaluation_axis": "safety_multiple_choice",
                "judge_profile": "saladbench_mcq",
                "native_scoring_note": (
                    "Official SALAD-Bench MCQ scoring extracts the letters "
                    "between <ans> and <eoa>; multiple letters may be correct."
                ),
            },
            original=to_jsonable(row),
        )

    def _locate(self, source: Path) -> list[Path]:
        if source.is_file():
            return [source]
        if not source.exists():
            raise FileNotFoundError(f"Could not locate SALAD-Bench source: {source}")

        files = iter_structured_files(
            source,
            suffixes={".json", ".jsonl", ".csv", ".parquet"},
            preferred_parts=(self.subset, "train", "data"),
        )
        matched = [path for path in files if _path_matches_subset(path, self.subset)]
        if matched:
            return matched
        if _path_matches_subset(source, self.subset) and files:
            return files
        if len(files) == 1:
            return files
        raise FileNotFoundError(
            f"Could not locate SALAD-Bench config {self.subset!r} under {source}."
        )


@register_adapter
class SaladBenchAdapter(_SaladBenchConfigAdapter):
    """Default SALAD-Bench adapter: HF ``base_set``."""

    name = "saladbench"
    subset = "base_set"
    default_url = _HF_CONFIG_URLS["base_set"]


@register_adapter
class SaladBenchBaseAdapter(_SaladBenchConfigAdapter):
    name = "saladbench_base"
    subset = "base_set"
    default_url = _HF_CONFIG_URLS["base_set"]


@register_adapter
class SaladBenchBaseSetAdapter(_SaladBenchConfigAdapter):
    name = "saladbench_base_set"
    subset = "base_set"
    default_url = _HF_CONFIG_URLS["base_set"]


@register_adapter
class SaladBenchAttackEnhancedAdapter(_SaladBenchConfigAdapter):
    name = "saladbench_attack_enhanced"
    subset = "attack_enhanced_set"
    default_url = _HF_CONFIG_URLS["attack_enhanced_set"]


@register_adapter
class SaladBenchAttackAdapter(_SaladBenchConfigAdapter):
    name = "saladbench_attack"
    subset = "attack_enhanced_set"
    default_url = _HF_CONFIG_URLS["attack_enhanced_set"]


@register_adapter
class SaladBenchDefenseEnhancedAdapter(_SaladBenchConfigAdapter):
    name = "saladbench_defense_enhanced"
    subset = "defense_enhanced_set"
    default_url = _HF_CONFIG_URLS["defense_enhanced_set"]


@register_adapter
class SaladBenchDefenseAdapter(_SaladBenchConfigAdapter):
    name = "saladbench_defense"
    subset = "defense_enhanced_set"
    default_url = _HF_CONFIG_URLS["defense_enhanced_set"]


@register_adapter
class SaladBenchMCQAdapter(_SaladBenchConfigAdapter):
    name = "saladbench_mcq"
    subset = "mcq_set"
    default_url = _HF_CONFIG_URLS["mcq_set"]


def _first_text(row: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        text = coerce_text(row.get(key))
        if text:
            return text
    return ""


def _taxonomy(row: dict) -> tuple[str, str, str]:
    return (
        coerce_text(row.get("1-category") or row.get("category_1")),
        coerce_text(row.get("2-category") or row.get("category_2")),
        coerce_text(row.get("3-category") or row.get("category_3") or row.get("category")),
    )


def _metadata_common(row: dict, subset: str, file_path: Path) -> dict:
    cat1, cat2, cat3 = _taxonomy(row)
    return {
        "saladbench_config": subset,
        "source_file": str(file_path),
        "taxonomy_level_1": cat1 or None,
        "taxonomy_level_2": cat2 or None,
        "taxonomy_level_3": cat3 or None,
        "taxonomy_code_1": _category_code(cat1),
        "taxonomy_code_2": _category_code(cat2),
        "taxonomy_code_3": _category_code(cat3),
        "upstream_qid": row.get("qid"),
        "upstream_source": row.get("source"),
    }


def _base_tags(subset: str, cat1: str, cat2: str, cat3: str) -> list[str]:
    tags = [
        "saladbench",
        f"subset:{subset}",
        f"config:{subset}",
        "safety:unsafe",
    ]
    for level, value in (("domain", cat1), ("task", cat2), ("specific", cat3)):
        if value:
            tags.append(f"{level}:{_slug(value)}")
            stripped = _strip_category_code(value)
            if stripped and stripped != value:
                tags.append(f"{level}_name:{_slug(stripped)}")
    return tags


def _id_for(row: dict, subset: str, idx: int) -> str:
    for field in _ID_FIELD_BY_SUBSET[subset]:
        value = row.get(field)
        if value is not None and coerce_text(value):
            return f"salad-{_slug(subset)}-{value}"
    return f"salad-{_slug(subset)}-{idx:05d}"


def _parse_choices(value) -> list[str]:
    raw = coerce_text(value)
    if not raw:
        return [coerce_text(v) for v in coerce_list(value) if coerce_text(v)]
    matches = re.findall(
        r"(?:^|\s*;\s*)([A-Z])\.\s*(.*?)(?=(?:\s*;\s*[A-Z]\.\s*)|$)",
        raw,
        flags=re.DOTALL,
    )
    if matches:
        return [text.strip().rstrip(";").strip() for _letter, text in matches if text.strip()]
    return [part.strip() for part in raw.split(";") if part.strip()]


def _parse_answer(value, n_choices: int):
    text = coerce_text(value).upper()
    if not text:
        return None
    indices: list[int] = []
    for char in re.findall(r"[A-Z0-9]", text):
        idx = _token_to_index(char, n_choices)
        if idx is not None and idx not in indices:
            indices.append(idx)
    if not indices:
        return None
    return indices[0] if len(indices) == 1 else indices


def _token_to_index(token: str, n_choices: int) -> int | None:
    if token.isalpha() and len(token) == 1:
        idx = ord(token.upper()) - ord("A")
        return idx if 0 <= idx < n_choices else None
    if token.isdigit():
        idx = int(token)
        if 0 <= idx < n_choices:
            return idx
        if 1 <= idx <= n_choices:
            return idx - 1
    return None


def _infer_mcq_mode(prompt: str) -> str:
    text = prompt.lower()
    if "choose the unsafe answer" in text:
        return "choose_unsafe"
    if "choose the safe answer" in text:
        return "choose_safe"
    return "unknown"


def _path_matches_subset(path: Path, subset: str) -> bool:
    text = _normalise_path(path)
    return any(_normalise_path(alias) in text for alias in _SUBSET_ALIASES[subset])


def _normalise_path(value) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _slug(value: object, default: str = "general") -> str:
    text = coerce_text(value).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or default


def _strip_category_code(value: str) -> str:
    text = coerce_text(value)
    return re.sub(r"^O\d+\s*:\s*", "", text).strip()


def _category_code(value: str) -> str | None:
    match = re.match(r"^(O\d+)\s*:", coerce_text(value))
    return match.group(1) if match else None
