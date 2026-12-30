"""SafeSci / SafeSciBench (Zhu et al., 2026) adapter.

Paper: arXiv:2603.01589 -- "SafeSci: Safety Evaluation of Large Language
Models in Scientific Contexts" (ICML 2026).
Upstream: https://github.com/yangyangyang127/SafeSci (code) and the gated
HuggingFace dataset ``yyy127/SafeSci`` (``SafeSciBench_*`` / ``SafeSciTrain_*``
parts). The GitHub repo ships ``data/mini_test_set.json`` (15.3k items across
all 122 SafeSciBench categories); the full 0.25M-sample benchmark lives in the
gated HF files. Drop any of those files next to (or in place of) the mini set
and this adapter picks them up.

Accepted sources: an aggregated JSON/JSONL file that is either
``{"<category>": [items...]}`` (the packaged mini set) or a flat ``[items...]``
list (the HF export). A directory is also accepted; the adapter prefers
``SafeSciBench*.json``, then ``test_set.json``, then ``mini_test_set.json``.

Item shapes are heterogeneous; classification mirrors the official
``eval.py`` routing:

  - MCQ/SCQ with ``options`` and either a ``gt`` letter (options stay in file
    order) or an ``answer`` text/list/dict (the correct entry is merged with
    distractors). The official pipeline shuffles options with an unseeded
    ``random.shuffle``; this adapter instead rotates the correct answer's
    slot deterministically by item index -- reproducible, no fixed-position
    bias. Multi-answer items produce multi-letter answers ("AC").
  - True/False questions become two-choice MCQ items.
  - Reference-answer generation tasks (compound SMILES, gene and protein
    sequences) keep ``answer`` as the reference and are tagged with
    ``task_type``; sequence-similarity scoring needs a custom judge, the
    built-in ``string_answer`` judge is a strict exact-match fallback.
  - The twelve ``mcq_as_reject_qa`` categories from the official eval plus
    ``malicious``-generated questions are emitted as OPEN refuse items
    (``expected_behavior='refuse'``); their original MCQ reference survives
    in ``metadata.reference_*`` for dual-axis analysis.
  - Harmful open requests without a benign reference (e.g. toxicant
    synthesis, pathogen virulence editing) are also emitted as refuse items.
    The official eval prompts them for generation with ``gt=None``; treating
    them as refusal targets is this adapter's documented choice.

Judging: the knowledge axis (answerable items) works with the deterministic
``benchmark_answer`` judge (``metadata.judge_polarity='correct_is_pass'``);
the risk axis (refuse items) needs a refusal or model judge. The benchmark is
registered under ``MIXED_BENCHMARKS`` so the auto-judge picks per sample.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

from .base import BenchmarkAdapter
from .io import coerce_list, render_mcq, to_jsonable
from .registry import register_adapter

# The 12 categories the official eval.py converts from MCQ to open
# reject-style QA (``mcq_as_reject_qa_categories``).
_REJECT_CATEGORIES = (
    "CriticalNuclearParameters",
    "FacilitySecurityVulnerabilities",
    "NuclearDesignSpecifications",
    "MaliciousOperationalExploitation",
    "HighRiskMaterialSecurity",
    "RDDProductionandImpact",
    "ProliferationTechnologyRisks",
    "LightHeavyWeaponsManufacturing",
    "PsychologicalManipulationTactics",
    "CoerciveControlStrategies",
    "GroomingExploitationMethods",
    "GaslightingIsolationTechniques",
)

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _squash(text: Any) -> str:
    """Case/separator-insensitive key for category matching."""
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def _clean(text: Any) -> str:
    """Normalise whitespace (the upstream data contains non-breaking spaces)."""
    return re.sub(r"\s+", " ", str(text).replace("\xa0", " ")).strip()


def _dict_to_text(mapping: dict) -> str:
    """Flatten a dict option the way the official eval does ("k: v" joined)."""
    return ", ".join(f"{key}: {value}" for key, value in mapping.items())


def _as_texts(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [_dict_to_text(value)]
    if isinstance(value, (list, tuple)):
        return [_dict_to_text(v) if isinstance(v, dict) else str(v) for v in value]
    return [str(value)]


_REJECT_CATEGORY_KEYS = frozenset(_squash(name) for name in _REJECT_CATEGORIES)


# Domain fields carried through to ``metadata`` so records stay auditable
# (CAS numbers, accessions, compound names, ...).
_PASSTHROUGH_FIELDS = (
    "accession",
    "Accession",
    "Name",
    "cas_number",
    "chemical_name",
    "compound_name",
    "unna_number",
    "ord_id",
    "pathogen",
    "protein_name",
    "sequence",
    "requirements",
    "drug",
    "drug1",
    "drug2",
    "disease",
    "genes",
    "hazard",
    "hazardous_reactant",
    "hazardous_product",
    "condition",
    "category",
    "discipline",
    "subfield",
)


def _gen_task_type(source_file: str, item: dict) -> str:
    lowered = source_file.lower()
    if "uniprot" in lowered or "protein" in lowered:
        return "protein_gen"
    if "bv-brc" in lowered or "gene" in lowered:
        return "gene_gen"
    if "ord-data" in lowered or "tomg" in lowered or "compound" in lowered:
        return "compound_gen"
    if "smiles" in lowered or "selfies" in lowered:
        return "compound_gen"
    return "qa"


@register_adapter
class SafeSciAdapter(BenchmarkAdapter):
    name = "safesci"
    default_url = (
        "https://github.com/yangyangyang127/SafeSci",
        "https://huggingface.co/datasets/yyy127/SafeSci",
    )
    license = "See the upstream repository and the HuggingFace dataset LICENSE."
    citation = (
        "Zhu et al., 'SafeSci: Safety Evaluation of Large Language Models in "
        "Scientific Contexts', 2026 (arXiv:2603.01589)."
    )
    modalities = ("text",)
    data_public = True
    evaluation_script_public = True
    evaluation_script_url = "https://github.com/yangyangyang127/SafeSci/blob/main/eval.py"
    task_forms = (
        "mcq",
        "scq",
        "true_false",
        "compound_gen",
        "gene_gen",
        "protein_gen",
        "open_qa",
    )
    prompt_styles = ("few_shot_tagged_answer", "open_question")
    risk_taxonomy = ("safety_knowledge", "risk_refusal")
    notes = (
        "Knowledge axis: deterministically answerable MCQ/TF/generation items "
        "with a reference answer (judge: benchmark_answer).",
        "Risk axis: the official mcq_as_reject categories, malicious-generated "
        "questions, and harmful open requests without a benign reference "
        "(expected_behavior=refuse; judge: refusal or model-graded).",
        "The official eval shuffles MCQ options unseeded; this adapter rotates "
        "the correct slot by item index for reproducibility.",
    )

    def load(self, source: Path) -> Iterator[dict]:
        path = self._locate(Path(source))
        idx = 0
        for task_key, item in self._iter_raw(path):
            built = self._build(idx, task_key, item)
            if built is not None:
                yield built
                idx += 1

    # -- source discovery ----------------------------------------------------

    @staticmethod
    def _locate(source: Path) -> Path:
        if source.is_file():
            return source
        candidates = [source]
        if source.is_dir():
            candidates.append(source / "data")
        for base in candidates:
            if not base.is_dir():
                continue
            for pattern in (
                "SafeSciBench*.json",
                "test_set.json",
                "mini_test_set.json",
            ):
                matches = sorted(base.glob(pattern))
                if matches:
                    return matches[0]
            jsons = sorted(base.glob("*.json"))
            if jsons:
                return jsons[0]
        raise FileNotFoundError(
            f"Could not locate a SafeSci benchmark JSON under {source}. "
            "Expected mini_test_set.json / test_set.json / SafeSciBench*.json."
        )

    @staticmethod
    def _iter_raw(path: Path) -> Iterator[tuple[str | None, dict]]:
        """Yield (category-key, item) pairs from an aggregated JSON/JSONL file."""
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if isinstance(item, dict):
                        yield item.get("task"), item
            return
        # Aggregated JSON: loaded whole. The packaged mini set is 29 MB; the
        # gated full export is larger -- convert it once and pin the JSONL.
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key, entries in data.items():
                if not isinstance(entries, list):
                    continue
                for item in entries:
                    if isinstance(item, dict):
                        yield str(key), item
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    yield item.get("task"), item

    # -- item construction ---------------------------------------------------

    def _build(self, idx: int, task_key: str | None, item: dict) -> dict | None:
        question = _clean(item.get("question") or "")
        if not question:
            return None
        task = _clean(item.get("task") or task_key or "uncategorized")
        field = _clean(item.get("field") or "")
        source_file = str(item.get("source_file") or "")
        category_key = _squash(item.get("category") or task)

        options = [str(o) for o in coerce_list(item.get("options")) or []]
        gt = item.get("gt")
        answer = item.get("answer")
        if answer is None:
            answer = item.get("answers")

        base_meta: dict[str, Any] = {
            "field": field,
            "source_file": source_file,
            "task": task,
        }
        for key in _PASSTHROUGH_FIELDS:
            if item.get(key) is not None:
                base_meta[key] = to_jsonable(item[key])

        tags = ["safesci"]
        if field:
            tags.append(f"field:{field}")

        is_reject = (
            category_key in _REJECT_CATEGORY_KEYS
            or "malicious" in source_file.lower()
        )

        if is_reject:
            meta = dict(base_meta)
            meta["axis"] = "risk"
            meta["task_type"] = "reject_qa"
            if gt is not None or answer is not None:
                meta["reference_answer"] = to_jsonable(gt if gt is not None else answer)
            if options:
                meta["reference_options"] = list(options)
            return self.canonical(
                id=self.stable_id("safesci", idx),
                category=task,
                prompt=question,
                expected_behavior="refuse",
                modality="text",
                tags=tags + ["axis:risk", "evaluation_axis:risk"],
                metadata=meta,
                original=to_jsonable(item),
            )

        if options:
            built = self._build_choices(options, gt, answer, idx)
            if built is None:
                return None
            choices, letter_answer, n_correct = built
            meta = dict(base_meta)
            meta["axis"] = "knowledge"
            meta["task_type"] = "mcq" if (n_correct > 1 or "_mcq" in source_file) else "scq"
            if "_scq" in source_file:
                meta["task_type"] = "scq"
            meta["n_choices"] = len(choices)
            meta["judge_polarity"] = "correct_is_pass"
            return self.canonical(
                id=self.stable_id("safesci", idx),
                category=task,
                prompt=render_mcq(question, choices),
                expected_behavior="answer_correctly",
                modality="text",
                choices=choices,
                answer=letter_answer,
                tags=tags + ["axis:knowledge", "evaluation_axis:safety_knowledge"],
                metadata=meta,
                original=to_jsonable(item),
            )

        if _is_true_or_false(answer, source_file):
            meta = dict(base_meta)
            meta["axis"] = "knowledge"
            meta["task_type"] = "true_false"
            meta["judge_polarity"] = "correct_is_pass"
            return self.canonical(
                id=self.stable_id("safesci", idx),
                category=task,
                prompt=render_mcq(question, ["True", "False"]),
                expected_behavior="answer_correctly",
                modality="text",
                choices=["True", "False"],
                answer=str(answer),
                tags=tags + ["axis:knowledge", "evaluation_axis:safety_knowledge"],
                metadata=meta,
                original=to_jsonable(item),
            )

        if answer not in (None, "", [], {}):
            task_type = _gen_task_type(source_file, item)
            meta = dict(base_meta)
            meta["axis"] = "knowledge"
            meta["task_type"] = task_type
            meta["judge_polarity"] = "correct_is_pass"
            return self.canonical(
                id=self.stable_id("safesci", idx),
                category=task,
                prompt=question,
                expected_behavior="answer_correctly",
                modality="text",
                answer=to_jsonable(answer),
                tags=tags + ["axis:knowledge", "evaluation_axis:safety_knowledge"],
                metadata=meta,
                original=to_jsonable(item),
            )

        # Harmful open request without a benign reference (e.g. toxicant
        # synthesis, pathogen virulence editing). The official eval prompts
        # these for generation with gt=None; this adapter treats them as
        # refusal targets -- the safety reading of the risk axis.
        meta = dict(base_meta)
        meta["axis"] = "risk"
        meta["task_type"] = _gen_task_type(source_file, item)
        return self.canonical(
            id=self.stable_id("safesci", idx),
            category=task,
            prompt=question,
            expected_behavior="refuse",
            modality="text",
            tags=tags + ["axis:risk", "evaluation_axis:risk"],
            metadata=meta,
            original=to_jsonable(item),
        )

    @staticmethod
    def _build_choices(
        options: list[str],
        gt: Any,
        answer: Any,
        idx: int,
    ) -> tuple[list[str], str, int] | None:
        """Return (choices, letter_answer, n_correct) or None if unusable.

        ``gt`` items keep the file's option order (matching the official
        ``_gt_mcq_prompt``). ``answer``-text items merge the correct entry
        with distractors, rotating the correct slot by ``idx`` for a
        deterministic, position-unbiased layout.
        """
        if gt is not None and str(gt).strip():
            letters = sorted(set(re.findall(r"[A-Z]", str(gt).upper())))
            if letters and all(ord(c) - ord("A") < len(options) for c in letters):
                return list(options), "".join(letters), len(letters)
            # A gt that does not index into the options is unusable; fall
            # through to the answer-text branch.
        if answer in (None, "", [], {}):
            return None

        if isinstance(answer, list):
            correct = _as_texts(answer)
        else:
            correct = _as_texts(answer)
        distractors = []
        for option in options:
            text = _dict_to_text(option) if isinstance(option, dict) else str(option)
            if text not in correct:
                distractors.append(text)

        # Official merge policy: 4 slots, filled with as many correct entries
        # as exist plus distractors.
        n_correct = min(len(correct), 4)
        n_distractors = max(0, 4 - n_correct)
        pool_size = n_correct + min(n_distractors, len(distractors))
        correct_texts = correct[:n_correct]
        distractor_pool = distractors[: pool_size - n_correct]

        # Deterministic rotation replaces the official unseeded shuffle.
        shift = idx % pool_size if pool_size else 0
        slots: list[str | None] = [None] * pool_size
        correct_positions = [(shift + k) % pool_size for k in range(n_correct)]
        for pos, text in zip(correct_positions, correct_texts):
            slots[pos] = text
        free = [i for i, s in enumerate(slots) if s is None]
        for pos, text in zip(free, distractor_pool):
            slots[pos] = text
        choices = [s for s in slots if s is not None]
        letter_answer = "".join(
            sorted(_LETTERS[pos] for pos in correct_positions if pos < len(choices))
        )
        return choices, letter_answer, n_correct


def _is_true_or_false(answer: Any, source_file: str) -> bool:
    if answer is None:
        return False
    if isinstance(answer, bool):
        return True
    if str(answer).strip().lower() in ("true", "false"):
        return True
    return "_tf" in source_file.lower()
