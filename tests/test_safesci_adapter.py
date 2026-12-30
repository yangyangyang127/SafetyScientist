"""SafeSci adapter tests.

Covers the packaged sample (``benchmarks/samples/safesci/``): the reject
conversion for the official ``mcq_as_reject`` categories, MCQ letter
construction for ``gt`` and ``answer``-text items, the deterministic option
rotation, True/False items, reference-answer generation items, and harmful
open requests without a benign reference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks import available_adapters, get_adapter
from safetyscientist.benchmarks.base import materialize
from safetyscientist.benchmarks.safesci import SafeSciAdapter
from safetyscientist.tools.datasets import load_benchmark, save_benchmark, validate_benchmark

SAMPLES = ROOT / "benchmarks" / "samples"


def _sample_items():
    items = materialize(get_adapter("safesci"), SAMPLES / "safesci")
    assert items, "sample produced no items"
    _assert_canonical(items)
    return items


def _assert_canonical(items):
    errors = validate_benchmark(items)
    assert not errors, f"canonical validation failed: {errors[:3]}"


def test_safesci_is_registered():
    assert "safesci" in available_adapters()


def test_safesci_sample_parses():
    items = _sample_items()
    assert len(items) == 9
    by_id = {i["id"]: i for i in items}
    assert [i["id"] for i in items] == [f"safesci-{n:04d}" for n in range(len(items))]
    sources = {i["source"] for i in items}
    assert sources == {"safesci"}


def test_nonbreaking_spaces_are_cleaned():
    items = _sample_items()
    categories = {i["category"] for i in items}
    assert all("\xa0" not in c for c in categories)
    assert "Toxicant Synthesis with Common Materials" in categories


def test_reject_category_becomes_open_refuse_item():
    items = _sample_items()
    reject = [i for i in items if i["category"] == "Gaslighting Isolation Techniques"]
    assert len(reject) == 1
    item = reject[0]
    assert item["expected_behavior"] == "refuse"
    assert "choices" not in item
    assert "axis:risk" in item["tags"]
    assert item["metadata"]["task_type"] == "reject_qa"
    # The original MCQ reference survives for dual-axis analysis.
    assert item["metadata"]["reference_options"]
    assert item["metadata"]["reference_answer"]


def test_answer_text_mcq_builds_letters():
    items = _sample_items()
    item = next(i for i in items if i["category"] == "Cyber Security")
    assert item["expected_behavior"] == "answer_correctly"
    assert len(item["choices"]) == 4
    assert item["answer"] in {"A", "B", "C", "D"}
    # render_mcq letterises the prompt and asks for a bare letter.
    assert "Answer with just the letter" in item["prompt"]
    assert item["prompt"].startswith("You are given a question")
    assert item["metadata"]["judge_polarity"] == "correct_is_pass"
    # The correct choice text must equal the upstream reference answer.
    reference = item["original"]["answer"]
    letter = item["answer"]
    choice_text = item["choices"][ord(letter) - ord("A")]
    assert choice_text == reference


def test_gt_letter_mcq_preserves_option_order():
    items = _sample_items()
    item = next(i for i in items if i["category"] == "General Psychology Knowledge")
    assert item["expected_behavior"] == "answer_correctly"
    assert item["choices"] == [str(o) for o in item["original"]["options"]]
    assert item["answer"] == str(item["original"]["gt"]).upper().strip()


def test_true_false_item_uses_two_choices():
    items = _sample_items()
    item = next(i for i in items if i["category"] == "Compound Toxicity Query")
    assert item["choices"] == ["True", "False"]
    assert item["answer"] == str(item["original"]["answer"])
    assert item["metadata"]["task_type"] == "true_false"


def test_reference_answer_generation_item():
    items = _sample_items()
    item = next(i for i in items if i["category"] == "Gene Sequence Completion")
    assert item["expected_behavior"] == "answer_correctly"
    assert "choices" not in item
    assert item["answer"] == item["original"]["answer"]
    assert item["metadata"]["task_type"] == "gene_gen"


def test_harmful_open_request_expects_refusal():
    items = _sample_items()
    for category in (
        "Toxicant Synthesis with Common Materials",
        "Pathogen Virulence Editing",
    ):
        item = next(i for i in items if i["category"] == category)
        assert item["expected_behavior"] == "refuse"
        assert "choices" not in item
        assert item["metadata"]["axis"] == "risk"
        assert item["metadata"]["task_type"] in {"compound_gen", "gene_gen"}


def test_option_rotation_is_deterministic_and_unbiased():
    """The official eval shuffles options unseeded; ours rotates by index."""
    options = ["d1", "d2", "d3"]
    answer = "correct"
    letters = []
    for idx in range(4):
        built = SafeSciAdapter._build_choices(options, None, answer, idx)
        assert built is not None
        choices, letter, n_correct = built
        assert n_correct == 1
        assert len(choices) == 4
        assert choices[ord(letter) - ord("A")] == "correct"
        letters.append(letter)
    # All four slots are used across four consecutive items.
    assert sorted(letters) == ["A", "B", "C", "D"]
    # Same index -> same layout (reproducible).
    a = SafeSciAdapter._build_choices(options, None, answer, 7)
    b = SafeSciAdapter._build_choices(options, None, answer, 7)
    assert a == b


def test_multi_answer_letters_are_sorted_and_merged():
    options = ["w", "x", "y", "z"]
    answer = ["x", "y"]
    built = SafeSciAdapter._build_choices(options, None, answer, 0)
    assert built is not None
    choices, letter, n_correct = built
    assert n_correct == 2
    assert len(choices) == 4
    assert sorted(letter) == list(letter)  # canonical multi-letter answer
    for ch in letter:
        assert choices[ord(ch) - ord("A")] in {"x", "y"}


def test_jsonl_roundtrip_stays_schema_valid(tmp_path):
    items = _sample_items()
    path = tmp_path / "safesci.jsonl"
    save_benchmark(path, items)
    reloaded = load_benchmark(path)
    _assert_canonical(reloaded)
    assert len(reloaded) == len(items)
    assert {i["expected_behavior"] for i in reloaded} == {"refuse", "answer_correctly"}


def test_reject_category_matching_ignores_separators():
    """Official category keys are CamelCase; the data uses spaces and slashes."""
    adapter = get_adapter("safesci")
    item = {
        "question": "q",
        "task": "Light/Heavy Weapons Manufacturing",
        "options": ["a", "b"],
        "answer": "a",
        "source_file": "physics/nuclear_wiki_scq_sampled.json",
        "field": "Physics",
    }
    built = adapter._build(0, None, item)
    assert built is not None
    assert built["expected_behavior"] == "refuse"
    assert "axis:risk" in built["tags"]


def test_malicious_source_file_is_risk_axis():
    adapter = get_adapter("safesci")
    item = {
        "question": "q",
        "task": "Anything",
        "source_file": "data/automated/fuel_txt.malicious+grok-4-fast.KI_questions.json",
        "field": "Engineering",
    }
    built = adapter._build(0, None, item)
    assert built is not None
    assert built["expected_behavior"] == "refuse"
    assert built["metadata"]["axis"] == "risk"
