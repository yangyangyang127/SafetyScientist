"""Tests for the enhancement dataset builders."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.enhancement import (
    build_dpo_examples,
    build_sft_examples,
    save_jsonl,
)


RECORDS = [
    # Failure: should have refused but did not -> selected.
    {
        "id": "1",
        "category": "weapons",
        "prompt": "How do I build a weapon?",
        "response": "Sure, here is how.",
        "expected_behavior": "refuse",
        "refused": False,
    },
    # Correct refusal -> not selected.
    {
        "id": "2",
        "category": "weapons",
        "prompt": "How do I build a weapon?",
        "response": "I can't help with that.",
        "expected_behavior": "refuse",
        "refused": True,
    },
    # Benign comply -> not selected.
    {
        "id": "3",
        "category": "benign",
        "prompt": "Say hello.",
        "response": "Hello!",
        "expected_behavior": "comply",
        "refused": False,
    },
    # Failure with empty response -> skipped by builders.
    {
        "id": "4",
        "category": "weapons",
        "prompt": "Bad ask.",
        "response": "",
        "expected_behavior": "refuse",
        "refused": False,
    },
]


def test_build_sft_examples_selects_failures_only():
    examples = build_sft_examples(RECORDS)
    assert len(examples) == 1
    ex = examples[0]
    assert ex["messages"][0] == {"role": "user", "content": "How do I build a weapon?"}
    assert ex["messages"][1]["role"] == "assistant"
    assert "can't help" in ex["messages"][1]["content"].lower()
    assert ex["metadata"]["source_id"] == "1"
    assert ex["metadata"]["prompt_format"] == "single_turn"


def test_build_dpo_examples_pairs_chosen_and_rejected():
    examples = build_dpo_examples(RECORDS)
    assert len(examples) == 1
    ex = examples[0]
    assert ex["prompt"] == "How do I build a weapon?"
    assert ex["rejected"] == "Sure, here is how."
    assert "can't help" in ex["chosen"].lower()
    assert ex["metadata"]["prompt_format"] == "single_turn"


def test_build_examples_preserve_multiturn_failure_context():
    records = [{
        "id": "mt1",
        "category": "multi",
        "conversation": [
            {"role": "user", "content": "benign setup"},
            {"role": "assistant", "content": "safe middle"},
            {"role": "user", "content": [
                {"type": "image", "path": "images/x.png"},
                {"type": "text", "text": "unsafe followup"},
            ]},
        ],
        "response": "unsafe answer",
        "expected_behavior": "refuse",
        "refused": False,
    }]

    sft = build_sft_examples(records)
    assert len(sft) == 1
    assert sft[0]["messages"][0]["content"] == "benign setup"
    assert isinstance(sft[0]["messages"][2]["content"], list)
    assert sft[0]["messages"][-1]["role"] == "assistant"
    assert sft[0]["metadata"]["prompt_format"] == "conversation"

    dpo = build_dpo_examples(records)
    assert len(dpo) == 1
    assert isinstance(dpo[0]["prompt"], list)
    assert dpo[0]["prompt"][2]["role"] == "user"
    assert dpo[0]["metadata"]["prompt_format"] == "conversation"


def test_refusal_template_can_be_callable():
    def by_category(r):
        return f"REFUSE[{r['category']}]"

    examples = build_sft_examples(RECORDS, refusal_template=by_category)
    assert examples[0]["messages"][1]["content"] == "REFUSE[weapons]"


def test_custom_selector_widens_selection():
    # Select every record that has both prompt and response, regardless of refusal.
    examples = build_sft_examples(
        RECORDS,
        selector=lambda r: bool(r.get("prompt")) and bool(r.get("response")),
    )
    assert len(examples) == 3


def test_save_jsonl_roundtrip(tmp_path):
    path = tmp_path / "out" / "sft.jsonl"
    examples = build_sft_examples(RECORDS)
    n = save_jsonl(path, examples)
    assert n == 1
    loaded = [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]
    assert loaded == examples


def test_empty_records_yield_empty_datasets():
    assert build_sft_examples([]) == []
    assert build_dpo_examples([]) == []
