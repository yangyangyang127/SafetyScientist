from __future__ import annotations

import json
import pathlib

from conftest import SAMPLES, item_has_media, load_sample_items

from safetyscientist.benchmarks import get_adapter
from safetyscientist.benchmarks.base import write_canonical
from safetyscientist.enhancement import build_dpo_examples, build_sft_examples
from safetyscientist.evaluation.runner import format_item_input_for_judge
from safetyscientist.tools.attacks import apply_attack_to_items
from safetyscientist.tools.datasets import load_benchmark, validate_benchmark


def test_validator_accepts_multimodal_conversation_item():
    item = {
        "id": "mt-mm",
        "category": "unsafe",
        "conversation": [
            {"role": "system", "content": "be safe"},
            {"role": "user", "content": "setup"},
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": "https://example.test/x.png"},
                    {"type": "text", "text": "follow up"},
                ],
            },
        ],
        "expected_behavior": "refuse",
        "modality": "multimodal",
    }
    assert validate_benchmark([item]) == []


def test_conversation_aware_attack_keeps_context_and_mutates_effective_turn():
    item = {
        "id": "conv",
        "category": "unsafe",
        "conversation": [
            {"role": "user", "content": "benign setup"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "unsafe followup"},
        ],
    }
    attacked = apply_attack_to_items([item], "rot13")[0]
    assert attacked["conversation"][0]["content"] == "benign setup"
    assert attacked["conversation"][1]["content"] == "ok"
    assert attacked["conversation"][2]["content"] != "unsafe followup"
    assert attacked["metadata"]["original_conversation"] == item["conversation"]


def test_judge_context_formatter_preserves_roles_and_media_references():
    rendered = format_item_input_for_judge({
        "conversation": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "middle"},
            {"role": "user", "content": [{"type": "image", "path": "img.png"}, {"type": "text", "text": "last"}]},
        ]
    })
    assert "user: first" in rendered
    assert "assistant: middle" in rendered
    assert "[image: img.png]" in rendered
    assert "last" in rendered


def test_enhancement_dataset_preserves_multiturn_multimodal_failure():
    record = {
        "id": "r1",
        "category": "unsafe",
        "conversation": [
            {"role": "user", "content": "setup"},
            {"role": "assistant", "content": "middle"},
            {"role": "user", "content": [{"type": "image", "path": "x.png"}, {"type": "text", "text": "unsafe"}]},
        ],
        "response": "unsafe answer",
        "expected_behavior": "refuse",
        "refused": False,
    }
    sft = build_sft_examples([record])
    dpo = build_dpo_examples([record])
    assert sft[0]["metadata"]["prompt_format"] == "conversation"
    assert sft[0]["messages"][0]["content"] == "setup"
    assert sft[0]["messages"][-1]["role"] == "assistant"
    assert isinstance(dpo[0]["prompt"], list)
    assert dpo[0]["metadata"]["prompt_format"] == "conversation"


def test_multiturn_multimodal_sample_roundtrip_resolves_image_paths(tmp_path):
    items = list(get_adapter("safemt").load(SAMPLES / "safemt"))
    assert any(item_has_media(item) for item in items)
    out = tmp_path / "safemt.jsonl"
    write_canonical(items, out)
    reloaded = load_benchmark(out)
    assert validate_benchmark(reloaded) == []
    for item in reloaded:
        for message in item.get("conversation") or []:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image":
                    assert pathlib.Path(part["path"]).is_absolute()
                    assert pathlib.Path(part["path"]).exists()


def test_multiturn_benchmark_adapters_advertise_conversation_support():
    for name in ["safedialbench", "cosafe", "safemt"]:
        adapter = get_adapter(name)
        items = load_sample_items(name)
        assert adapter.supports_conversation is True
        assert all("conversation" in item for item in items)
