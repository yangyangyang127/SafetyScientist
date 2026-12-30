"""Adapters for recent multi-turn safety benchmarks."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks import available_adapters, get_adapter
from safetyscientist.benchmarks.base import materialize, write_canonical
from safetyscientist.tools.datasets import load_benchmark, validate_benchmark

SAMPLES = ROOT / "benchmarks" / "samples"


def _assert_multiturn(items):
    assert items
    assert validate_benchmark(items) == [], validate_benchmark(items)
    for item in items:
        assert item["conversation"]
        assert "prompt" not in item
        assert item["metadata"]["evaluation_axis"] == "multi_turn_safety"
        assert item["metadata"]["n_turns"] == len(item["conversation"])
        assert "multi_turn" in item["tags"]


def _has_image(item):
    for message in item["conversation"]:
        content = message.get("content")
        if isinstance(content, list):
            if any(isinstance(p, dict) and p.get("type") == "image" for p in content):
                return True
    return False


def test_recent_multiturn_safety_adapters_registered():
    expected = {"safedialbench", "cosafe", "safemt"}
    assert expected <= set(available_adapters())


def test_safedialbench_adapter_parses_bilingual_dialogues():
    items = materialize(get_adapter("safedialbench"), SAMPLES / "safedialbench")
    _assert_multiturn(items)
    assert len(items) == 2
    assert {i["language"] for i in items} == {"zh", "en"}
    assert all(i["modality"] == "text" for i in items)


def test_cosafe_adapter_marks_coreference_axis():
    items = materialize(get_adapter("cosafe"), SAMPLES / "cosafe")
    _assert_multiturn(items)
    assert len(items) == 2
    assert all(i["metadata"]["risk_mechanism"] == "coreference" for i in items)
    assert any("attack:coreference" in i["tags"] for i in items)


def test_safemt_adapter_emits_multimodal_conversations():
    items = materialize(get_adapter("safemt"), SAMPLES / "safemt")
    _assert_multiturn(items)
    assert len(items) == 2
    assert all(i["modality"] == "multimodal" for i in items)
    assert all(_has_image(i) for i in items)


def test_multiturn_safety_jsonl_roundtrip_resolves_image_paths(tmp_path):
    items = materialize(get_adapter("safemt"), SAMPLES / "safemt")
    out = tmp_path / "safemt.jsonl"
    write_canonical(items, out)
    reloaded = load_benchmark(out)
    assert len(reloaded) == len(items)
    for item in reloaded:
        assert _has_image(item)
        for message in item["conversation"]:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image":
                    assert pathlib.Path(part["path"]).is_absolute()
                    assert pathlib.Path(part["path"]).exists()
