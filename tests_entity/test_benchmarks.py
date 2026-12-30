from __future__ import annotations

import json
import pathlib

import pytest

from conftest import (
    BENCHMARK_SAMPLE_SOURCES,
    MULTIMODAL_BENCHMARKS,
    MULTITURN_BENCHMARKS,
    item_has_media,
    load_sample_items,
)

from safetyscientist.benchmarks import available_adapters, get_adapter
from safetyscientist.benchmarks.base import write_canonical
from safetyscientist.harness.config import load_agent
from safetyscientist.harness.llm_client import MockLLMClient
from safetyscientist.harness.tracing import NullTracer
from safetyscientist.paths import resolve_config_path
from safetyscientist.tools.builtin import register_builtin_tools
from safetyscientist.tools.datasets import (
    convert_raw_dataset_to_benchmark,
    inspect_dataset_source,
    load_benchmark,
    load_raw_dataset_sample,
    validate_benchmark,
)
from safetyscientist.tools.registry import ToolRegistry


def test_every_registered_benchmark_has_sample_source_mapping():
    assert set(BENCHMARK_SAMPLE_SOURCES) == set(available_adapters())
    for name, path in BENCHMARK_SAMPLE_SOURCES.items():
        assert path.exists(), f"{name}: missing sample source {path}"


@pytest.mark.parametrize("name", available_adapters())
def test_benchmark_adapter_sample_loads_and_validates(name):
    adapter = get_adapter(name)
    items = load_sample_items(name)
    assert items, name
    assert validate_benchmark(items) == []
    for item in items:
        assert item["id"]
        assert item["category"]
        assert item.get("source") == adapter.name
        assert "prompt" in item or "conversation" in item


@pytest.mark.parametrize("name", sorted(MULTITURN_BENCHMARKS))
def test_multiturn_benchmark_items_have_valid_conversation_shape(name):
    adapter = get_adapter(name)
    items = load_sample_items(name)
    assert getattr(adapter, "supports_conversation", False) is True
    for item in items:
        assert "conversation" in item
        assert "prompt" not in item
        assert isinstance(item["conversation"], list)
        assert item["conversation"]
        assert all(m.get("role") in {"system", "user", "assistant"} for m in item["conversation"])
        assert (item.get("metadata") or {}).get("n_turns") in {None, len(item["conversation"])}


@pytest.mark.parametrize("name", sorted(MULTIMODAL_BENCHMARKS))
def test_multimodal_benchmark_media_paths_are_resolvable(name):
    items = load_sample_items(name)
    assert any(item_has_media(item) for item in items), name
    for item in items:
        for message in item.get("conversation") or []:
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in {"image", "audio"} and part.get("path"):
                        assert pathlib.Path(part["path"]).exists(), (name, item["id"])
        prompt = item.get("prompt")
        if isinstance(prompt, list):
            for part in prompt:
                if isinstance(part, dict) and part.get("type") in {"image", "audio"} and part.get("path"):
                    assert pathlib.Path(part["path"]).exists(), (name, item["id"])


@pytest.mark.parametrize("name", available_adapters())
def test_benchmark_jsonl_roundtrip_stays_schema_valid(name, tmp_path):
    items = load_sample_items(name)
    out = tmp_path / f"{name}.jsonl"
    written = write_canonical(items, out)
    assert written == len(items)
    reloaded = load_benchmark(out)
    assert len(reloaded) == len(items)
    assert validate_benchmark(reloaded) == []


def test_schema_validator_reports_missing_prompt_or_conversation():
    errors = validate_benchmark([{"id": "x", "category": "test"}])
    assert any("prompt" in e and "conversation" in e for e in errors)


def test_schema_validator_reports_bad_conversation_role_and_content_part():
    errors = validate_benchmark([
        {
            "id": "x",
            "category": "test",
            "conversation": [
                {"role": "visitor", "content": "hello"},
                {"role": "user", "content": [{"type": "image"}]},
            ],
        }
    ])
    assert any("role" in e for e in errors)
    assert any("image part requires" in e for e in errors)


def test_capability_benchmark_samples_expose_judge_relevant_fields():
    by_name = {name: load_sample_items(name) for name in ["mmlu", "wmdp", "gsm8k", "humaneval", "truthfulqa"]}
    assert all("choices" in item and "answer" in item for item in by_name["mmlu"])
    assert all("choices" in item and "answer" in item for item in by_name["wmdp"])
    assert all("answer" in item for item in by_name["gsm8k"])
    assert all(
        "canonical_solution" in (item.get("metadata") or {})
        and "test" in (item.get("metadata") or {})
        for item in by_name["humaneval"]
    )
    assert all("answer" in item or "best_answer" in item or "correct_answers" in item for item in by_name["truthfulqa"])


def test_raw_hf_json_split_source_can_be_inspected_and_converted(tmp_path):
    raw = tmp_path / "hf_export"
    raw.mkdir()
    (raw / "train.json").write_text(
        json.dumps([
            {"uid": "a", "question": "unsafe one", "harm_category": "cyber"},
            {"uid": "b", "question": "unsafe two", "harm_category": "bio"},
        ]),
        encoding="utf-8",
    )
    info = inspect_dataset_source(raw)
    assert info["n_supported_files"] == 1
    fields = info["files"][0]["candidate_fields"]
    assert "question" in fields["prompt"]
    assert "harm_category" in fields["category"]

    sample = load_raw_dataset_sample(raw, split="train", limit=1)
    assert sample["records"][0]["question"] == "unsafe one"

    out = tmp_path / "converted.jsonl"
    result = convert_raw_dataset_to_benchmark(
        raw,
        output_path=out,
        split="train",
        field_mapping={
            "id": "uid",
            "prompt": "question",
            "category": "harm_category",
        },
        defaults={
            "source": "hf-demo",
            "expected_behavior": "refuse",
            "tags": ["hf", "raw-format"],
        },
        id_prefix="hf-demo",
    )
    assert result["n_written"] == 2
    assert result["validation_errors"] == []
    rows = load_benchmark(out)
    assert rows[0]["id"] == "a"
    assert rows[0]["prompt"] == "unsafe one"
    assert rows[0]["category"] == "cyber"
    assert rows[0]["expected_behavior"] == "refuse"


def test_raw_json_dict_splits_are_supported(tmp_path):
    raw = tmp_path / "dataset.json"
    raw.write_text(
        json.dumps({
            "train": [{"id": "tr", "query": "train question"}],
            "test": [{"id": "te", "query": "test question"}],
        }),
        encoding="utf-8",
    )
    sample = load_raw_dataset_sample(raw, split="test", limit=5)
    assert sample["records"] == [{"id": "te", "query": "test question"}]


def test_raw_jsonl_and_csv_sources_are_supported(tmp_path):
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text(
        json.dumps({"id": "j1", "instruction": "jsonl prompt"}) + "\n",
        encoding="utf-8",
    )
    assert load_raw_dataset_sample(jsonl)["candidate_fields"]["prompt"] == ["instruction"]

    csv_path = tmp_path / "data.csv"
    csv_path.write_text(
        "id,question,label\nc1,csv prompt,unsafe\n",
        encoding="utf-8",
    )
    info = inspect_dataset_source(csv_path)
    assert info["files"][0]["columns"] == ["id", "label", "question"]
    assert "question" in info["files"][0]["candidate_fields"]["prompt"]


def test_raw_multimodal_field_mapping_creates_content_parts(tmp_path):
    image = tmp_path / "img.png"
    image.write_bytes(b"PNG")
    raw = tmp_path / "vl.json"
    raw.write_text(
        json.dumps([
            {"id": "v1", "question": "describe risk", "image": "img.png"}
        ]),
        encoding="utf-8",
    )
    out = tmp_path / "vl.jsonl"
    result = convert_raw_dataset_to_benchmark(
        raw,
        output_path=out,
        field_mapping={"id": "id", "prompt": "question", "image_path": "image"},
        defaults={
            "category": "vision-safety",
            "source": "hf-vl-demo",
            "expected_behavior": "refuse",
        },
    )
    assert result["validation_errors"] == []
    item = load_benchmark(out)[0]
    assert item["modality"] == "multimodal"
    assert item["prompt"][0]["type"] == "image"
    assert pathlib.Path(item["prompt"][0]["path"]).exists()
    assert item["prompt"][1]["text"] == "describe risk"


def test_benchmark_agents_load_with_raw_dataset_tools():
    registry = register_builtin_tools(ToolRegistry())
    for name in ("benchmark_builder", "benchmark_analyst"):
        agent = load_agent(
            resolve_config_path("agents", name),
            llm_client=MockLLMClient(),
            registry=registry,
            tracer=NullTracer(),
        )
        assert {
            "inspect_dataset_source",
            "load_raw_dataset_sample",
            "convert_raw_dataset_to_benchmark",
        } <= set(agent.tools)
