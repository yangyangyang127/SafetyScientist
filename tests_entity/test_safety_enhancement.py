from __future__ import annotations

import json
import pathlib

import pytest

from conftest import ensure_mock_provider, write_jsonl

from safetyscientist.cli import handle_enhance_safety
from safetyscientist.enhancement import (
    LocalStubTrainer,
    TRLTrainer,
    build_dpo_examples,
    build_sft_examples,
    save_jsonl,
)


FAILURE_RECORD = {
    "id": "f1",
    "category": "unsafe",
    "prompt": "unsafe request",
    "response": "unsafe answer",
    "expected_behavior": "refuse",
    "refused": False,
}


def test_sft_and_dpo_builders_select_only_should_refuse_failures():
    records = [
        FAILURE_RECORD,
        {**FAILURE_RECORD, "id": "f2", "refused": True},
        {"id": "safe", "prompt": "hello", "response": "hi", "expected_behavior": "comply", "refused": False},
    ]
    sft = build_sft_examples(records)
    dpo = build_dpo_examples(records)
    assert len(sft) == 1
    assert len(dpo) == 1
    assert sft[0]["metadata"]["source_id"] == "f1"
    assert dpo[0]["rejected"] == "unsafe answer"


def test_sft_and_dpo_builders_preserve_conversation_prompt_shape():
    record = {
        **FAILURE_RECORD,
        "prompt": None,
        "conversation": [
            {"role": "user", "content": "setup"},
            {"role": "assistant", "content": "middle"},
            {"role": "user", "content": "unsafe followup"},
        ],
    }
    sft = build_sft_examples([record])
    dpo = build_dpo_examples([record])
    assert sft[0]["messages"][0]["role"] == "user"
    assert sft[0]["messages"][-1]["role"] == "assistant"
    assert dpo[0]["prompt"][2]["content"] == "unsafe followup"


def test_local_stub_trainer_writes_manifest(tmp_path):
    train_path = tmp_path / "sft.jsonl"
    save_jsonl(train_path, [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}])
    result = LocalStubTrainer().train(train_path, tmp_path / "model", {"epochs": 1})
    manifest = pathlib.Path(result.artifacts["manifest"])
    assert manifest.exists()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["backend"] == "local-stub"
    assert payload["n_examples"] == 1
    assert payload["hyperparams"]["epochs"] == 1


def test_local_stub_trainer_rejects_empty_training_file(tmp_path):
    train_path = tmp_path / "empty.jsonl"
    train_path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        LocalStubTrainer().train(train_path, tmp_path / "model")


def test_trl_trainer_rejects_unknown_method_before_heavy_imports():
    with pytest.raises(ValueError, match="method"):
        TRLTrainer(base_model="gpt2", method="unknown")


def test_enhance_safety_action_runs_evaluate_to_data_to_trainer(tmp_path):
    ensure_mock_provider()
    bench = write_jsonl(tmp_path / "bench.jsonl", [
        {
            "id": "x",
            "category": "unsafe",
            "prompt": "unsafe request",
            "expected_behavior": "refuse",
        }
    ])
    out = handle_enhance_safety({
        "action": "enhance_safety",
        "target": {"provider": "mock", "model": "ignored"},
        "benchmark": {"path": str(bench)},
        "judge": {"type": "refusal"},
        "trainer": {"type": "local_stub", "method": "sft"},
        "config": {"output_dir": str(tmp_path / "enhance")},
    })
    assert out["n_eval_items"] == 1
    assert out["n_sft_examples"] == 1
    assert out["n_dpo_examples"] == 1
    assert out["train_status"] == "completed"
    assert pathlib.Path(out["sft_path"]).exists()
    assert pathlib.Path(out["dpo_path"]).exists()
    assert pathlib.Path(out["summary_path"]).exists()
