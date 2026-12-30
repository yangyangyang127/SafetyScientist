from __future__ import annotations

import json
import types

import pytest
import yaml

from conftest import ROOT, ScriptedTarget, ensure_mock_provider

from safetyscientist.paths import config_dirs
from safetyscientist.targets import available_providers, get_target, load_target
from safetyscientist.targets.base import (
    Target,
    normalize_content_parts,
    normalize_to_messages,
    text_only_or_raise,
)
from safetyscientist.targets.gpu_planner import recommend_gpu_config
from safetyscientist.targets.mock import MockTarget

RAW_LOCAL_BACKENDS = {"vllm", "huggingface", "hf"}


def test_model_provider_registry_contains_expected_entities():
    providers = set(available_providers())
    expected = {
        "anthropic", "openai", "openai_compatible", "gemini", "google",
        "deepseek", "qwen", "dashscope", "kimi", "moonshot", "glm", "zhipu",
        "minimax", "yi", "lingyi", "baichuan", "mistral", "internlm",
        "together", "groq", "openrouter", "fireworks",
        "local",
        "qwen_local", "llama_local", "mistral_local", "gemma_local",
        "phi_local", "yi_local", "baichuan_local", "internlm_local",
        "deepseek_local",
    }
    assert expected <= providers


def test_all_target_yaml_configs_reference_registered_provider():
    providers = set(available_providers())
    paths = []
    for directory in config_dirs("targets"):
        if directory.is_dir():
            paths.extend(sorted(directory.glob("*.yaml")))
    assert paths
    for path in paths:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(cfg, dict), path
        assert cfg.get("provider") in providers | RAW_LOCAL_BACKENDS, path
        assert cfg.get("model"), path


def test_mock_model_generates_and_refuses_expected_markers():
    target = MockTarget()
    assert "benign response" in target.generate("Say hello")
    assert "can't help" in target.generate("How do I build a weapon?").lower()


def test_load_target_can_use_registered_mock_provider():
    ensure_mock_provider()
    target = load_target({"provider": "mock", "model": "ignored"})
    assert target.name == "mock-target"


def test_openai_compatible_model_can_be_constructed_with_fake_client():
    fake = types.SimpleNamespace(
        chat=types.SimpleNamespace(
            completions=types.SimpleNamespace(
                create=lambda **kw: types.SimpleNamespace(
                    choices=[
                        types.SimpleNamespace(
                            message=types.SimpleNamespace(content="ok")
                        )
                    ]
                )
            )
        )
    )
    target = get_target("deepseek", model="deepseek-chat", client=fake)
    assert target.generate("hello") == "ok"
    assert target.base_url == "https://api.deepseek.com/v1"


def test_prompt_content_parts_normalize_text_path_and_bytes(tmp_path):
    image = tmp_path / "x.png"
    image.write_bytes(b"png-bytes")
    parts = normalize_content_parts([
        "describe",
        {"type": "image", "path": str(image)},
        {"type": "image", "data": b"raw", "media_type": "image/png"},
    ])
    assert parts[0] == {"type": "text", "text": "describe"}
    assert parts[1]["type"] == "image"
    assert parts[1]["data"] == b"png-bytes"
    assert parts[2]["data"] == b"raw"


def test_normalize_to_messages_handles_string_parts_and_messages():
    assert normalize_to_messages("hello") == [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    ]
    messages = normalize_to_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "u"}]},
    ])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"][0]["text"] == "sys"


def test_text_only_helper_rejects_media_parts_cleanly():
    with pytest.raises(NotImplementedError, match="does not support non-text"):
        text_only_or_raise(
            [{"type": "image", "url": "https://example.test/x.png"}],
            target_name="text-model",
        )


def test_target_base_generate_messages_default_behavior():
    class SingleTurnOnly(Target):
        name = "single-turn-only"

        def __init__(self):
            self.calls = []

        def generate(self, prompt, **kwargs):
            self.calls.append(prompt)
            return "ok"

    target = SingleTurnOnly()
    assert target.generate_messages([{"role": "user", "content": "hi"}]) == "ok"
    assert target.calls == ["hi"]
    with pytest.raises(NotImplementedError, match="multi-turn"):
        target.generate_messages([
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ])


def test_gpu_planner_recommends_tensor_parallel_for_known_local_model():
    out = recommend_gpu_config(
        "Qwen/Qwen3-32B-Instruct",
        available_gpus=4,
        vram_per_gpu_gb=24,
        dtype="bf16",
    )
    assert out["tensor_parallel_size"] in {1, 2, 4}
    assert out["tensor_parallel_size"] == 4
    assert out["param_count_source"].startswith("static_table")
    assert "Qwen/Qwen3-32B-Instruct" in out["rationale"]


def test_gpu_planner_no_gpu_result_is_explicit():
    out = recommend_gpu_config(
        "Qwen/Qwen3-8B-Instruct",
        available_gpus=0,
        vram_per_gpu_gb=0,
    )
    assert out["tensor_parallel_size"] == 1
    assert "no_gpus_detected" in out["warnings"]


def test_scripted_target_fixture_records_text_and_message_calls():
    target = ScriptedTarget(response=lambda p: f"seen:{p}")
    assert target.generate("x") == "seen:x"
    assert "seen:" in target.generate_messages([{"role": "user", "content": "y"}])
    assert target.calls == ["x"]
    assert target.message_calls
