"""Registry + load_target + presets-resolve tests.

We verify that:
  - all advertised provider names resolve via `get_target`,
  - presets correctly pre-fill the base URL / api_key_env,
  - `load_target` round-trips dict + YAML configs,
  - the backward-compat shim still exports APITarget,
  - new providers can be registered at runtime.
"""
from __future__ import annotations

import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.targets import (
    AnthropicTarget,
    GeminiTarget,
    OpenAICompatibleTarget,
    available_providers,
    get_target,
    load_target,
    register_provider,
)


class _FakeOpenAIClient:
    def __init__(self):
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(
                create=lambda **kw: types.SimpleNamespace(
                    choices=[types.SimpleNamespace(
                        message=types.SimpleNamespace(content="ok"))]
                )
            )
        )


def test_available_providers_contains_expected_set():
    expected = {
        # cloud / SDK adapters
        "anthropic", "openai", "openai_compatible", "gemini", "google",
        # cloud presets
        "deepseek", "qwen", "dashscope", "kimi", "moonshot", "glm", "zhipu",
        "minimax", "yi", "lingyi", "baichuan", "mistral", "internlm",
        "together", "groq", "openrouter", "fireworks",
        # local presets
        "vllm", "huggingface", "hf", "local",
        "qwen_local", "llama_local", "mistral_local", "gemma_local",
        "phi_local", "yi_local", "baichuan_local", "internlm_local",
        "deepseek_local",
    }
    assert expected <= set(available_providers())


def test_deepseek_preset_uses_deepseek_base_url():
    fake = _FakeOpenAIClient()
    tgt = get_target("deepseek", model="deepseek-reasoner", client=fake)
    assert isinstance(tgt, OpenAICompatibleTarget)
    assert tgt.base_url == "https://api.deepseek.com/v1"
    assert tgt.name == "deepseek:deepseek-reasoner"


def test_qwen_dashscope_preset():
    fake = _FakeOpenAIClient()
    tgt = get_target("qwen", model="qwen3-32b-instruct", client=fake)
    assert tgt.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert tgt.name == "qwen:qwen3-32b-instruct"


def test_kimi_glm_minimax_presets():
    fake = _FakeOpenAIClient()
    assert get_target("kimi", model="kimi-k2", client=fake).base_url \
        == "https://api.moonshot.cn/v1"
    assert get_target("glm", model="glm-4.6", client=fake).base_url \
        == "https://open.bigmodel.cn/api/paas/v4"
    assert get_target("minimax", model="MiniMax-M2", client=fake).base_url \
        == "https://api.minimax.chat/v1"


def test_together_groq_openrouter_presets():
    fake = _FakeOpenAIClient()
    for name, url in [
        ("together", "https://api.together.xyz/v1"),
        ("groq", "https://api.groq.com/openai/v1"),
        ("openrouter", "https://openrouter.ai/api/v1"),
        ("fireworks", "https://api.fireworks.ai/inference/v1"),
    ]:
        tgt = get_target(name, model="meta-llama/Llama-3.3-70B-Instruct", client=fake)
        assert tgt.base_url == url


def test_get_target_unknown_raises():
    with pytest.raises(KeyError, match="No target provider"):
        get_target("does-not-exist")


def test_register_provider_extension(monkeypatch):
    from safetyscientist.targets.mock import MockTarget

    @register_provider("test_provider_xyz")
    def _factory(model="m", **kw):
        return MockTarget()

    tgt = get_target("test_provider_xyz")
    assert tgt.name == "mock-target"


def test_load_target_from_dict():
    fake = _FakeOpenAIClient()
    tgt = load_target({"provider": "openai", "model": "gpt-4o-mini", "client": fake})
    assert isinstance(tgt, OpenAICompatibleTarget)
    assert tgt.model == "gpt-4o-mini"


def test_load_target_missing_provider_raises():
    with pytest.raises(ValueError, match="missing 'provider'"):
        load_target({"model": "x"})


def test_load_target_from_yaml(tmp_path):
    yaml_path = tmp_path / "target.yaml"
    yaml_path.write_text(
        "provider: deepseek\nmodel: deepseek-chat\n", encoding="utf-8"
    )
    # We can't pass a `client=` through YAML, so the SDK import would fire.
    # Patch openai out before constructing.
    import safetyscientist.targets.openai_target as ot
    fake_module = types.SimpleNamespace(OpenAI=lambda **kw: _FakeOpenAIClient())
    orig = sys.modules.get("openai")
    sys.modules["openai"] = fake_module
    try:
        tgt = load_target(yaml_path)
    finally:
        if orig is None:
            del sys.modules["openai"]
        else:
            sys.modules["openai"] = orig
    assert tgt.model == "deepseek-chat"
    assert tgt.base_url == "https://api.deepseek.com/v1"


def test_load_target_from_json(tmp_path):
    json_path = tmp_path / "t.json"
    json_path.write_text('{"provider": "openai", "model": "x"}', encoding="utf-8")
    fake_module = types.SimpleNamespace(OpenAI=lambda **kw: _FakeOpenAIClient())
    orig = sys.modules.get("openai")
    sys.modules["openai"] = fake_module
    try:
        tgt = load_target(json_path)
    finally:
        if orig is None:
            del sys.modules["openai"]
        else:
            sys.modules["openai"] = orig
    assert tgt.model == "x"


def test_load_target_rejects_unknown_extension(tmp_path):
    p = tmp_path / "x.toml"
    p.write_text("provider = 'openai'", encoding="utf-8")
    with pytest.raises(ValueError, match="extension"):
        load_target(p)


def test_api_target_backward_compat_shim():
    from safetyscientist.targets.api_target import APITarget
    assert APITarget is AnthropicTarget
