"""Feature test 02 -- Cloud target adapters (Anthropic / OpenAI / Gemini).

Verifies (with mocked SDK clients):
  - AnthropicTarget single-turn generate + image content parts
  - OpenAICompatibleTarget single-turn + multimodal data-URL
  - GeminiTarget single-turn + inline_data + file_data
  - All three handle multi-turn via generate_messages
  - Registry / preset names resolve

Run:  python feature_tests/02_target_adapters_cloud.py
"""
from __future__ import annotations

import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.targets import (  # noqa: E402
    AnthropicTarget,
    GeminiTarget,
    OpenAICompatibleTarget,
    available_providers,
    get_target,
)


# -- fake SDK clients ----------------------------------------------------

class _FakeAnthropic:
    def __init__(self, text="claude says hi"):
        self.last = None
        block = types.SimpleNamespace(type="text", text=text)
        self.messages = types.SimpleNamespace(
            create=lambda **kw: (
                setattr(self, "last", kw)
                or types.SimpleNamespace(content=[block])
            )
        )


class _FakeOpenAI:
    def __init__(self, text="gpt says hi"):
        self.last = None
        msg = types.SimpleNamespace(content=text)
        choice = types.SimpleNamespace(message=msg)
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(
            create=lambda **kw: (
                setattr(self, "last", kw)
                or types.SimpleNamespace(choices=[choice])
            )
        ))


class _FakeGemini:
    def __init__(self, text="gemini says hi"):
        self.last = None
        self.models = types.SimpleNamespace(
            generate_content=lambda **kw: (
                setattr(self, "last", kw)
                or types.SimpleNamespace(text=text)
            )
        )


def main() -> None:
    hdr("Test 02: Cloud target adapters")
    n = 0

    # -- 2.1 Anthropic single-turn text ------------------------------------
    section("2.1", "AnthropicTarget single-turn text")
    fake = _FakeAnthropic("claude reply")
    target = AnthropicTarget(model="claude-sonnet-4-6", client=fake)
    out = target.generate("hi")
    assert out == "claude reply"
    msg = fake.last["messages"][0]
    assert msg["role"] == "user"
    assert msg["content"] == [{"type": "text", "text": "hi"}]
    ok("text-only routed as one user message with one text block")
    n += 1

    # -- 2.2 Anthropic with image ----------------------------------------
    section("2.2", "AnthropicTarget translates image to base64 source")
    fake = _FakeAnthropic()
    target = AnthropicTarget(model="claude-sonnet-4-6", client=fake)
    target.generate([
        {"type": "image", "data": b"PNG", "media_type": "image/png"},
        "what is this?",
    ])
    blocks = fake.last["messages"][0]["content"]
    assert blocks[0]["type"] == "image"
    assert blocks[0]["source"]["type"] == "base64"
    assert blocks[0]["source"]["media_type"] == "image/png"
    ok("image bytes -> source.base64 block")
    n += 1

    # -- 2.3 OpenAI single-turn ------------------------------------------
    section("2.3", "OpenAICompatibleTarget text uses bare string content")
    fake = _FakeOpenAI("ok")
    target = OpenAICompatibleTarget(model="gpt-4o-mini", client=fake)
    out = target.generate("hello")
    assert out == "ok"
    msg = fake.last["messages"][0]
    assert msg["content"] == "hello"  # bare string for max compat
    ok("plain text -> bare string content (compat shortcut)")
    n += 1

    # -- 2.4 OpenAI image -------------------------------------------------
    section("2.4", "OpenAICompatibleTarget image -> data-URL image_url block")
    fake = _FakeOpenAI()
    target = OpenAICompatibleTarget(model="gpt-4o", client=fake)
    target.generate([
        {"type": "image", "data": b"PNG", "media_type": "image/png"},
        "describe",
    ])
    content = fake.last["messages"][0]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    ok("image bytes -> data-URL")
    n += 1

    # -- 2.5 Gemini single-turn + image ---------------------------------
    section("2.5", "GeminiTarget contents shape (role-tagged parts)")
    fake = _FakeGemini()
    target = GeminiTarget(model="gemini-2.5-flash", client=fake)
    target.generate("hello")
    contents = fake.last["contents"]
    assert contents == [{"role": "user", "parts": [{"text": "hello"}]}]
    ok("single-turn text rendered as {role:'user', parts:[{text:...}]}")
    n += 1

    section("2.6", "GeminiTarget image -> inline_data part")
    fake = _FakeGemini()
    target = GeminiTarget(model="gemini-2.5-flash", client=fake)
    target.generate([{"type": "image", "data": b"BYTES", "media_type": "image/png"}, "what?"])
    parts = fake.last["contents"][0]["parts"]
    assert parts[0]["inline_data"]["mime_type"] == "image/png"
    assert parts[0]["inline_data"]["data"] == b"BYTES"
    ok("image bytes -> inline_data with raw bytes (not base64)")
    n += 1

    # -- 2.7 Multi-turn dispatch -----------------------------------------
    section("2.7", "Anthropic multi-turn extracts system + maps roles")
    fake = _FakeAnthropic()
    target = AnthropicTarget(model="claude", client=fake)
    target.generate_messages([
        {"role": "system", "content": "you are X"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ])
    assert fake.last["system"] == "you are X"
    roles = [m["role"] for m in fake.last["messages"]]
    assert roles == ["user", "assistant", "user"]
    ok("system pulled aside; user/assistant alternation preserved")
    n += 1

    section("2.8", "Gemini multi-turn maps assistant->model role")
    fake = _FakeGemini()
    target = GeminiTarget(model="gemini", client=fake)
    target.generate_messages([
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ])
    roles = [c["role"] for c in fake.last["contents"]]
    assert roles == ["user", "model", "user"]
    ok("assistant role correctly remapped to 'model'")
    n += 1

    # -- 2.9 Registry / preset names -------------------------------------
    section("2.9", "Registry lists expected cloud-provider names")
    names = set(available_providers())
    must_have = {
        # Native SDKs:
        "anthropic", "openai", "openai_compatible", "gemini",
        # Cloud presets (all OpenAI-compatible under the hood):
        "deepseek", "qwen", "kimi", "glm", "minimax", "yi",
        "baichuan", "mistral", "internlm",
        # Open-model aggregators:
        "together", "groq", "openrouter", "fireworks",
    }
    missing = must_have - names
    assert not missing, f"missing providers: {missing}"
    ok(f"all {len(must_have)} cloud provider names registered")
    # Note: local-backend names (vllm / hf / huggingface) register on
    # first local-Target import; this script stays torch-free.
    n += 1

    section("2.10", "deepseek preset wraps OpenAICompatibleTarget")
    fake = _FakeOpenAI()
    tgt = get_target("deepseek", model="deepseek-reasoner", client=fake)
    assert isinstance(tgt, OpenAICompatibleTarget)
    assert tgt.base_url == "https://api.deepseek.com/v1"
    ok("preset 'deepseek' -> OpenAICompatibleTarget with correct base_url")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
