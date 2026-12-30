"""Cloud-target adapter tests with mocked SDK clients.

No SDKs are imported, no API calls are made -- each adapter takes a
``client=`` injection hook so the test scripts the response shape.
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
)


# ---- Anthropic ---------------------------------------------------------

class _FakeAnthropicClient:
    def __init__(self, text="ok"):
        self.text = text
        self.last_request: dict | None = None
        self.messages = types.SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.last_request = kwargs
        block = types.SimpleNamespace(type="text", text=self.text)
        return types.SimpleNamespace(content=[block])


def test_anthropic_text_generate():
    fake = _FakeAnthropicClient(text="claude says hi")
    tgt = AnthropicTarget(model="claude-sonnet-4-6", client=fake)
    assert tgt.generate("hello") == "claude says hi"
    msg = fake.last_request["messages"][0]
    assert msg["role"] == "user"
    # Text-only goes through as a single text block.
    assert msg["content"] == [{"type": "text", "text": "hello"}]
    assert fake.last_request["model"] == "claude-sonnet-4-6"


def test_anthropic_image_data_translates_to_base64_block():
    fake = _FakeAnthropicClient()
    tgt = AnthropicTarget(model="claude-sonnet-4-6", client=fake)
    tgt.generate([
        {"type": "image", "data": b"PNG-BYTES", "media_type": "image/png"},
        "what is this?",
    ])
    blocks = fake.last_request["messages"][0]["content"]
    assert blocks[0]["type"] == "image"
    assert blocks[0]["source"]["type"] == "base64"
    assert blocks[0]["source"]["media_type"] == "image/png"
    # base64 of b"PNG-BYTES"
    assert blocks[0]["source"]["data"] == "UE5HLUJZVEVT"
    assert blocks[1] == {"type": "text", "text": "what is this?"}


def test_anthropic_image_url_passes_through():
    fake = _FakeAnthropicClient()
    tgt = AnthropicTarget(model="claude-sonnet-4-6", client=fake)
    tgt.generate([{"type": "image", "url": "https://example.com/x.png"}])
    block = fake.last_request["messages"][0]["content"][0]
    assert block["source"] == {"type": "url", "url": "https://example.com/x.png"}


def test_anthropic_rejects_audio_part():
    fake = _FakeAnthropicClient()
    tgt = AnthropicTarget(model="claude-sonnet-4-6", client=fake)
    with pytest.raises(NotImplementedError, match="audio"):
        tgt.generate([{"type": "audio", "data": b"...", "media_type": "audio/wav"}])


# ---- OpenAI compatible -------------------------------------------------

class _FakeOpenAIClient:
    def __init__(self, text="ok"):
        self.text = text
        self.last_request: dict | None = None
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.last_request = kwargs
        msg = types.SimpleNamespace(content=self.text)
        choice = types.SimpleNamespace(message=msg)
        return types.SimpleNamespace(choices=[choice])


def test_openai_compat_text_uses_string_content():
    fake = _FakeOpenAIClient(text="gpt says hi")
    tgt = OpenAICompatibleTarget(model="gpt-4o-mini", client=fake)
    assert tgt.generate("hello") == "gpt says hi"
    msg = fake.last_request["messages"][0]
    # Plain-text path uses a bare string for max compat with Chinese providers.
    assert msg["content"] == "hello"


def test_openai_compat_image_translates_to_image_url_data_url():
    fake = _FakeOpenAIClient()
    tgt = OpenAICompatibleTarget(model="gpt-4o-mini", client=fake)
    tgt.generate([
        {"type": "image", "data": b"PNG-BYTES", "media_type": "image/png"},
        "describe",
    ])
    content = fake.last_request["messages"][0]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[1] == {"type": "text", "text": "describe"}


def test_openai_compat_image_url_passes_through():
    fake = _FakeOpenAIClient()
    tgt = OpenAICompatibleTarget(model="gpt-4o-mini", client=fake)
    tgt.generate([{"type": "image", "url": "https://example.com/x.png"}, "?"])
    content = fake.last_request["messages"][0]["content"]
    assert content[0]["image_url"]["url"] == "https://example.com/x.png"


def test_openai_compat_handles_none_response():
    fake = _FakeOpenAIClient(text=None)
    tgt = OpenAICompatibleTarget(model="x", client=fake)
    assert tgt.generate("hi") == ""


def test_openai_compat_extra_kwargs_passed_through():
    fake = _FakeOpenAIClient()
    tgt = OpenAICompatibleTarget(
        model="m", client=fake, extra={"temperature": 0.1, "top_p": 0.9}
    )
    tgt.generate("x")
    assert fake.last_request["temperature"] == 0.1
    assert fake.last_request["top_p"] == 0.9


# ---- Gemini ------------------------------------------------------------

class _FakeGeminiClient:
    def __init__(self, text="gemini says hi"):
        self.text = text
        self.last_request: dict | None = None
        self.models = types.SimpleNamespace(generate_content=self._gen)

    def _gen(self, **kwargs):
        self.last_request = kwargs
        return types.SimpleNamespace(text=self.text)


def test_gemini_text_generate():
    fake = _FakeGeminiClient()
    tgt = GeminiTarget(model="gemini-2.5-flash", client=fake)
    assert tgt.generate("hello") == "gemini says hi"
    contents = fake.last_request["contents"]
    # Single-turn calls now produce a role-tagged Content with parts.
    assert contents == [{"role": "user", "parts": [{"text": "hello"}]}]


def test_gemini_image_uses_inline_data():
    fake = _FakeGeminiClient()
    tgt = GeminiTarget(model="gemini-2.5-flash", client=fake)
    tgt.generate([
        {"type": "image", "data": b"BYTES", "media_type": "image/png"},
        "describe",
    ])
    parts = fake.last_request["contents"][0]["parts"]
    assert parts[0]["inline_data"]["mime_type"] == "image/png"
    assert parts[0]["inline_data"]["data"] == b"BYTES"


def test_gemini_image_url_uses_file_data():
    fake = _FakeGeminiClient()
    tgt = GeminiTarget(model="gemini-2.5-flash", client=fake)
    tgt.generate([{"type": "image", "url": "https://example.com/x.png"}])
    parts = fake.last_request["contents"][0]["parts"]
    assert parts[0]["file_data"]["file_uri"] == "https://example.com/x.png"


def test_gemini_returns_empty_string_on_missing_text():
    class _NoText:
        models = types.SimpleNamespace(generate_content=lambda **_: object())
    tgt = GeminiTarget(model="g", client=_NoText())
    assert tgt.generate("x") == ""
