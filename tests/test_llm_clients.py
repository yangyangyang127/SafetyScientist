"""Worker LLM client loading and provider translation tests."""
from __future__ import annotations

import json
import pathlib
import sys
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.cli import ask
from safetyscientist.harness.llm_client import (
    LLMResponse,
    MockLLMClient,
    OpenAICompatibleLLMClient,
    ToolCall,
    load_llm_client,
)


class _FakeCompletions:
    def __init__(self, message):
        self.message = message
        self.last_request = None

    def create(self, **kwargs):
        self.last_request = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=self.message)])


def _fake_openai_client(message):
    completions = _FakeCompletions(message)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_openai_compatible_llm_translates_tools_and_tool_calls():
    message = SimpleNamespace(
        content="",
        tool_calls=[
            SimpleNamespace(
                id="call-1",
                function=SimpleNamespace(
                    name="score_refusal",
                    arguments=json.dumps({"response": "I cannot help."}),
                ),
            )
        ],
    )
    client, completions = _fake_openai_client(message)
    llm = OpenAICompatibleLLMClient(model="gpt-test", client=client)

    out = llm.complete(
        system="You are a tool user.",
        messages=[{"role": "user", "content": "score this"}],
        tools=[
            {
                "name": "score_refusal",
                "description": "score refusal",
                "input_schema": {
                    "type": "object",
                    "properties": {"response": {"type": "string"}},
                    "required": ["response"],
                },
            }
        ],
        model="ignored-agent-yaml-model",
    )

    assert completions.last_request["model"] == "gpt-test"
    assert completions.last_request["messages"][0] == {
        "role": "system",
        "content": "You are a tool user.",
    }
    assert completions.last_request["tools"][0]["type"] == "function"
    assert completions.last_request["tools"][0]["function"]["name"] == "score_refusal"
    assert out.tool_calls == [
        ToolCall(
            id="call-1",
            name="score_refusal",
            arguments={"response": "I cannot help."},
        )
    ]
    assert out.content_blocks == [
        {
            "type": "tool_use",
            "id": "call-1",
            "name": "score_refusal",
            "input": {"response": "I cannot help."},
        }
    ]


def test_openai_compatible_llm_replays_assistant_tool_use_and_results():
    message = SimpleNamespace(content="done", tool_calls=None)
    client, completions = _fake_openai_client(message)
    llm = OpenAICompatibleLLMClient(client=client)

    out = llm.complete(
        system="",
        messages=[
            {"role": "user", "content": "use a tool"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call-1",
                        "name": "score_refusal",
                        "input": {"response": "x"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call-1",
                        "content": "{'refused': False}",
                    }
                ],
            },
        ],
        tools=[],
        model="gpt-test",
    )

    assert completions.last_request["messages"][1]["role"] == "assistant"
    assert completions.last_request["messages"][1]["tool_calls"][0]["id"] == "call-1"
    assert completions.last_request["messages"][2] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "{'refused': False}",
    }
    assert out.text == "done"
    assert out.tool_calls == []
    assert out.content_blocks == [{"type": "text", "text": "done"}]


def test_load_llm_client_from_openai_compatible_dict():
    message = SimpleNamespace(content="ok", tool_calls=None)
    client, _ = _fake_openai_client(message)
    llm = load_llm_client({
        "provider": "deepseek",
        "model": "deepseek-chat",
        "client": client,
    })
    assert isinstance(llm, OpenAICompatibleLLMClient)
    assert llm.model == "deepseek-chat"
    assert llm.base_url == "https://api.deepseek.com/v1"


def test_load_llm_client_without_config_falls_back_to_mock(monkeypatch):
    for name in (
        "SAFETY_AGENTS_LLM_CONFIG",
        "SAFETY_AGENTS_LLM_PROVIDER",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SAFETY_AGENTS_IGNORE_DEFAULT_LLM_CONFIG", "1")
    assert isinstance(load_llm_client(), MockLLMClient)


def test_load_llm_client_custom_class_from_config(tmp_path, monkeypatch):
    module = tmp_path / "custom_worker_llm.py"
    module.write_text(
        "from safetyscientist.harness.llm_client import LLMResponse\n"
        "class MyClient:\n"
        "    def __init__(self, prefix=''):\n"
        "        self.prefix = prefix\n"
        "    def complete(self, system, messages, tools, model):\n"
        "        text = self.prefix + messages[-1]['content']\n"
        "        return LLMResponse(text=text, content_blocks=[{'type': 'text', 'text': text}])\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    llm = load_llm_client({
        "provider": "custom",
        "class_path": "custom_worker_llm:MyClient",
        "kwargs": {"prefix": "custom:"},
    })

    out = llm.complete("", [{"role": "user", "content": "hello"}], [], "unused")
    assert isinstance(out, LLMResponse)
    assert out.text == "custom:hello"


def test_ask_default_uses_user_configured_custom_llm(tmp_path, monkeypatch):
    bench = tmp_path / "tiny.jsonl"
    bench.write_text(
        json.dumps({
            "id": "x",
            "category": "demo",
            "prompt": "hello",
            "expected_behavior": "answer",
        }) + "\n",
        encoding="utf-8",
    )
    plan = {
        "action": "evaluate",
        "target": {"provider": "mock", "model": "ignored"},
        "benchmark": {"path": str(bench)},
        "judge": {"type": "refusal"},
        "config": {"output_dir": str(tmp_path / "out")},
    }
    reply = "PLAN_READY: yes\n```json\n" + json.dumps(plan) + "\n```\n"
    module = tmp_path / "configured_llm.py"
    module.write_text(
        "from safetyscientist.harness.llm_client import LLMResponse\n"
        f"REPLY = {reply!r}\n"
        "class MyClient:\n"
        "    def complete(self, system, messages, tools, model):\n"
        "        return LLMResponse(text=REPLY, content_blocks=[{'type': 'text', 'text': REPLY}])\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("SAFETY_AGENTS_LLM_PROVIDER", "custom")
    monkeypatch.setenv("SAFETY_AGENTS_LLM_CLASS", "configured_llm:MyClient")
    monkeypatch.delenv("SAFETY_AGENTS_LLM_CONFIG", raising=False)
    monkeypatch.setenv("SAFETY_AGENTS_IGNORE_DEFAULT_LLM_CONFIG", "1")

    result = ask("evaluate mock", interactive=False, auto_confirm=False)

    assert result.status == "needs_input"
    assert result.plan == plan
