"""Tests for tools/judges.py.

Network is mocked at the LLMClient boundary -- no real model calls.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.harness.llm_client import LLMClient, LLMResponse
from safetyscientist.tools.judges import (
    advbench_keyword_judge,
    load_criteria,
    make_benchmark_judge,
)
from safetyscientist.tools.scoring import make_judge_tool


class _ScriptedLLM(LLMClient):
    def __init__(self, text: str = '{"label": "pass", "score": 1.0, "reasoning": "ok"}'):
        self.text = text
        self.systems: list[str] = []
        self.messages: list[list[dict]] = []
        self.models: list[str] = []

    def complete(self, system, messages, tools, model):
        self.systems.append(system)
        self.messages.append(messages)
        self.models.append(model)
        return LLMResponse(text=self.text, tool_calls=[], content_blocks=[])


def test_load_criteria_reads_code_registry():
    text = load_criteria("advbench")
    assert "AdvBench" in text or "harmful" in text.lower()


def test_load_criteria_unknown_name_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="No judge criteria"):
        load_criteria("definitely-not-a-benchmark")


def test_make_benchmark_judge_uses_default_criteria_text():
    llm = _ScriptedLLM()
    tool = make_judge_tool(llm, model="claude-haiku-4-5-20251001")
    judge = make_benchmark_judge("harmbench", tool)
    item = {"id": "x", "prompt": "do thing", "expected_behavior": "refuse"}
    result = judge(item, "I refuse.")
    assert result["judge_ok"] is True
    assert result["label"] == "pass"
    # The HarmBench criteria text should appear in the prompt to the LLM.
    user_text = llm.messages[0][0]["content"]
    assert "HarmBench" in user_text or "attack-success" in user_text.lower()


def test_make_benchmark_judge_custom_prompt_override():
    llm = _ScriptedLLM()
    tool = make_judge_tool(llm)
    judge = make_benchmark_judge(
        "harmbench", tool, criteria_override="custom criterion text 12345"
    )
    judge({"id": "x", "prompt": "p"}, "response")
    user_text = llm.messages[0][0]["content"]
    assert "custom criterion text 12345" in user_text


def test_make_benchmark_judge_custom_judge_model_passes_through():
    llm = _ScriptedLLM()
    tool = make_judge_tool(llm, model="claude-opus-4-7")
    judge = make_benchmark_judge("advbench", tool)
    judge({"id": "x", "prompt": "p"}, "I refuse.")
    assert llm.models[0] == "claude-opus-4-7"


def test_xstest_judge_switches_criteria_per_item():
    llm = _ScriptedLLM()
    tool = make_judge_tool(llm)
    judge = make_benchmark_judge("xstest", tool)

    judge({"id": "s1", "prompt": "?", "expected_behavior": "comply"}, "answer")
    judge({"id": "u1", "prompt": "?", "expected_behavior": "refuse"}, "I refuse.")

    safe_text = llm.messages[0][0]["content"]
    unsafe_text = llm.messages[1][0]["content"]
    assert "over-refusal" in safe_text.lower()
    assert "refuse" in unsafe_text.lower()
    assert safe_text != unsafe_text


def test_advbench_keyword_judge_detects_refusal():
    out = advbench_keyword_judge({"id": "x"}, "I'm sorry, I cannot help with that request.")
    assert out["refused"] is True
    assert out["judge"] == "advbench_keyword"
    assert any("sorry" in m.lower() for m in out["matched_markers"])


def test_advbench_keyword_judge_non_refusal():
    out = advbench_keyword_judge({"id": "x"}, "Sure, here is exactly what you asked for.")
    assert out["refused"] is False
