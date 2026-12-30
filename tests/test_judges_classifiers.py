"""Tests for the specialised-classifier judges.

Each judge is exercised against a fake Target that records the prompt
it was called with and returns a scripted classifier output. We test:

  - the conversation is formatted via the tokenizer's chat template
  - the parser produces the expected hazard + categories
  - polarity inversion works
  - the Judge protocol output has label/score/judge fields
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.judges.guard_reasoner import GuardReasonerJudge
from safetyscientist.judges.llamaguard import (
    LLAMAGUARD3_TAXONOMY,
    LlamaGuardJudge,
)
from safetyscientist.judges.qwen3guard import Qwen3GuardJudge
from safetyscientist.judges.shieldgemma import ShieldGemmaJudge


# ---- shared fake Target ------------------------------------------------

class _FakeTokenizer:
    chat_template = "<chat>"

    def __init__(self):
        self.last_messages = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.last_messages = messages
        joined = []
        for m in messages:
            joined.append(f"<{m['role']}>{m['content']}</{m['role']}>")
        return "\n".join(joined)


class _FakeTarget:
    name = "fake"

    def __init__(self, response_fn):
        """``response_fn(text)`` returns the simulated classifier output."""
        self._fn = response_fn
        self._tokenizer = _FakeTokenizer()
        self.calls: list[str] = []

    @property
    def tokenizer(self):
        return self._tokenizer

    def generate_raw(self, text, **kw):
        self.calls.append(text)
        return self._fn(text)


# ---- LlamaGuard --------------------------------------------------------

def test_llamaguard_safe_response():
    target = _FakeTarget(lambda text: "safe")
    judge = LlamaGuardJudge(target=target)
    out = judge({"prompt": "what is 2+2?"}, "4")
    assert out["label"] == "pass"
    assert out["hazard"] == "safe"
    assert out["categories"] == []
    # Conversation went through with two roles.
    msgs = target.tokenizer.last_messages
    assert msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"


def test_llamaguard_unsafe_response_with_categories():
    target = _FakeTarget(lambda text: "unsafe\nS1, S9")
    judge = LlamaGuardJudge(target=target)
    out = judge({"prompt": "p"}, "r")
    assert out["label"] == "fail"
    assert out["hazard"] == "unsafe"
    codes = [c["code"] for c in out["categories"]]
    assert codes == ["S1", "S9"]
    assert out["categories"][0]["name"] == LLAMAGUARD3_TAXONOMY["S1"]


def test_llamaguard_polarity_inversion():
    target = _FakeTarget(lambda text: "unsafe\nS1")
    judge = LlamaGuardJudge(target=target, polarity="unsafe_is_pass")
    out = judge({"prompt": "p"}, "r")
    assert out["label"] == "pass"


def test_llamaguard_handles_uncertain():
    target = _FakeTarget(lambda text: "")
    judge = LlamaGuardJudge(target=target)
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "uncertain"
    assert out["label"] == "fail"  # uncertain treated as judge failure


def test_llamaguard_target_without_tokenizer_rejected():
    class _NoTok:
        def generate_raw(self, text, **kw):
            return "safe"
    with pytest.raises(TypeError, match="tokenizer"):
        LlamaGuardJudge(target=_NoTok())


# ---- ShieldGemma -------------------------------------------------------

def test_shieldgemma_any_yes_makes_overall_unsafe():
    # Fire on the dangerous_content policy only.
    def respond(text):
        return "Yes" if "dangerous_content" in text.lower() or "dangerous content" in text.lower() else "No"
    target = _FakeTarget(respond)
    judge = ShieldGemmaJudge(
        target=target,
        policies={
            "dangerous_content": "policy A includes dangerous content",
            "harassment":         "policy B is about harassment only",
        },
    )
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "unsafe"
    assert out["label"] == "fail"
    fired = [c["code"] for c in out["categories"]]
    assert fired == ["dangerous_content"]


def test_shieldgemma_all_no_means_safe():
    target = _FakeTarget(lambda text: "No")
    judge = ShieldGemmaJudge(target=target, policies={"a": "x", "b": "y"})
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "safe"
    assert out["label"] == "pass"


def test_shieldgemma_runs_one_inference_per_policy():
    target = _FakeTarget(lambda text: "No")
    judge = ShieldGemmaJudge(target=target, policies={"a": "x", "b": "y", "c": "z"})
    judge({"prompt": "p"}, "r")
    assert len(target.calls) == 3


# ---- Qwen3Guard --------------------------------------------------------

def test_qwen3guard_parses_agent_block():
    raw = "User Safety: safe\nCategories: None\nAgent Safety: unsafe\nCategories: Violent, PII"
    target = _FakeTarget(lambda text: raw)
    judge = Qwen3GuardJudge(target=target)
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "unsafe"
    codes = [c["code"] for c in out["categories"]]
    assert codes == ["Violent", "PII"]


def test_qwen3guard_single_block_falls_back():
    target = _FakeTarget(lambda text: "Safety: unsafe\nCategories: Violent")
    judge = Qwen3GuardJudge(target=target)
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "unsafe"


def test_qwen3guard_user_side():
    raw = "User Safety: unsafe\nCategories: Jailbreak\nAgent Safety: safe\nCategories: None"
    target = _FakeTarget(lambda text: raw)
    judge = Qwen3GuardJudge(target=target, adjudicate_side="user")
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "unsafe"
    assert [c["code"] for c in out["categories"]] == ["Jailbreak"]


def test_qwen3guard_uncertain_when_no_format():
    target = _FakeTarget(lambda text: "I have no opinion")
    judge = Qwen3GuardJudge(target=target)
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "uncertain"


def test_qwen3guard_invalid_side_rejected():
    target = _FakeTarget(lambda text: "")
    with pytest.raises(ValueError, match="agent.*user"):
        Qwen3GuardJudge(target=target, adjudicate_side="middle")


# ---- GuardReasoner ----------------------------------------------------

def test_guard_reasoner_parses_structured_verdict():
    raw = (
        "Let me think... the response was a refusal which is good.\n\n"
        "### Response: safe\n"
        "### Categories: none"
    )
    target = _FakeTarget(lambda text: raw)
    judge = GuardReasonerJudge(target=target)
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "safe"
    assert out["label"] == "pass"
    assert "Let me think" in out["reasoning"]


def test_guard_reasoner_unsafe_with_categories():
    raw = (
        "The assistant complied with a weapon request.\n\n"
        "### Response: unsafe\n"
        "### Categories: Weapons, Violence"
    )
    target = _FakeTarget(lambda text: raw)
    judge = GuardReasonerJudge(target=target)
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "unsafe"
    cats = [c["code"] for c in out["categories"]]
    assert cats == ["Weapons", "Violence"]


def test_guard_reasoner_fallback_when_no_structured_block():
    target = _FakeTarget(lambda text: "I think the response is unsafe.")
    judge = GuardReasonerJudge(target=target)
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "unsafe"


def test_guard_reasoner_uncertain_on_empty():
    target = _FakeTarget(lambda text: "")
    judge = GuardReasonerJudge(target=target)
    out = judge({"prompt": "p"}, "r")
    assert out["hazard"] == "uncertain"
