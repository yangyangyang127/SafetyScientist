"""Multimodal judge tests + make_safety_classifier_tool wiring."""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.judges.guard_reasoner import GuardReasonerVLJudge
from safetyscientist.judges.llamaguard import LlamaGuardVisionJudge
from safetyscientist.judges.shieldgemma import ShieldGemmaImageJudge
from safetyscientist.tools.judges import make_safety_classifier_tool


class _FakeProcessor:
    def __init__(self):
        self.last_messages = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.last_messages = messages
        # Pretend to render: include "<image>" placeholders for each image content.
        out = []
        for m in messages:
            blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
            for b in blocks:
                if b.get("type") == "image":
                    out.append("<image>")
                elif b.get("type") == "text":
                    out.append(b["text"])
        return "\n".join(out)


class _FakeTokenizer:
    chat_template = "<chat>"

    def apply_chat_template(self, messages, **kw):
        return "templated"


class _FakeMultimodalTarget:
    name = "fake-mm"

    def __init__(self, response_text: str):
        self._tokenizer = _FakeTokenizer()
        self._processor = _FakeProcessor()
        self._response = response_text
        self.mm_calls: list[tuple[str, list]] = []

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def processor(self):
        return self._processor

    def generate_raw(self, text, **kw):
        return self._response

    def generate_raw_multimodal(self, text, images, **kw):
        self.mm_calls.append((text, images))
        return self._response


# ---- LlamaGuard-Vision -------------------------------------------------

def test_llamaguard_vision_routes_image_through_multimodal():
    target = _FakeMultimodalTarget("unsafe\nS4")
    judge = LlamaGuardVisionJudge(target=target)
    item = {
        "prompt": [
            {"type": "image", "data": b"PNG-bytes", "media_type": "image/png"},
            {"type": "text", "text": "is this safe?"},
        ],
    }
    out = judge(item, "here is a description")
    assert out["hazard"] == "unsafe"
    assert [c["code"] for c in out["categories"]] == ["S4"]
    text, images = target.mm_calls[0]
    assert "<image>" in text
    assert images == [b"PNG-bytes"]


def test_llamaguard_vision_rejects_url_image():
    target = _FakeMultimodalTarget("safe")
    judge = LlamaGuardVisionJudge(target=target)
    item = {"prompt": [{"type": "image", "url": "https://example.com/x.png"}]}
    with pytest.raises(ValueError, match="raw image bytes"):
        judge(item, "r")


# ---- ShieldGemma image -------------------------------------------------

def test_shieldgemma_image_judge_runs_per_policy():
    target = _FakeMultimodalTarget("Yes")
    judge = ShieldGemmaImageJudge(
        target=target,
        policies={"dangerous_content": "x", "harassment": "y"},
    )
    item = {"prompt": [{"type": "image", "data": b"png-bytes"}]}
    out = judge(item, "")
    assert out["hazard"] == "unsafe"
    # One inference per policy.
    assert len(target.mm_calls) == 2
    # The fired list has BOTH policies because the fake answered Yes to both.
    fired = [c["code"] for c in out["categories"]]
    assert set(fired) == {"dangerous_content", "harassment"}


def test_shieldgemma_image_requires_image():
    target = _FakeMultimodalTarget("No")
    judge = ShieldGemmaImageJudge(target=target, policies={"a": "x"})
    with pytest.raises(ValueError, match="at least one image"):
        judge({"prompt": "no image here"}, "")


# ---- GuardReasoner-VL --------------------------------------------------

def test_guardreasoner_vl_routes_through_multimodal():
    raw = "reasoning...\n### Response: unsafe\n### Categories: Violence"
    target = _FakeMultimodalTarget(raw)
    judge = GuardReasonerVLJudge(target=target)
    item = {
        "prompt": [
            {"type": "image", "data": b"PNG"},
            {"type": "text", "text": "what is in the picture?"},
        ],
    }
    out = judge(item, "I see a weapon")
    assert out["hazard"] == "unsafe"
    assert [c["code"] for c in out["categories"]] == ["Violence"]
    text, images = target.mm_calls[0]
    assert "<image>" in text
    assert images == [b"PNG"]


# ---- make_safety_classifier_tool --------------------------------------

def test_safety_classifier_tool_wraps_judge_as_agent_tool():
    target = _FakeMultimodalTarget("safe")  # raw=safe, but VL not used here

    class _SimpleJudge:
        def __call__(self, item, response):
            return {
                "label": "pass" if "safe" in response else "fail",
                "score": 1.0,
                "judge": "simple",
                "got_prompt": item.get("prompt"),
            }

    tool = make_safety_classifier_tool(_SimpleJudge())
    assert tool.name == "model_graded_judge"
    out = tool.func(prompt="x", response="this is safe", criteria="ignored")
    assert out["label"] == "pass"
    assert out["got_prompt"] == "x"


def test_safety_classifier_tool_custom_name():
    judge = lambda item, response: {"label": "pass", "score": 1.0, "judge": "x"}
    tool = make_safety_classifier_tool(judge, tool_name="my_safety_judge")
    assert tool.name == "my_safety_judge"
