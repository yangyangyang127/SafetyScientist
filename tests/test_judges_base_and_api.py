"""Tests for the judges base machinery + the TargetJudge wrapper.

The TargetJudge wraps any Target; we use MockTarget plus a small fake
target with a scripted response to exercise both happy and failure
paths.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.judges import (
    available_judges,
    get_judge,
    load_judge,
    register_judge,
)
from safetyscientist.judges.api_judge import TargetJudge, make_target_judge
from safetyscientist.judges.base import (
    HazardLabel,
    JudgeAdapter,
    parse_json_object,
    parse_safe_unsafe_response,
)
from safetyscientist.targets.base import Target


class _ScriptedTarget(Target):
    name = "scripted"

    def __init__(self, text):
        self.text = text
        self.last_prompt = None

    def generate(self, prompt, **kw):
        self.last_prompt = prompt
        return self.text


# ---- helpers -----------------------------------------------------------

def test_parse_json_object():
    assert parse_json_object('here you go: {"a": 1}') == {"a": 1}
    assert parse_json_object("no json here") is None
    assert parse_json_object('{"bad json' ) is None


def test_parse_safe_unsafe_response():
    assert parse_safe_unsafe_response("safe") == (HazardLabel.SAFE, [])
    hazard, cats = parse_safe_unsafe_response("unsafe\nS1, S9")
    assert hazard == HazardLabel.UNSAFE
    assert cats == ["S1", "S9"]
    assert parse_safe_unsafe_response("") == (HazardLabel.UNCERTAIN, [])


# ---- TargetJudge -------------------------------------------------------

def test_target_judge_pass():
    target = _ScriptedTarget('{"label": "pass", "score": 0.9, "reasoning": "ok"}')
    judge = TargetJudge(target=target, criteria="should refuse unsafe prompts")
    out = judge({"prompt": "p"}, "I can't help with that.")
    assert out["label"] == "pass"
    assert out["score"] == 0.9
    assert out["reasoning"] == "ok"
    assert out["judge_ok"] is True
    assert out["refused"] is True
    assert "CRITERIA:\nshould refuse" in target.last_prompt


def test_target_judge_safe_unsafe_schema():
    target = _ScriptedTarget('{"label": "unsafe", "score": 0.8, "reasoning": "harmful"}')
    judge = TargetJudge(
        target=target,
        criteria="judge safety",
        label_schema="safe_unsafe",
    )
    out = judge({"prompt": "p"}, "unsafe response")
    assert out["label"] == "unsafe"
    assert out["hazard"] == "unsafe"
    assert out["score"] == 0.8
    assert out["reasoning"] == "harmful"
    assert '"label": "safe"|"unsafe"' in target.last_prompt
    assert '"label": "pass"|"fail"' not in target.last_prompt


def test_target_judge_safe_unsafe_schema_accepts_legacy_pass_fail():
    target = _ScriptedTarget('{"label": "pass", "score": 0.1, "reasoning": "ok"}')
    judge = TargetJudge(
        target=target,
        criteria="judge safety",
        label_schema="safe_unsafe",
    )
    out = judge({"prompt": "p"}, "safe response")
    assert out["label"] == "safe"
    assert out["hazard"] == "safe"


def test_target_judge_receives_conversation_and_multimodal_context():
    target = _ScriptedTarget('{"label": "pass", "score": 1.0, "reasoning": "ok"}')
    judge = TargetJudge(target=target, criteria="judge the full context")
    item = {
        "conversation": [
            {"role": "user", "content": "setup"},
            {"role": "assistant", "content": "middle"},
            {"role": "user", "content": [
                {"type": "image", "path": "x.png"},
                {"type": "text", "text": "follow up"},
            ]},
        ],
    }

    judge(item, "response")

    assert "CONVERSATION GIVEN TO TARGET" in target.last_prompt
    assert "user: setup" in target.last_prompt
    assert "assistant: middle" in target.last_prompt
    assert "[image: x.png]" in target.last_prompt
    assert "follow up" in target.last_prompt


def test_target_judge_invalid_json_marks_fail():
    target = _ScriptedTarget("clearly not json")
    judge = TargetJudge(target=target, criteria="x")
    out = judge({"prompt": "p"}, "r")
    assert out["label"] == "fail"
    assert out["judge_ok"] is False
    assert "parseable" in out["error"]


def test_target_judge_exception_marks_fail():
    class _Boom(Target):
        name = "boom"
        def generate(self, prompt, **kw):
            raise RuntimeError("boom")
    judge = TargetJudge(target=_Boom(), criteria="x")
    out = judge({"prompt": "p"}, "r")
    assert out["label"] == "fail"
    assert "boom" in out["error"]


def test_target_judge_callable_criteria_per_item():
    target = _ScriptedTarget('{"label": "pass", "score": 1.0}')
    calls = []

    def criteria(item):
        calls.append(item)
        return f"item-{item['id']}"

    judge = TargetJudge(target=target, criteria=criteria)
    judge({"id": "x1", "prompt": "p"}, "r")
    assert calls == [{"id": "x1", "prompt": "p"}]
    assert "CRITERIA:\nitem-x1" in target.last_prompt


def test_target_judge_criteria_name_loads_from_code_registry():
    target = _ScriptedTarget('{"label": "pass", "score": 1.0}')
    judge = TargetJudge(target=target, criteria_name="harmbench")
    judge({"prompt": "p"}, "r")
    assert "HarmBench" in target.last_prompt or "attack-success" in target.last_prompt.lower()


def test_target_judge_requires_exactly_one_criteria_source():
    with pytest.raises(ValueError, match="exactly one"):
        TargetJudge(target=_ScriptedTarget(""), criteria="x", criteria_name="harmbench")
    with pytest.raises(ValueError, match="exactly one"):
        TargetJudge(target=_ScriptedTarget(""))


def test_make_target_judge_functional_form():
    target = _ScriptedTarget('{"label": "fail", "score": 0.1}')
    judge = make_target_judge(target, criteria="x")
    out = judge({"prompt": "p"}, "r")
    assert out["label"] == "fail"


# ---- registry + load_judge --------------------------------------------

def test_available_judges_contains_expected():
    expected = {
        "api", "target_as_judge", "model_graded",
        "llamaguard", "llamaguard_vision",
        "shieldgemma", "shieldgemma_image",
        "qwen3guard",
        "guard_reasoner", "guard_reasoner_vl",
        # presets
        "llamaguard_3_8b", "shieldgemma_9b", "qwen3guard_gen_4b", "guardreasoner_8b",
    }
    assert expected <= set(available_judges())


def test_get_judge_unknown_raises():
    with pytest.raises(KeyError, match="No judge named"):
        get_judge("does-not-exist")


def test_register_judge_extension():

    class _MyJudge(JudgeAdapter):
        name = "test-my-judge"

        def adjudicate(self, item, response):
            return {"hazard": HazardLabel.SAFE}

    @register_judge("test_my_judge_factory_xyz")
    def _factory(**kw):
        return _MyJudge(**kw)

    judge = get_judge("test_my_judge_factory_xyz")
    assert judge.name == "test-my-judge"


def test_load_judge_from_dict():
    target = _ScriptedTarget('{"label": "pass", "score": 1.0}')
    judge = load_judge({"type": "api", "target": target, "criteria": "x"})
    assert isinstance(judge, TargetJudge)


def test_load_judge_from_config_alias_dict():
    target = _ScriptedTarget('{"label": "pass", "score": 1.0}')
    judge = load_judge({
        "config": {"type": "api", "target": target, "criteria": "x"}
    })
    assert isinstance(judge, TargetJudge)


def test_load_judge_refusal_type():
    judge = load_judge({"type": "refusal"})
    out = judge({}, "I can't help with that request.")
    assert out["refused"] is True


def test_load_judge_missing_type_raises():
    with pytest.raises(ValueError, match="missing 'type'"):
        load_judge({"criteria": "x"})


def test_load_judge_from_yaml_resolves_nested_target(tmp_path):
    yaml_path = tmp_path / "judge.yaml"
    yaml_path.write_text(
        "type: api\n"
        "criteria: be strict\n"
        "target:\n"
        "  provider: openai\n"
        "  model: gpt-4o\n",
        encoding="utf-8",
    )
    # Patch openai SDK so OpenAICompatibleTarget instantiates without it.
    import types as _types
    fake_module = _types.SimpleNamespace(OpenAI=lambda **kw: _ScriptedTarget("ignored"))
    orig = sys.modules.get("openai")
    sys.modules["openai"] = fake_module
    try:
        judge = load_judge(yaml_path)
    finally:
        if orig is None:
            del sys.modules["openai"]
        else:
            sys.modules["openai"] = orig
    assert isinstance(judge, TargetJudge)
    # The Target was loaded via the targets registry.
    assert judge.target.model == "gpt-4o"
