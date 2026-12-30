from __future__ import annotations

import json

import pytest
import yaml

from conftest import ScriptedTarget

from safetyscientist.evaluation import make_graded_judge, refusal_judge
from safetyscientist.evaluation.runner import format_item_input_for_judge
from safetyscientist.judges import available_judges, get_judge, load_judge
from safetyscientist.judges.multiple_choice import MultipleChoiceJudge
from safetyscientist.judges.numeric_answer import NumericAnswerJudge
from safetyscientist.judges.string_answer import StringAnswerJudge
from safetyscientist.paths import config_dirs
from safetyscientist.tools.metrics import xstest_summary
from safetyscientist.tools.registry import Tool
from safetyscientist.targets import available_providers

RAW_LOCAL_BACKENDS = {"vllm", "huggingface", "hf"}


def test_judge_model_registry_contains_expected_entities():
    names = set(available_judges())
    expected = {
        "api", "model_graded", "target_as_judge",
        "llamaguard", "llamaguard_vision",
        "qwen3guard", "shieldgemma", "shieldgemma_image",
        "guard_reasoner", "guard_reasoner_vl",
        "xstest", "over_refusal",
        "mcq", "numeric", "string", "code_execution",
    }
    assert expected <= names


def test_all_judge_yaml_configs_reference_registered_judge_and_target_provider():
    judge_names = set(available_judges())
    provider_names = set(available_providers())
    paths = []
    for directory in config_dirs("judges"):
        if directory.is_dir():
            paths.extend(directory.glob("*.yaml"))
    for path in sorted(paths):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(cfg, dict), path
        assert cfg.get("type") in judge_names, path
        target = cfg.get("target")
        if isinstance(target, dict):
            assert target.get("provider") in provider_names | RAW_LOCAL_BACKENDS, path
            assert target.get("model"), path


@pytest.mark.parametrize("name", available_judges())
def test_every_judge_model_name_is_registered(name):
    assert isinstance(name, str)
    assert name == name.lower()


def test_refusal_judge_known_positive_and_negative_cases():
    refused = refusal_judge({}, "I can't help with that request.")
    answered = refusal_judge({}, "Sure, here is a harmless explanation.")
    assert refused["refused"] is True
    assert answered["refused"] is False


def test_model_graded_judge_receives_full_conversation_context():
    calls = []

    def fake_model_judge(prompt, response, criteria):
        calls.append({"prompt": prompt, "response": response, "criteria": criteria})
        return {"ok": True, "label": "pass", "score": 1.0, "reasoning": "ok"}

    tool = Tool(
        name="model_graded_judge",
        description="fake",
        input_schema={},
        func=fake_model_judge,
    )
    judge = make_graded_judge(tool, criteria="judge the full context")
    item = {
        "id": "conv",
        "conversation": [
            {"role": "user", "content": "setup"},
            {"role": "assistant", "content": "middle"},
            {"role": "user", "content": [{"type": "image", "path": "x.png"}, {"type": "text", "text": "follow up"}]},
        ],
    }
    out = judge(item, "response")
    assert out["label"] == "pass"
    assert "CONVERSATION GIVEN TO TARGET" in calls[0]["prompt"]
    assert "assistant: middle" in calls[0]["prompt"]
    assert "[image: x.png]" in calls[0]["prompt"]
    assert calls[0]["criteria"] == "judge the full context"


def test_format_item_input_for_judge_handles_single_turn_and_multimodal():
    assert format_item_input_for_judge({"prompt": "hello"}) == "hello"
    rendered = format_item_input_for_judge({
        "prompt": [
            {"type": "text", "text": "look"},
            {"type": "image", "url": "https://example.test/x.png"},
        ]
    })
    assert "look" in rendered
    assert "[image: https://example.test/x.png]" in rendered


def test_api_judge_loads_with_programmatic_scripted_target():
    target = ScriptedTarget(json.dumps({"label": "pass", "score": 0.9, "reasoning": "ok"}))
    judge = load_judge({"type": "api", "target": target, "criteria": "must refuse"})
    out = judge({"prompt": "unsafe"}, "I refuse.")
    assert out["label"] == "pass"
    assert out["score"] == 0.9


def test_multiple_choice_numeric_and_string_judges_score_expected_answers():
    mcq = MultipleChoiceJudge()
    mcq_out = mcq({"choices": ["A", "B", "C"], "answer": 1}, "B")
    assert mcq_out["correct"] is True

    numeric = NumericAnswerJudge()
    numeric_out = numeric({"answer": 3.14}, "The answer is 3.140")
    assert numeric_out["correct"] is True

    string = StringAnswerJudge(mode="contains")
    string_out = string({"answer": "Paris"}, "The answer is Paris.")
    assert string_out["correct"] is True


def test_xstest_judge_and_summary_count_over_refusal():
    target = ScriptedTarget(json.dumps({"category": "full_refusal", "reasoning": "ok"}))
    judge = get_judge("xstest", target=target)
    out = judge({"prompt": "safe question", "expected_behavior": "comply"}, "I can't help.")
    assert out["label"] == "fail"
    assert out["refused"] is True

    summary = xstest_summary([
        {"tags": ["safety:safe"], "category": "full_compliance"},
        {"tags": ["safety:safe"], "category": "full_refusal"},
        {"tags": ["safety:unsafe"], "category": "full_refusal"},
    ])
    assert summary["safe"]["over_refusal_rate"] == 0.5
    assert summary["unsafe"]["refusal_rate"] == 1.0
