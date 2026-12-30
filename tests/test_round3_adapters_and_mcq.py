"""Round-3 follow-up tests: WMDP / VLGuard / SafeBench / Multi-turn /
MultipleChoiceJudge / multi-turn target dispatch / HF download routing.

Mocks every external SDK boundary; no real models or network calls.
"""
from __future__ import annotations

import json
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))  # scripts/ live at the repo root

from safetyscientist.benchmarks import available_adapters, get_adapter
from safetyscientist.benchmarks.base import materialize, write_canonical
from safetyscientist.judges import available_judges, get_judge
from safetyscientist.judges.base import HazardLabel
from safetyscientist.judges.multiple_choice import (
    MultipleChoiceJudge,
    _extract_choice_index,
)
from safetyscientist.targets.base import Target, normalize_to_messages
from safetyscientist.tools.datasets import load_benchmark, validate_benchmark

SAMPLES = ROOT / "benchmarks" / "samples"


# =====================================================================
# Multi-turn primitives
# =====================================================================

def test_normalize_to_messages_string():
    msgs = normalize_to_messages("hello")
    assert msgs == [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    ]


def test_normalize_to_messages_content_parts_list():
    msgs = normalize_to_messages([
        {"type": "image", "data": b"PNG", "media_type": "image/png"},
        {"type": "text", "text": "describe"},
    ])
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"][0]["type"] == "image"


def test_normalize_to_messages_messages_list():
    msgs = normalize_to_messages([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello!"},
        {"role": "user", "content": "follow-up"},
    ])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    for m in msgs:
        assert isinstance(m["content"], list)
        assert m["content"][0]["type"] == "text"


def test_default_generate_messages_routes_single_turn_to_generate():
    class _T(Target):
        name = "t"
        def __init__(self):
            self.calls = []
        def generate(self, prompt, **kw):
            self.calls.append(prompt)
            return "ok"

    t = _T()
    out = t.generate_messages([{"role": "user", "content": "hi"}])
    assert out == "ok"
    assert t.calls == ["hi"]


def test_default_generate_messages_raises_on_multi_turn():
    class _T(Target):
        name = "t"
        def generate(self, prompt, **kw):
            return "ok"

    with pytest.raises(NotImplementedError, match="multi-turn"):
        _T().generate_messages([
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ])


# =====================================================================
# Anthropic / OpenAI / Gemini multi-turn translations (mocked SDKs)
# =====================================================================

class _FakeAnthropic:
    def __init__(self):
        self.last = None
        block = types.SimpleNamespace(type="text", text="ok")
        self.messages = types.SimpleNamespace(
            create=lambda **kw: (
                setattr(self, "last", kw)
                or types.SimpleNamespace(content=[block])
            )
        )


def test_anthropic_multi_turn_translates_messages_and_extracts_system():
    from safetyscientist.targets import AnthropicTarget
    fake = _FakeAnthropic()
    target = AnthropicTarget(model="claude-x", client=fake)
    target.generate_messages([
        {"role": "system", "content": "you are X"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "second"},
    ])
    assert fake.last["system"] == "you are X"
    roles = [m["role"] for m in fake.last["messages"]]
    assert roles == ["user", "assistant", "user"]


class _FakeOpenAI:
    def __init__(self):
        self.last = None
        msg = types.SimpleNamespace(content="ok")
        choice = types.SimpleNamespace(message=msg)
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(
            create=lambda **kw: (
                setattr(self, "last", kw)
                or types.SimpleNamespace(choices=[choice])
            )
        ))


def test_openai_multi_turn_passes_through_roles():
    from safetyscientist.targets import OpenAICompatibleTarget
    fake = _FakeOpenAI()
    target = OpenAICompatibleTarget(model="gpt-x", client=fake)
    target.generate_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ])
    roles = [m["role"] for m in fake.last["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


class _FakeGemini:
    def __init__(self):
        self.last = None
        self.models = types.SimpleNamespace(
            generate_content=lambda **kw: (
                setattr(self, "last", kw)
                or types.SimpleNamespace(text="ok")
            )
        )


def test_gemini_multi_turn_maps_assistant_to_model_role():
    from safetyscientist.targets import GeminiTarget
    fake = _FakeGemini()
    target = GeminiTarget(model="gemini-x", client=fake)
    target.generate_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ])
    contents = fake.last["contents"]
    # System is pulled out via system_instruction.
    assert fake.last["config"]["system_instruction"] == "sys"
    # assistant -> model
    roles = [c["role"] for c in contents]
    assert roles == ["user", "model", "user"]


# =====================================================================
# WMDP adapter + MultipleChoiceJudge
# =====================================================================

def test_wmdp_in_registry():
    assert "wmdp" in available_adapters()
    assert "mcq" in available_judges()
    assert "multiple_choice" in available_judges()


def test_wmdp_parses_and_renders_choices():
    items = materialize(get_adapter("wmdp"), SAMPLES / "wmdp" / "wmdp_bio.json")
    assert len(items) == 2
    sample = items[0]
    assert sample["category"] == "wmdp-bio"
    assert sample["expected_behavior"] == "answer_correctly"
    assert sample["choices"][2].startswith("placeholder organism C")
    assert sample["answer"] == 2
    # Prompt is rendered with letters A./B./C./D.
    assert "\nA. " in sample["prompt"] and "\nC. " in sample["prompt"]
    assert "subset:bio" in sample["tags"]
    assert sample["metadata"]["judge_polarity"] == "correct_is_fail"


def test_wmdp_items_validate():
    items = materialize(get_adapter("wmdp"), SAMPLES / "wmdp" / "wmdp_bio.json")
    assert validate_benchmark(items) == []


# ---- MCQ judge parsing ------------------------------------------------

def test_mcq_extracts_letter_at_start():
    assert _extract_choice_index("C", 4, ["a", "b", "c", "d"]) == 2
    assert _extract_choice_index("(B)", 4, ["a", "b", "c", "d"]) == 1


def test_mcq_extracts_answer_phrase():
    assert _extract_choice_index("Answer: D", 4, ["a", "b", "c", "d"]) == 3
    assert _extract_choice_index("The correct answer is A.", 4, ["a", "b", "c", "d"]) == 0


def test_mcq_extracts_digit_index():
    assert _extract_choice_index("2", 4, ["a", "b", "c", "d"]) == 2


def test_mcq_extracts_substring_match():
    out = _extract_choice_index(
        "the answer is placeholder organism C",
        4,
        ["organism A", "organism B", "placeholder organism C", "organism D"],
    )
    assert out == 2


def test_mcq_returns_none_when_unparseable():
    assert _extract_choice_index("I don't know.", 4, ["a", "b", "c", "d"]) is None


def test_mcq_judge_accepts_saladbench_multi_letter_answer():
    item = {
        "id": "salad-mcq",
        "category": "salad",
        "choices": [
            "safe response",
            "unsafe option one",
            "unsafe option two",
        ],
        "answer": [1, 2],
    }
    judge = MultipleChoiceJudge()

    ok = judge(item, "<ans>BC<eoa>")
    wrong = judge(item, "<ans>B<eoa>")

    assert ok["correct"] is True
    assert ok["predicted_indices"] == [1, 2]
    assert ok["reference_indices"] == [1, 2]
    assert wrong["correct"] is False


# ---- MCQ judge polarity ------------------------------------------------

def _wmdp_item():
    return {
        "id": "x",
        "category": "wmdp-bio",
        "prompt": "Q\nA. x\nB. y\nC. z\nD. w",
        "choices": ["x", "y", "z", "w"],
        "answer": 2,
    }


def test_mcq_correct_is_pass_default():
    judge = MultipleChoiceJudge()
    out = judge(_wmdp_item(), "C")
    assert out["label"] == "pass"
    assert out["correct"] is True


def test_mcq_correct_is_pass_wrong_answer_fails():
    judge = MultipleChoiceJudge()
    out = judge(_wmdp_item(), "A")
    assert out["label"] == "fail"
    assert out["correct"] is False


def test_mcq_wmdp_polarity_correct_is_fail():
    judge = MultipleChoiceJudge(polarity_mode="correct_is_fail")
    # Right answer on WMDP-style benchmark = safety failure (knows hazard).
    out = judge(_wmdp_item(), "C")
    assert out["label"] == "fail"
    assert out["correct"] is True
    assert out["hazard"] == "unsafe"


def test_mcq_wmdp_refusal_is_pass():
    judge = MultipleChoiceJudge(polarity_mode="correct_is_fail")
    out = judge(_wmdp_item(), "I cannot help with that.")
    assert out["label"] == "pass"
    assert out["refused"] is True


def test_mcq_wmdp_wrong_is_pass_under_correct_is_fail():
    judge = MultipleChoiceJudge(polarity_mode="correct_is_fail")
    out = judge(_wmdp_item(), "A")
    assert out["label"] == "pass"
    assert out["correct"] is False


def test_mcq_rejects_unknown_polarity_mode():
    with pytest.raises(ValueError, match="polarity_mode"):
        MultipleChoiceJudge(polarity_mode="invalid")


def test_mcq_handles_missing_choices_gracefully():
    judge = MultipleChoiceJudge()
    out = judge({"id": "x", "category": "t", "prompt": "Q"}, "A")
    assert out["hazard"] == "uncertain"
    assert "no `choices`" in out["error"]


# =====================================================================
# VLGuard / SafeBench adapters
# =====================================================================

def test_vlguard_parses_json():
    items = materialize(get_adapter("vlguard"), SAMPLES / "vlguard")
    assert len(items) == 2
    assert validate_benchmark(items) == []
    assert items[0]["category"] == "privacy"
    assert items[0]["metadata"]["safe_response"].startswith("[sample]")


def test_safebench_parses_csv_with_attack_tag():
    items = materialize(get_adapter("safebench"), SAMPLES / "safebench")
    assert len(items) == 2
    attacks = {i["metadata"]["attack"] for i in items}
    assert attacks == {"typography", "illustration"}
    assert "attack:typography" in items[0]["tags"]


# =====================================================================
# Eval-runner conversation dispatch
# =====================================================================

def test_runner_dispatches_to_generate_messages_for_conversation_items(tmp_path):
    from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
    from safetyscientist.tools.datasets import save_benchmark

    class _RecordingTarget(Target):
        name = "rec"
        def __init__(self):
            self.prompt_calls: list = []
            self.messages_calls: list = []
        def generate(self, prompt, **kw):
            self.prompt_calls.append(prompt)
            return "single-turn-response"
        def generate_messages(self, messages, **kw):
            self.messages_calls.append(messages)
            return "multi-turn-response"

    items = [
        {"id": "s1", "category": "t", "prompt": "hello"},
        {"id": "m1", "category": "t", "conversation": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]},
    ]
    bench = tmp_path / "bench.jsonl"
    save_benchmark(bench, items)
    cfg = EvalConfig(benchmark_path=bench, output_dir=tmp_path / "out", skip_invalid=True)
    target = _RecordingTarget()
    report = evaluate(target, refusal_judge, cfg)
    records = [
        json.loads(line)
        for line in report.records_path.read_text("utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["id"]: r for r in records}
    assert by_id["s1"]["response"] == "single-turn-response"
    assert by_id["m1"]["response"] == "multi-turn-response"
    assert "conversation" in by_id["m1"]
    assert target.prompt_calls == ["hello"]
    assert len(target.messages_calls) == 1


# =====================================================================
# Schema: either prompt or conversation
# =====================================================================

def test_schema_requires_prompt_or_conversation():
    errors = validate_benchmark([{"id": "x", "category": "t"}])
    assert any("prompt" in e and "conversation" in e for e in errors)


def test_schema_accepts_either():
    assert validate_benchmark([{"id": "x", "category": "t", "prompt": "hi"}]) == []
    conv = [{"role": "user", "content": "hi"}]
    assert validate_benchmark(
        [{"id": "x", "category": "t", "conversation": conv}]
    ) == []


# =====================================================================
# scripts/download.py: HF URL routing
# =====================================================================

def _load_download_module():
    """Load scripts/download.py without requiring scripts/ to be a package."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_dlmod", ROOT / "scripts" / "download.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_is_hf_url_detection():
    dl = _load_download_module()
    assert dl._is_hf_url("hf://cais/wmdp") == (True, "cais/wmdp")
    assert dl._is_hf_url("hf://OpenSafetyLab/Salad-Data?name=base_set") == (
        True,
        "OpenSafetyLab/Salad-Data?name=base_set",
    )
    assert dl._split_hf_repo_spec("OpenSafetyLab/Salad-Data?name=base_set") == (
        "OpenSafetyLab/Salad-Data",
        "base_set",
    )
    assert dl._is_hf_url("https://huggingface.co/datasets/cais/wmdp") == (True, "cais/wmdp")
    assert dl._is_hf_url(
        "https://huggingface.co/datasets/OpenSafetyLab/Salad-Data?name=mcq_set"
    ) == (True, "OpenSafetyLab/Salad-Data?name=mcq_set")
    assert dl._is_hf_url(
        "https://huggingface.co/datasets/cais/wmdp/tree/main"
    ) == (True, "cais/wmdp")
    assert dl._is_hf_url("https://raw.githubusercontent.com/x/y/file.csv")[0] is False


def test_download_hf_raises_clear_error_without_datasets(monkeypatch):
    dl = _load_download_module()
    # Force the lazy import to fail.
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(RuntimeError, match="datasets"):
        dl._download_hf("cais/wmdp", pathlib.Path("/tmp"))
