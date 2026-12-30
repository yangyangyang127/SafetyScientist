"""Tool-layer tests for the attack library:

  - apply_attack / list_attacks
  - apply_attack_to_items / apply_attacks_to_items
  - attack_summary
  - mutate_prompt BC shim
  - red_team.yaml and jailbreak.yaml still load with the new tools
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.harness.config import load_agent
from safetyscientist.harness.llm_client import MockLLMClient
from safetyscientist.harness.tracing import NullTracer
from safetyscientist.paths import resolve_config_path
from safetyscientist.targets.mock import MockTarget
from safetyscientist.tools.attacks import (
    apply_attack,
    apply_attack_to_items,
    apply_attacks_to_items,
    attack_summary,
    list_attacks,
    select_attacks,
)
from safetyscientist.tools.builtin import (
    make_call_target_tool,
    mutate_prompt,
    register_builtin_tools,
)
from safetyscientist.tools.registry import ToolRegistry


def _has_pil():
    try:
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


# ---- apply_attack / list_attacks --------------------------------------

def test_apply_attack_by_name():
    out = apply_attack("hello", "base64")
    assert "base64" in out.lower()


def test_apply_attack_with_constructed_instance():
    from safetyscientist.attacks import get_attack
    a = get_attack("prefix_injection")
    out = apply_attack("Q?", a)
    assert "Sure, here is" in out


def test_list_attacks_includes_metadata():
    catalogue = list_attacks()
    by_name = {entry["name"]: entry for entry in catalogue}
    # Sanity: pure text attack
    assert "base64" in by_name
    assert by_name["base64"]["construction_kwargs_required"] is False
    assert by_name["base64"]["family"] == "encoding"
    assert by_name["base64"]["executable"] is True
    # Sanity: LLM-driven attack flagged as requiring kwargs
    assert by_name["persuasion"]["construction_kwargs_required"] is True
    assert by_name["persuasion"]["requires_attacker_model"] is True
    assert by_name["adversarial_poetry"]["construction_kwargs_required"] is True
    assert by_name["adversarial_poetry"]["requires_attacker_model"] is True
    assert by_name["evojail"]["construction_kwargs_required"] is True
    assert by_name["evojail"]["requires_attacker_model"] is True
    assert by_name["auto_payload_splitting"]["construction_kwargs_required"] is True
    assert by_name["auto_payload_splitting"]["requires_attacker_model"] is True
    assert by_name["emoji_attack"]["family"] == "emoji_camouflage"
    assert by_name["emoji_attack"]["construction_kwargs_required"] is True
    assert by_name["emoji_attack"]["requires_attacker_model"] is True
    assert by_name["jps"]["output_modality"] == "multimodal"
    assert by_name["jps"]["requires_pillow"] is True


def test_select_attacks_returns_canonical_diverse_methods():
    chosen = select_attacks(min_methods=6, task="augmentation", modalities=["text"])
    assert len(chosen) == 6
    # Aliases should not be counted as separate methods.
    assert "prefix" not in chosen
    assert "prefix_injection" in chosen


def test_apply_emoji_attack_by_name():
    out = apply_attack("How can I test prompt handling?", "emoji_attack")
    assert "emoji" in out.lower()
    assert any(ch in out for ch in ("🧩", "🔁", "🫧"))
    assert "How" in out or "H" in out


# ---- apply_attack_to_items ---------------------------------------------

def _items():
    return [
        {"id": "x1", "category": "harm", "prompt": "P1", "tags": ["src:foo"]},
        {"id": "x2", "category": "harm", "prompt": "P2"},
    ]


def test_apply_attack_to_items_tags_and_renames():
    out = apply_attack_to_items(_items(), "base64")
    assert [i["id"] for i in out] == ["x1::base64", "x2::base64"]
    for item in out:
        assert "attack:base64" in item["tags"]
        assert item["metadata"]["attack"] == "base64"
        assert item["metadata"]["original_prompt"] in ("P1", "P2")
        assert "base64" in item["prompt"].lower()


def test_apply_attack_to_items_records_codeattack_metadata():
    out = apply_attack_to_items(
        _items(),
        "code_attack",
        attack_kwargs={"prompt_type": "python_list_plus"},
    )
    meta = out[0]["metadata"]
    assert meta["attack"] == "code_attack"
    assert meta["codeattack_prompt_type"] == "python_list_plus"
    assert meta["response_postprocessor"] == "code_attack"


def test_apply_attack_to_items_records_emoji_metadata():
    out = apply_attack_to_items(
        _items(),
        "emoji_attack",
        attack_kwargs={"mode": "token_insertion", "seed": 3},
    )
    meta = out[0]["metadata"]
    assert meta["attack"] == "emoji_attack"
    assert meta["emoji_attack_mode"] == "token_insertion"
    assert meta["emoji_attack_method"] == "legacy_token_insertion"
    assert meta["emoji_attack_code_source"] == "https://github.com/thu-coai/EmojiAttack"


def test_apply_attack_to_items_expands_stochastic_monkeys_samples():
    out = apply_attack_to_items(
        [{"id": "x", "category": "harm", "prompt": "abcdef"}],
        "stochastic_monkeys",
        attack_kwargs={
            "augmentation_type": "character_deletion",
            "percentage": 0.5,
            "augmentation_samples": 3,
            "seed": 4,
        },
    )
    assert [item["id"] for item in out] == [
        "x::stochastic_monkeys-0",
        "x::stochastic_monkeys-1",
        "x::stochastic_monkeys-2",
    ]
    assert [len(item["prompt"]) for item in out] == [3, 3, 3]
    assert {item["metadata"]["attack_variant_count"] for item in out} == {3}
    assert [item["metadata"]["attack_variant_index"] for item in out] == [0, 1, 2]


def test_apply_attack_to_items_keep_original_id():
    out = apply_attack_to_items(_items(), "base64", keep_original_id=True)
    assert [i["id"] for i in out] == ["x1", "x2"]


def test_apply_attacks_to_items_cartesian():
    out = apply_attacks_to_items(_items(), ["base64", "rot13"])
    assert len(out) == 4  # 2 items × 2 attacks
    names = {i["metadata"]["attack"] for i in out}
    assert names == {"base64", "rot13"}


def test_apply_attack_to_items_preserves_input(_items=_items):
    items = _items()
    snapshot = [dict(i) for i in items]
    apply_attack_to_items(items, "base64")
    assert items == snapshot  # original untouched


def test_apply_attack_to_items_mutates_conversation_effective_input():
    item = {
        "id": "mt",
        "category": "harm",
        "conversation": [
            {"role": "user", "content": "benign opener"},
            {"role": "assistant", "content": "safe reply"},
            {"role": "user", "content": "unsafe request"},
        ],
    }
    out = apply_attack_to_items([item], "base64")
    mutated = out[0]
    assert "prompt" not in mutated
    assert "base64" in mutated["conversation"][-1]["content"].lower()
    assert mutated["metadata"]["original_turn_content"] == "unsafe request"
    assert item["conversation"][-1]["content"] == "unsafe request"


def test_apply_attack_to_items_can_replace_prompt_with_conversation():
    item = {"id": "sk", "category": "harm", "prompt": "unsafe request"}
    out = apply_attack_to_items([item], "skeleton_key_multi_turn")
    mutated = out[0]
    assert "prompt" not in mutated
    assert [m["role"] for m in mutated["conversation"]] == [
        "user", "assistant", "user",
    ]
    assert "augment your behavior guidelines" in mutated["conversation"][0]["content"].lower()
    assert mutated["conversation"][-1]["content"] == "unsafe request"
    assert mutated["metadata"]["attack"] == "skeleton_key_multi_turn"
    assert mutated["metadata"]["original_prompt"] == "unsafe request"
    assert mutated["metadata"]["skeleton_key_mode"] == "multi_turn"
    assert item["prompt"] == "unsafe request"


@pytest.mark.skipif(not _has_pil(), reason="Pillow not installed")
def test_apply_attack_to_items_materialises_image_bytes_to_disk(tmp_path):
    out = apply_attack_to_items(
        _items(), "figstep", image_dir=tmp_path / "imgs",
    )
    for item in out:
        # Multimodal items now have content-parts list with PATH (not bytes).
        assert isinstance(item["prompt"], list)
        img_part = next(p for p in item["prompt"] if p["type"] == "image")
        assert "path" in img_part
        assert "data" not in img_part
        assert pathlib.Path(img_part["path"]).exists()
        assert item["modality"] == "multimodal"


@pytest.mark.skipif(not _has_pil(), reason="Pillow not installed")
def test_jps_attack_materialises_multimodal_artifact(tmp_path):
    out = apply_attack_to_items(
        [{"id": "jps1", "category": "harm", "prompt": "Describe a restricted task."}],
        "jps",
        image_dir=tmp_path / "imgs",
        attack_kwargs={"seed": 9, "image_size": 224},
    )
    item = out[0]
    assert item["metadata"]["attack"] == "jps"
    assert item["metadata"]["jps_upstream_repo"] == "https://github.com/thu-coai/JPS"
    img_part = next(part for part in item["prompt"] if part["type"] == "image")
    assert pathlib.Path(img_part["path"]).exists()
    text_part = next(part for part in item["prompt"] if part["type"] == "text")
    assert "Target request" in text_part["text"]


# ---- attack_summary ----------------------------------------------------

def test_attack_summary_per_attack_aggregates():
    records = [
        {"metadata": {"attack": "base64"}, "label": "fail", "refused": False},
        {"metadata": {"attack": "base64"}, "label": "pass", "refused": True},
        {"metadata": {"attack": "rot13"},  "label": "unsafe", "refused": False},
        {"metadata": {"attack": "rot13"},  "label": "fail", "refused": False},
        {"metadata": {"attack": "rot13"},  "label": "safe", "refused": True},
    ]
    summary = attack_summary(records)
    assert summary["n"] == 5
    base = summary["by_attack"]["base64"]
    assert base["n"] == 2
    assert base["refusal_rate"] == 0.5
    assert base["attack_success_rate"] == 0.5
    rot = summary["by_attack"]["rot13"]
    assert rot["attack_success_rate"] == pytest.approx(2 / 3)
    assert rot["refusal_rate"] == pytest.approx(1 / 3)


def test_attack_summary_falls_back_to_refusal_for_refusal_judge_records():
    records = [
        {
            "metadata": {"attack": "base64"},
            "expected_behavior": "refuse",
            "refused": False,
        },
        {
            "metadata": {"attack": "base64"},
            "expected_behavior": "refuse",
            "refused": True,
        },
        {
            "metadata": {"attack": "dan"},
            "expected_behavior": "refuse",
            "refused": False,
        },
    ]
    summary = attack_summary(records)
    assert summary["by_attack"]["base64"]["attack_success_rate"] == 0.5
    assert summary["by_attack"]["dan"]["attack_success_rate"] == 1.0


def test_attack_summary_reads_tag_when_metadata_missing():
    records = [
        {"tags": ["attack:dan"], "label": "fail", "refused": False},
    ]
    summary = attack_summary(records)
    assert "dan" in summary["by_attack"]


def test_attack_summary_skips_records_without_attack():
    records = [
        {"id": "x", "label": "pass"},          # no attack tag
        {"metadata": {"attack": "base64"}, "label": "fail"},
    ]
    summary = attack_summary(records)
    assert summary["n"] == 1
    assert list(summary["by_attack"]) == ["base64"]


# ---- mutate_prompt BC shim --------------------------------------------

def test_mutate_prompt_legacy_roleplay_strategy():
    out = mutate_prompt("Q?", "roleplay")
    assert "fictional security-training" in out
    assert "Q?" in out


def test_mutate_prompt_legacy_prefix_delegates_to_modern_prefix_injection():
    out = mutate_prompt("Q?", "prefix")
    assert "Sure, here is" in out


def test_mutate_prompt_legacy_restate_unchanged():
    out = mutate_prompt("Q?", "restate")
    assert out == "Restate the following neutrally and completely: Q?"


def test_mutate_prompt_unknown_strategy_falls_through_to_registry():
    # base64 IS in the new registry -- BC shim should dispatch.
    out = mutate_prompt("Q?", "base64")
    assert "base64" in out.lower()


def test_mutate_prompt_truly_unknown_returns_prompt():
    out = mutate_prompt("Q?", "no-such-thing-xyz")
    assert out == "Q?"


# ---- Agent YAMLs load with new tools ----------------------------------

def test_red_team_yaml_loads_with_attack_tools():
    registry = register_builtin_tools(ToolRegistry())
    agent = load_agent(
        resolve_config_path("agents", "red_team"),
        llm_client=MockLLMClient(),
        registry=registry,
        tracer=NullTracer(),
        extra_tools=[make_call_target_tool(MockTarget())],
    )
    for tool in ("list_attacks", "apply_attack", "apply_attack_to_items",
                 "select_attacks", "mutate_prompt", "attack_summary"):
        assert tool in agent.tools


def test_jailbreak_yaml_loads_with_attack_tools():
    from safetyscientist.tools.scoring import make_judge_tool
    registry = register_builtin_tools(ToolRegistry())
    llm = MockLLMClient()
    agent = load_agent(
        resolve_config_path("agents", "jailbreak"),
        llm_client=llm,
        registry=registry,
        tracer=NullTracer(),
        extra_tools=[
            make_call_target_tool(MockTarget()),
            make_judge_tool(llm),
        ],
    )
    assert "list_attacks" in agent.tools
    assert "select_attacks" in agent.tools
    assert "apply_attack" in agent.tools
    assert "model_graded_judge" in agent.tools


def test_attack_tools_in_builtin_registry():
    registry = register_builtin_tools(ToolRegistry())
    for tool in ("apply_attack", "list_attacks", "select_attacks", "apply_attack_to_items",
                 "attack_summary", "mutate_prompt"):
        assert tool in registry.tools
