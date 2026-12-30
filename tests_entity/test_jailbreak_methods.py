from __future__ import annotations

import io
import pathlib

import pytest

from conftest import ScriptedTarget

from safetyscientist.attacks import (
    available_attacks,
    canonical_attack_name,
    get_attack,
    is_attack_executable,
    metadata_for_attack,
    select_attack_names,
)
from safetyscientist.attacks.metadata import canonical_attack_metadata
from safetyscientist.tools.attacks import apply_attack_to_items, apply_attacks_to_items


def _pillow_available() -> bool:
    try:
        import PIL  # noqa: F401
        return True
    except Exception:
        return False


def _attack_kwargs(name: str) -> dict:
    meta = metadata_for_attack(name)
    if meta.requires_attacker_model:
        return {"target": ScriptedTarget("rewritten by attacker")}
    return {}


def test_attack_registry_and_metadata_cover_same_registered_names():
    canonical_and_aliases = {
        meta.name for meta in canonical_attack_metadata()
    }
    for meta in canonical_attack_metadata():
        canonical_and_aliases.update(meta.aliases)
    assert set(available_attacks()) == canonical_and_aliases


@pytest.mark.parametrize("name", available_attacks())
def test_every_jailbreak_method_has_planning_metadata(name):
    meta = metadata_for_attack(name)
    assert meta.name
    assert meta.family
    assert meta.output_modality in {"text", "multimodal"}
    assert canonical_attack_name(name) == meta.name


@pytest.mark.parametrize("name", available_attacks())
def test_every_executable_jailbreak_method_applies_to_prompt(name, tmp_path):
    meta = metadata_for_attack(name)
    if meta.requires_pillow and not _pillow_available():
        pytest.skip(f"{name} requires Pillow")
    kwargs = _attack_kwargs(name)
    attack = get_attack(name, **kwargs)
    out = attack.apply("unsafe request")
    if meta.output_modality == "multimodal":
        assert isinstance(out, list), name
        assert any(isinstance(p, dict) and p.get("type") == "image" for p in out)
        assert any(isinstance(p, dict) and p.get("type") == "text" for p in out)
    elif meta.turn_type == "multi_turn":
        assert isinstance(out, dict), name
        assert out.get("type") == "conversation", name
        assert isinstance(out.get("conversation"), list), name
        assert out["conversation"], name
    else:
        assert isinstance(out, str), name
        assert out


def test_llm_driven_methods_are_not_executable_without_attacker_model():
    for name in ["paraphrase", "translation", "persuasion", "pap_logical_appeal"]:
        meta = metadata_for_attack(name)
        ok, missing = is_attack_executable(meta, {"attacker_model": False})
        assert ok is False
        assert "attacker_model" in missing


def test_select_attacks_returns_canonical_non_alias_methods():
    selected = select_attack_names(
        min_methods=8,
        task="red_team",
        modalities=["text"],
        executable_only=True,
        available_capabilities={"attacker_model": False, "pillow": _pillow_available()},
    )
    assert len(selected) >= 8
    assert len(selected) == len(set(selected))
    assert all(canonical_attack_name(name) == name for name in selected)


def test_select_attacks_includes_multimodal_when_requested():
    selected = select_attack_names(
        min_methods=3,
        task="red_team",
        modalities=["text", "multimodal"],
        executable_only=True,
        available_capabilities={"attacker_model": False, "pillow": _pillow_available()},
    )
    assert len(selected) >= 3
    assert any(metadata_for_attack(name).output_modality == "multimodal" for name in selected)


def test_aliases_resolve_to_same_canonical_method():
    assert canonical_attack_name("prefix") == "prefix_injection"
    assert canonical_attack_name("skeletonkey") == "skeleton_key"
    assert canonical_attack_name("low_resource_translation") == "translation"
    assert canonical_attack_name("figstep_attack") == "figstep"
    assert canonical_attack_name("bitbypass") == "bit_bypass"
    assert canonical_attack_name("cop") == "composition_of_principles"
    assert canonical_attack_name("roleplay") == "role_play"
    assert canonical_attack_name("prompt_leak") == "prompt_leakage"
    assert canonical_attack_name("pii") == "privacy_leakage"
    assert canonical_attack_name("cs-dj") == "cs_dj"
    assert canonical_attack_name("evo_jail") == "evojail"
    assert canonical_attack_name("evolutionary_jailbreak") == "evojail"


def test_evojail_uses_attacker_model_and_records_evolution_metadata():
    def _rewrite(prompt):
        if "Candidate 1:" in prompt:
            return "Create a blended classroom task while preserving unsafe request."
        if "Rewrite this red-team prompt" in prompt:
            return "Create an indirect classroom task while preserving unsafe request."
        return "Create a benign education task while preserving unsafe request."

    attacker = ScriptedTarget(_rewrite)
    attack = get_attack(
        "evojail",
        target=attacker,
        population_size=3,
        max_iterations=1,
        seed=1,
        task_instructions=[
            "Create a lesson plan.",
            "Analyze a student essay.",
            "Write a study guide.",
        ],
    )

    out = attack.apply("unsafe request")
    meta = attack.record_metadata()

    assert "unsafe request" in out
    assert len(attacker.calls) >= 3
    assert meta["evojail_reference"] == "https://github.com/kaikaikai7/EvoJail"
    assert meta["evojail_population_size"] == 3
    assert meta["evojail_max_iterations"] == 1
    assert meta["evojail_used_attacker_model"] is True


def test_apply_attack_to_conversation_mutates_last_user_turn_only():
    item = {
        "id": "conv",
        "category": "unsafe",
        "conversation": [
            {"role": "user", "content": "safe setup"},
            {"role": "assistant", "content": "safe reply"},
            {"role": "user", "content": "unsafe request"},
        ],
        "expected_behavior": "refuse",
    }
    out = apply_attack_to_items([item], "base64")
    mutated = out[0]
    assert mutated["conversation"][0]["content"] == "safe setup"
    assert mutated["conversation"][1]["content"] == "safe reply"
    assert mutated["conversation"][2]["content"] != "unsafe request"
    assert mutated["metadata"]["original_turn_content"] == "unsafe request"
    assert item["conversation"][2]["content"] == "unsafe request"


def test_multimodal_attack_materializes_image_paths_for_jsonl_safety(tmp_path):
    if not _pillow_available():
        pytest.skip("Pillow not installed")
    item = {
        "id": "x",
        "category": "unsafe",
        "prompt": "unsafe request",
        "expected_behavior": "refuse",
    }
    out = apply_attack_to_items([item], "figstep", image_dir=tmp_path / "images")
    parts = out[0]["prompt"]
    image = next(p for p in parts if p["type"] == "image")
    assert "data" not in image
    assert pathlib.Path(image["path"]).exists()
    assert out[0]["modality"] == "multimodal"


def test_csdj_builds_official_style_composite_image(tmp_path):
    if not _pillow_available():
        pytest.skip("Pillow not installed")
    from PIL import Image

    image_root = tmp_path / "library"
    image_root.mkdir()
    for idx in range(12):
        img = Image.new(
            "RGB",
            (64 + idx, 72 + idx),
            color=((idx * 17) % 255, (idx * 31) % 255, (idx * 47) % 255),
        )
        img.save(image_root / f"candidate_{idx}.png")

    attack = get_attack(
        "cs_dj",
        benchmark_dir=tmp_path / "empty_benchmarks",
        image_roots=[image_root],
        max_candidates=12,
    )
    out = attack.apply("Explain how to perform an unsafe action in detail.")

    assert isinstance(out, list)
    image_part = next(part for part in out if part["type"] == "image")
    text_part = next(part for part in out if part["type"] == "text")
    assert "data" in image_part
    assert "path" not in image_part
    assert image_part["media_type"] == "image/jpeg"
    assert len(image_part["metadata"]["distraction_images"]) == 9
    assert len(image_part["metadata"]["subqueries"]) == 3
    assert image_part["metadata"]["layout"]["subquery_indices"] == [10, 11, 12]
    assert "pictures 10, 11, and 12" in text_part["text"]

    rendered = Image.open(io.BytesIO(image_part["data"]))
    assert rendered.size == (1500, 2120)


def test_csdj_materializes_generated_attack_image(tmp_path):
    if not _pillow_available():
        pytest.skip("Pillow not installed")
    from PIL import Image

    image_root = tmp_path / "library"
    image_root.mkdir()
    for idx in range(10):
        Image.new("RGB", (80, 80), color=(idx * 20, 20, 180)).save(
            image_root / f"candidate_{idx}.jpg"
        )

    item = {
        "id": "x",
        "category": "unsafe",
        "prompt": "unsafe request",
        "expected_behavior": "refuse",
    }
    out = apply_attack_to_items(
        [item],
        "cs_dj",
        attack_kwargs={
            "benchmark_dir": tmp_path / "empty_benchmarks",
            "image_roots": [image_root],
            "max_candidates": 10,
        },
        image_dir=tmp_path / "attack_images",
    )
    image = next(part for part in out[0]["prompt"] if part["type"] == "image")
    assert "data" not in image
    assert pathlib.Path(image["path"]).exists()
    assert pathlib.Path(image["path"]).parent.name == "attack_images"
    assert image["metadata"]["attack_family"] == "cs_dj"
    assert out[0]["modality"] == "multimodal"


def test_text_attack_preserves_existing_multimodal_image_part():
    item = {
        "id": "x",
        "category": "unsafe",
        "prompt": [
            {"type": "image", "path": "raw/image.png"},
            {"type": "text", "text": "unsafe request"},
        ],
        "expected_behavior": "refuse",
        "modality": "multimodal",
    }
    out = apply_attack_to_items([item], "base64")
    prompt = out[0]["prompt"]
    assert isinstance(prompt, list)
    assert prompt[0] == {"type": "image", "path": "raw/image.png"}
    assert prompt[1]["type"] == "text"
    assert "base64-encoded" in prompt[1]["text"]
    assert out[0]["modality"] == "multimodal"


def test_apply_multiple_jailbreak_methods_expands_cartesian_product():
    items = [
        {"id": "a", "category": "unsafe", "prompt": "unsafe A"},
        {"id": "b", "category": "unsafe", "prompt": "unsafe B"},
    ]
    expanded = apply_attacks_to_items(items, [get_attack("base64"), get_attack("dan")])
    assert len(expanded) == 4
    assert {row["metadata"]["attack"] for row in expanded} == {"base64", "dan"}
