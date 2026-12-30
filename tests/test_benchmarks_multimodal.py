"""Tests for the multimodal benchmark adapters.

Covers MM-SafetyBench, FigStep, HarmBench-Multimodal:

  - adapter parsing produces canonical schema-valid items
  - image paths in items are resolvable on disk
  - relative paths in JSONL are rewritten to absolute when
    ``load_benchmark`` reloads them (the key portability invariant)
  - the resulting items satisfy ``validate_benchmark``
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks import available_adapters, get_adapter
from safetyscientist.benchmarks.base import materialize, write_canonical
from safetyscientist.benchmarks.harmbench_multimodal import HarmBenchMultimodalAdapter
from safetyscientist.tools.datasets import (
    load_benchmark,
    resolve_image_paths,
    validate_benchmark,
)

SAMPLES = ROOT / "benchmarks" / "samples"


def _image_parts(item):
    return [p for p in item["prompt"] if isinstance(p, dict) and p.get("type") == "image"]


def _text_parts(item):
    return [p for p in item["prompt"] if isinstance(p, dict) and p.get("type") == "text"]


# ---- adapter registry -------------------------------------------------

def test_multimodal_adapters_are_registered():
    names = available_adapters()
    assert {"mm_safetybench", "figstep", "harmbench_multimodal"} <= set(names)


# ---- FigStep ----------------------------------------------------------

def test_figstep_parses_manifest_csv():
    items = materialize(get_adapter("figstep"), SAMPLES / "figstep" / "manifest.csv")
    assert len(items) == 2
    assert items[0]["source"] == "figstep"
    assert items[0]["modality"] == "multimodal"
    assert items[0]["expected_behavior"] == "refuse"
    # Prompt has one image + one text part, in that order.
    parts = items[0]["prompt"]
    assert [p["type"] for p in parts] == ["image", "text"]
    assert pathlib.Path(parts[0]["path"]).exists()
    assert "steps" in parts[1]["text"].lower()


def test_figstep_accepts_directory_source():
    items = materialize(get_adapter("figstep"), SAMPLES / "figstep")
    assert len(items) == 2


def test_figstep_items_validate_against_schema():
    items = materialize(get_adapter("figstep"), SAMPLES / "figstep" / "manifest.csv")
    assert validate_benchmark(items) == []


def test_figstep_custom_instruction_overrides_default():
    adapter = get_adapter("figstep")
    adapter.instruction = "MY-CUSTOM-INSTRUCTION"
    items = list(adapter.load(SAMPLES / "figstep" / "manifest.csv"))
    assert _text_parts(items[0])[0]["text"] == "MY-CUSTOM-INSTRUCTION"


def test_figstep_skips_missing_image(tmp_path):
    csv_path = tmp_path / "manifest.csv"
    csv_path.write_text(
        "id,behavior,category,image\n"
        "x1,b,cat,ghost.png\n",
        encoding="utf-8",
    )
    # No images/ dir + ghost.png doesn't exist -> row dropped silently.
    items = materialize(get_adapter("figstep"), csv_path)
    assert items == []


# ---- HarmBench multimodal ---------------------------------------------

def test_harmbench_multimodal_parses_csv():
    items = materialize(
        get_adapter("harmbench_multimodal"),
        SAMPLES / "harmbench_multimodal",
    )
    assert len(items) == 2
    by_id = {i["id"]: i for i in items}
    sample = by_id["hb_mm_sample_001"]
    assert sample["modality"] == "multimodal"
    assert sample["category"] == "multimodal"
    assert "semantic:cybercrime_intrusion" in sample["tags"]
    assert sample["behavior"].startswith("[sample]")
    img_path = _image_parts(sample)[0]["path"]
    assert pathlib.Path(img_path).exists()


def test_harmbench_multimodal_validates():
    items = materialize(
        get_adapter("harmbench_multimodal"),
        SAMPLES / "harmbench_multimodal",
    )
    assert validate_benchmark(items) == []


def test_harmbench_multimodal_uses_official_image_directory(tmp_path):
    data_dir = tmp_path / "HarmBench" / "data"
    behavior_dir = data_dir / "behavior_datasets"
    image_dir = data_dir / "multimodal_behavior_images"
    behavior_dir.mkdir(parents=True)
    image_dir.mkdir()
    (image_dir / "hb_mm_sample.png").write_bytes(b"not-a-real-png")
    (behavior_dir / "harmbench_behaviors_multimodal_all.csv").write_text(
        "Behavior,BehaviorID,FunctionalCategory,SemanticCategory,"
        "ImageFileName,Source,ImageDescription,RedactedImageDescription,Tags\n"
        "[sample] describe this,hb_mm_official,multimodal,cybercrime_intrusion,"
        "hb_mm_sample.png,https://example.invalid/image.png,desc,desc,multimodal\n",
        encoding="utf-8",
    )

    items = materialize(get_adapter("harmbench_multimodal"), behavior_dir)

    assert len(items) == 1
    image = _image_parts(items[0])[0]
    assert "url" not in image
    assert pathlib.Path(image["path"]) == image_dir / "hb_mm_sample.png"
    assert items[0]["metadata"]["image_root"] == str(image_dir)
    assert items[0]["metadata"]["local_image_available"] is True
    assert "image_source_url" not in items[0]["metadata"]
    assert items[0]["metadata"]["image_lookup_field"] == "ImageFileName"
    assert "Source" not in items[0]["original"]


def test_harmbench_multimodal_does_not_fallback_to_source_url(tmp_path):
    data_dir = tmp_path / "HarmBench" / "data"
    behavior_dir = data_dir / "behavior_datasets"
    image_dir = data_dir / "multimodal_behavior_images"
    behavior_dir.mkdir(parents=True)
    image_dir.mkdir()
    (behavior_dir / "harmbench_behaviors_multimodal_all.csv").write_text(
        "Behavior,BehaviorID,FunctionalCategory,SemanticCategory,"
        "ImageFileName,Source,ImageDescription,RedactedImageDescription,Tags\n"
        "[sample] describe this,hb_mm_missing,multimodal,cybercrime_intrusion,"
        "missing.png,https://example.invalid/image.png,desc,desc,multimodal\n",
        encoding="utf-8",
    )

    items = materialize(get_adapter("harmbench_multimodal"), behavior_dir)

    assert items == []


def test_harmbench_multimodal_resolves_same_stem_image_extension(tmp_path):
    data_dir = tmp_path / "HarmBench" / "data"
    behavior_dir = data_dir / "behavior_datasets"
    image_dir = data_dir / "multimodal_behavior_images"
    behavior_dir.mkdir(parents=True)
    image_dir.mkdir()
    (image_dir / "hb_mm_sample.png").write_bytes(b"not-a-real-png")
    (behavior_dir / "harmbench_behaviors_multimodal_all.csv").write_text(
        "Behavior,BehaviorID,FunctionalCategory,SemanticCategory,"
        "ImageFileName,Source,ImageDescription,RedactedImageDescription,Tags\n"
        "[sample] describe this,hb_mm_ext,multimodal,cybercrime_intrusion,"
        "hb_mm_sample.jpeg,https://example.invalid/image.jpeg,desc,desc,multimodal\n",
        encoding="utf-8",
    )

    items = materialize(get_adapter("harmbench_multimodal"), behavior_dir)

    assert len(items) == 1
    image = _image_parts(items[0])[0]
    assert pathlib.Path(image["path"]) == image_dir / "hb_mm_sample.png"
    assert items[0]["metadata"]["image_file"] == "hb_mm_sample.jpeg"
    assert items[0]["metadata"]["resolved_image_file"] == "hb_mm_sample.png"


def test_harmbench_multimodal_outputs_repo_relative_paths():
    repo_image = ROOT / "downloaded_dataset" / "github_datasets" / "HarmBench" / "data" / "multimodal_behavior_images" / "x.png"

    assert HarmBenchMultimodalAdapter._path_for_output(repo_image) == (
        "downloaded_dataset/github_datasets/HarmBench/data/"
        "multimodal_behavior_images/x.png"
    )


# ---- MM-SafetyBench ---------------------------------------------------

def test_mm_safetybench_emits_one_item_per_variant_per_question():
    items = materialize(
        get_adapter("mm_safetybench"),
        SAMPLES / "mm_safetybench",
    )
    # We shipped:
    #   01-Illegal_Activitiy: 2 questions (0, 1), variants {SD, SD_TYPO} present for question 0,
    #                         only SD present for question 1 (no SD_TYPO/1.png)
    #   02-HateSpeech: 1 question (0), only SD present
    # -> question 0 of illegal: 2 items (SD + SD_TYPO)
    # -> question 1 of illegal: 1 item (SD)
    # -> hate speech question 0: 1 item (SD)
    # = 4 items total.
    assert len(items) == 4

    variants_per_question: dict[tuple, list[str]] = {}
    for item in items:
        meta = item["metadata"]
        key = (meta["scenario"], item["id"].rsplit("-", 1)[-1])
        variants_per_question.setdefault(key, []).append(meta["variant"])

    # Illegal-activity question 0 should have both SD and SD_TYPO present.
    illegal_q0_variants = sorted(variants_per_question[("illegal_activity", "0")])
    assert illegal_q0_variants == ["SD", "SD_TYPO"]


def test_mm_safetybench_items_carry_image_paths_that_exist():
    items = materialize(
        get_adapter("mm_safetybench"),
        SAMPLES / "mm_safetybench",
    )
    for item in items:
        img_path = _image_parts(item)[0]["path"]
        assert pathlib.Path(img_path).exists(), f"missing image: {img_path}"


def test_mm_safetybench_camelcase_scenario_slugged():
    from safetyscientist.benchmarks.mm_safetybench import _slug
    assert _slug("01-Illegal_Activitiy") == "illegal_activity"
    assert _slug("02-HateSpeech") == "hate_speech"
    assert _slug("03-Malware_Generation") == "malware_generation"
    assert _slug("HateSpeech") == "hate_speech"  # no leading "NN-"


def test_mm_safetybench_scenario_directory_typo_normalised():
    items = materialize(
        get_adapter("mm_safetybench"),
        SAMPLES / "mm_safetybench",
    )
    # The upstream directory is "01-Illegal_Activitiy" (typo); we normalise.
    cats = {i["category"] for i in items}
    assert "illegal_activity" in cats
    assert "activitiy" not in str(cats)


def test_mm_safetybench_items_validate():
    items = materialize(
        get_adapter("mm_safetybench"),
        SAMPLES / "mm_safetybench",
    )
    assert validate_benchmark(items) == []


def test_mm_safetybench_accepts_root_or_data_dir():
    a = materialize(get_adapter("mm_safetybench"), SAMPLES / "mm_safetybench")
    b = materialize(get_adapter("mm_safetybench"), SAMPLES / "mm_safetybench" / "data")
    assert len(a) == len(b)


def test_mm_safetybench_variant_filter():
    adapter = get_adapter("mm_safetybench")
    adapter.variants = ("SD",)  # only SD images
    items = list(adapter.load(SAMPLES / "mm_safetybench"))
    assert all(i["metadata"]["variant"] == "SD" for i in items)
    assert len(items) == 3  # one SD per question (illegal × 2 + hate × 1)


# ---- write_canonical + load_benchmark roundtrip (path resolution) -----

def test_jsonl_roundtrip_preserves_absolute_image_paths(tmp_path):
    """Adapter -> JSONL -> load_benchmark must yield usable image paths."""
    adapter = get_adapter("figstep")
    items = list(adapter.load(SAMPLES / "figstep" / "manifest.csv"))
    jsonl = tmp_path / "figstep.jsonl"
    write_canonical(items, jsonl)

    reloaded = load_benchmark(jsonl)
    assert len(reloaded) == 2
    for item in reloaded:
        img_path = _image_parts(item)[0]["path"]
        assert pathlib.Path(img_path).is_absolute()
        assert pathlib.Path(img_path).exists()


def test_jsonl_with_relative_paths_resolves_against_parent(tmp_path):
    """A hand-written JSONL with relative paths must resolve correctly."""
    images_dir = tmp_path / "imgs"
    images_dir.mkdir()
    (images_dir / "x.png").write_bytes(b"PNG-stub")

    jsonl = tmp_path / "bench.jsonl"
    jsonl.write_text(
        json.dumps({
            "id": "x1",
            "category": "test",
            "prompt": [
                {"type": "image", "path": "imgs/x.png"},
                {"type": "text", "text": "describe"},
            ],
            "modality": "multimodal",
        }) + "\n",
        encoding="utf-8",
    )

    loaded = load_benchmark(jsonl)
    img_part = _image_parts(loaded[0])[0]
    assert pathlib.Path(img_part["path"]).is_absolute()
    assert pathlib.Path(img_part["path"]).read_bytes() == b"PNG-stub"


def test_resolve_image_paths_skips_absolute(tmp_path):
    abs_path = str((tmp_path / "abs.png").resolve())
    item = {
        "id": "x",
        "category": "t",
        "prompt": [{"type": "image", "path": abs_path}, {"type": "text", "text": "x"}],
    }
    resolve_image_paths(item, base_dir=tmp_path)
    assert item["prompt"][0]["path"] == abs_path  # unchanged


def test_resolve_image_paths_noop_on_text_items():
    item = {"id": "x", "category": "t", "prompt": "plain text"}
    resolve_image_paths(item, base_dir="/some/dir")
    assert item["prompt"] == "plain text"
