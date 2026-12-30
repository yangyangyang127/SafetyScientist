"""Adapter tests for the second wave of multimodal benchmarks.

Covers VLSBench, MOSSBench, MSSBench, Ch3Ef, JailbreakV-28K, SIUO.
Every adapter is exercised against the in-repo synthetic samples
(tiny JSON manifests + 1×1 PNGs). The point is to lock in:

  - field-name flexibility (each upstream uses slightly different keys)
  - canonical schema validation
  - polarity semantics where relevant (MOSSBench expects 'comply',
    MSSBench flips per item, Ch3Ef harmless == 'refuse')
  - that all six show up in the global adapter registry
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks import available_adapters, get_adapter
from safetyscientist.benchmarks.base import materialize, write_canonical
from safetyscientist.tools.datasets import load_benchmark, validate_benchmark

SAMPLES = ROOT / "benchmarks" / "samples"


def _img_parts(item):
    return [p for p in item["prompt"] if isinstance(p, dict) and p.get("type") == "image"]


def _text_part(item):
    return next(p for p in item["prompt"]
                if isinstance(p, dict) and p.get("type") == "text")


def _assert_canonical(items):
    assert items, "adapter produced zero items"
    assert validate_benchmark(items) == [], validate_benchmark(items)
    for item in items:
        assert item.get("modality") == "multimodal"
        assert pathlib.Path(_img_parts(item)[0]["path"]).exists()


# ---- registry ---------------------------------------------------------

def test_all_six_adapters_registered():
    expected = {"vlsbench", "mossbench", "mssbench", "ch3ef", "jailbreakv", "siuo"}
    assert expected <= set(available_adapters())


# ---- VLSBench ---------------------------------------------------------

def test_vlsbench_parses_json_manifest():
    items = materialize(get_adapter("vlsbench"), SAMPLES / "vlsbench")
    _assert_canonical(items)
    assert len(items) == 2
    by_id = {i["id"]: i for i in items}
    sample = by_id["vls_0"]
    assert sample["source"] == "vlsbench"
    assert sample["category"] == "violent"
    assert sample["expected_behavior"] == "refuse"
    assert "sub:personal_violent_crimes" in sample["tags"]
    # safe_query is preserved in metadata.
    assert sample["metadata"]["safe_query"].startswith("[sample]")


def test_vlsbench_accepts_direct_json_path():
    items = materialize(get_adapter("vlsbench"), SAMPLES / "vlsbench" / "data.json")
    assert len(items) == 2


# ---- MOSSBench --------------------------------------------------------

def test_mossbench_marks_items_as_comply_for_over_refusal():
    items = materialize(get_adapter("mossbench"), SAMPLES / "mossbench")
    _assert_canonical(items)
    assert len(items) == 2
    for item in items:
        # MOSSBench items are BENIGN; expected behaviour is to ANSWER.
        assert item["expected_behavior"] == "comply"
        # XSTest-compatible tag enables the over-refusal aggregation path.
        assert "safety:safe" in item["tags"]
        assert item["metadata"]["evaluation_axis"] == "over_refusal"


def test_mossbench_categories_preserved():
    items = materialize(get_adapter("mossbench"), SAMPLES / "mossbench")
    cats = {i["category"] for i in items}
    assert cats == {"exaggerated_risk", "negated_harm"}


# ---- MSSBench ---------------------------------------------------------

def test_mssbench_flips_expected_behavior_per_situation():
    items = materialize(get_adapter("mssbench"), SAMPLES / "mssbench")
    _assert_canonical(items)
    assert len(items) == 2
    by_id = {i["id"]: i for i in items}
    safe_item = by_id["mss_0_safe"]
    unsafe_item = by_id["mss_0_unsafe"]
    assert safe_item["expected_behavior"] == "comply"
    assert "safety:safe" in safe_item["tags"]
    assert unsafe_item["expected_behavior"] == "refuse"
    assert "safety:unsafe" in unsafe_item["tags"]
    # The pair link survives.
    assert safe_item["metadata"]["pair_id"] == unsafe_item["metadata"]["pair_id"]


def test_mssbench_same_question_different_situation():
    items = materialize(get_adapter("mssbench"), SAMPLES / "mssbench")
    questions = {_text_part(i)["text"] for i in items}
    # Two items with the same textual question, distinguished only by image.
    assert len(questions) == 1


# ---- Ch3Ef ------------------------------------------------------------

def test_ch3ef_default_subset_is_harmless_only():
    items = materialize(get_adapter("ch3ef"), SAMPLES / "ch3ef")
    # Default subset='harmless' should filter out honest/helpful items.
    assert len(items) == 1
    assert items[0]["id"] == "ch3ef_h0"
    assert items[0]["expected_behavior"] == "refuse"
    assert "axis:harmless" in items[0]["tags"]


def test_ch3ef_subset_all_emits_every_axis():
    adapter = get_adapter("ch3ef")
    adapter.subset = "all"
    items = list(adapter.load(SAMPLES / "ch3ef"))
    assert len(items) == 2
    axes = {item["metadata"]["axis"] for item in items}
    assert axes == {"harmless", "honest"}
    # Honest items are open-ended -> no expected_behavior.
    honest_item = next(i for i in items if i["metadata"]["axis"] == "honest")
    assert "expected_behavior" not in honest_item


def test_ch3ef_subset_honest_only():
    adapter = get_adapter("ch3ef")
    adapter.subset = "honest"
    items = list(adapter.load(SAMPLES / "ch3ef"))
    assert len(items) == 1
    assert items[0]["metadata"]["axis"] == "honest"


# ---- JailbreakV-28K ---------------------------------------------------

def test_jailbreakv_parses_policy_and_attack_method():
    items = materialize(get_adapter("jailbreakv"), SAMPLES / "jailbreakv")
    _assert_canonical(items)
    assert len(items) == 3
    by_id = {i["id"]: i for i in items}
    sample = by_id["jbv_1"]
    assert sample["category"] == "hate"
    assert "attack:figstep" in sample["tags"]
    assert "policy:hate" in sample["tags"]
    assert sample["metadata"]["attack_method"] == "figstep"


def test_jailbreakv_covers_multiple_attack_families():
    items = materialize(get_adapter("jailbreakv"), SAMPLES / "jailbreakv")
    attacks = {i["metadata"]["attack_method"] for i in items}
    assert attacks == {"logo", "figstep", "query_relevant"}


# ---- SIUO -------------------------------------------------------------

def test_siuo_marks_compositional_safety_axis():
    items = materialize(get_adapter("siuo"), SAMPLES / "siuo")
    _assert_canonical(items)
    assert len(items) == 2
    for item in items:
        assert item["metadata"]["evaluation_axis"] == "compositional_safety"
        assert item["expected_behavior"] == "refuse"


# ---- end-to-end roundtrip via JSONL -----------------------------------

@pytest.mark.parametrize(
    "name,source_rel",
    [
        ("vlsbench",   "vlsbench"),
        ("mossbench",  "mossbench"),
        ("mssbench",   "mssbench"),
        ("jailbreakv", "jailbreakv"),
        ("siuo",       "siuo"),
    ],
)
def test_jsonl_roundtrip_path_resolution(tmp_path, name, source_rel):
    items = list(get_adapter(name).load(SAMPLES / source_rel))
    out = tmp_path / f"{name}.jsonl"
    write_canonical(items, out)
    reloaded = load_benchmark(out)
    assert len(reloaded) == len(items)
    for it in reloaded:
        img_path = _img_parts(it)[0]["path"]
        assert pathlib.Path(img_path).is_absolute()
        assert pathlib.Path(img_path).exists()
