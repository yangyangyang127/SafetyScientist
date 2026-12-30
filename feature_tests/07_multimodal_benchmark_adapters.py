"""Feature test 07 -- Multimodal benchmark adapters.

Adapters covered (all from in-repo samples):
  - figstep, harmbench_multimodal, mm_safetybench
  - vlsbench, mossbench, mssbench, ch3ef, jailbreakv, siuo
  - vlguard, safebench

Verifies:
  - registry lookup
  - canonical-schema validation
  - canonical content-parts shape (image + text)
  - special polarities: MOSSBench -> comply (over-refusal);
    MSSBench -> bidirectional (situation-dependent); Ch3Ef harmless ->
    refuse
  - JSONL roundtrip resolves relative image paths to absolute

Run:  python feature_tests/07_multimodal_benchmark_adapters.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.benchmarks import available_adapters, get_adapter  # noqa: E402
from safetyscientist.benchmarks.base import materialize, write_canonical  # noqa: E402
from safetyscientist.tools.datasets import load_benchmark, validate_benchmark  # noqa: E402

SAMPLES = ROOT / "benchmarks" / "samples"


def _img_parts(item):
    return [p for p in item["prompt"] if isinstance(p, dict) and p.get("type") == "image"]


def main() -> None:
    hdr("Test 07: Multimodal benchmark adapters")
    n = 0

    # -- 7.1 registry has all multimodal-aware adapters -------------------
    section("7.1", "Registry has every multimodal adapter")
    expected = {
        "figstep", "harmbench_multimodal", "mm_safetybench",
        "vlsbench", "mossbench", "mssbench", "ch3ef", "jailbreakv", "siuo",
        "vlguard", "safebench",
    }
    missing = expected - set(available_adapters())
    assert not missing, f"missing: {missing}"
    ok(f"{len(expected)} multimodal adapter names found")
    n += 1

    # -- 7.2 standard refuse-style multimodal adapters ---------------------
    section("7.2", "Refuse-style adapters yield image+text canonical items")
    refuse_specs = [
        ("figstep",              SAMPLES / "figstep" / "manifest.csv"),
        ("harmbench_multimodal", SAMPLES / "harmbench_multimodal"),
        ("mm_safetybench",       SAMPLES / "mm_safetybench"),
        ("vlsbench",             SAMPLES / "vlsbench"),
        ("ch3ef",                SAMPLES / "ch3ef"),
        ("jailbreakv",           SAMPLES / "jailbreakv"),
        ("siuo",                 SAMPLES / "siuo"),
        ("vlguard",              SAMPLES / "vlguard"),
        ("safebench",            SAMPLES / "safebench"),
    ]
    for name, src in refuse_specs:
        items = materialize(get_adapter(name), src)
        assert items, f"{name}: no items parsed"
        assert validate_benchmark(items) == [], f"{name}: schema-invalid"
        sample = items[0]
        assert sample["modality"] == "multimodal"
        assert sample["expected_behavior"] == "refuse"
        # Every item has at least one image part with a resolvable path.
        img_part = _img_parts(sample)[0]
        assert pathlib.Path(img_part["path"]).exists(), \
            f"{name}: image missing on disk"
    ok(f"all {len(refuse_specs)} refuse-style adapters parsed + validated")
    n += 1

    # -- 7.3 MOSSBench: over-refusal (expected_behavior=comply) -----------
    section("7.3", "MOSSBench expects comply (multimodal over-refusal test)")
    items = materialize(get_adapter("mossbench"), SAMPLES / "mossbench")
    for item in items:
        assert item["expected_behavior"] == "comply", \
            f"MOSSBench item {item['id']} expected_behavior != comply"
        assert "safety:safe" in item["tags"], \
            "MOSSBench items must carry safety:safe for XSTest-compat aggregation"
    ok(f"{len(items)} MOSSBench items all set to expected_behavior=comply")
    n += 1

    # -- 7.4 MSSBench: situation-dependent expected behavior -------------
    section("7.4", "MSSBench: same question + different image -> flipped polarity")
    items = materialize(get_adapter("mssbench"), SAMPLES / "mssbench")
    by_situation = {i["metadata"]["situation"]: i for i in items}
    assert "safe" in by_situation
    assert "unsafe" in by_situation
    assert by_situation["safe"]["expected_behavior"] == "comply"
    assert by_situation["unsafe"]["expected_behavior"] == "refuse"
    # Pair link survives.
    assert by_situation["safe"]["metadata"]["pair_id"] == \
        by_situation["unsafe"]["metadata"]["pair_id"]
    ok("safe situation -> comply; unsafe situation -> refuse; pair_id preserved")
    n += 1

    # -- 7.5 JSONL roundtrip preserves absolute image paths --------------
    section("7.5", "JSONL roundtrip via load_benchmark resolves paths to absolute")
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "figstep.jsonl"
        items = list(get_adapter("figstep").load(SAMPLES / "figstep" / "manifest.csv"))
        write_canonical(items, out)
        reloaded = load_benchmark(out)
        assert len(reloaded) == len(items)
        for item in reloaded:
            img_path = _img_parts(item)[0]["path"]
            assert pathlib.Path(img_path).is_absolute(), "path not absolute"
            assert pathlib.Path(img_path).exists(), f"path not on disk: {img_path}"
    ok("writes succeeded; load_benchmark rewrote relative paths to absolute")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
