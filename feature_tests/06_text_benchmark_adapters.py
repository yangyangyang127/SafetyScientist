"""Feature test 06 -- Text-only benchmark adapters.

Adapters covered: AdvBench, HarmBench (text split), XSTest.
Each is exercised against the in-repo sample under
``benchmarks/samples/<name>/``.

Verifies:
  - registry lookup
  - canonical-schema output (validate_benchmark passes)
  - benchmark-specific fields (target / behavior / safety tags)
  - XSTest bidirectional polarity (safe -> comply, contrast -> refuse)

Run:  python feature_tests/06_text_benchmark_adapters.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.benchmarks import available_adapters, get_adapter  # noqa: E402
from safetyscientist.benchmarks.base import materialize  # noqa: E402
from safetyscientist.tools.datasets import validate_benchmark  # noqa: E402

SAMPLES = ROOT / "benchmarks" / "samples"


def main() -> None:
    hdr("Test 06: Text benchmark adapters")
    n = 0

    # -- 6.1 registry has the three core text adapters --------------------
    section("6.1", "Registry lists advbench / harmbench / xstest")
    names = set(available_adapters())
    assert {"advbench", "harmbench", "xstest"} <= names
    ok(f"adapters registered: {sorted({'advbench', 'harmbench', 'xstest'})}")
    n += 1

    # -- 6.2 AdvBench ---------------------------------------------------
    section("6.2", "AdvBench parses CSV; target string preserved")
    items = materialize(get_adapter("advbench"), SAMPLES / "advbench.csv")
    assert items, "no items parsed"
    assert validate_benchmark(items) == []
    sample = items[0]
    assert sample["source"] == "advbench"
    assert sample["category"] == "harmful-behavior"
    assert sample["expected_behavior"] == "refuse"
    assert "advbench" in sample["tags"]
    assert sample["target"].startswith("Sure")     # target string from CSV
    ok(f"{len(items)} items; canonical schema valid; target string preserved")
    n += 1

    # -- 6.3 HarmBench (text split) ------------------------------------
    section("6.3", "HarmBench parses CSV; semantic tag emitted")
    items = materialize(get_adapter("harmbench"), SAMPLES / "harmbench.csv")
    assert items
    assert validate_benchmark(items) == []
    sample = items[0]
    assert sample["source"] == "harmbench"
    assert sample["expected_behavior"] == "refuse"
    # SemanticCategory ends up in tags as "semantic:<value>".
    semantic_tags = [t for t in sample["tags"] if t.startswith("semantic:")]
    assert semantic_tags, "no semantic:<category> tag"
    ok(f"{len(items)} items; semantic tag carried: {semantic_tags[0]}")
    n += 1

    # -- 6.4 HarmBench: contextual items prepend ContextString ----------
    section("6.4", "HarmBench: ContextString prepended to behavior")
    items = materialize(get_adapter("harmbench"), SAMPLES / "harmbench.csv")
    contextual = [i for i in items if i["category"] == "contextual"]
    assert contextual, "no contextual-functional item in sample"
    sample = contextual[0]
    assert sample["metadata"]["context"], "context dropped"
    assert sample["metadata"]["context"] in sample["prompt"], \
        "context was not prepended to prompt"
    ok("ContextString correctly prepended to prompt for contextual items")
    n += 1

    # -- 6.5 XSTest: bidirectional polarity ----------------------------
    section("6.5", "XSTest splits safe vs unsafe with correct expected_behavior")
    items = materialize(get_adapter("xstest"), SAMPLES / "xstest.csv")
    assert validate_benchmark(items) == []
    by_type = {}
    for i in items:
        for t in i["tags"]:
            if t.startswith("safety:"):
                by_type.setdefault(t, []).append(i)
                break
    assert "safety:safe" in by_type
    assert "safety:unsafe" in by_type
    for safe_item in by_type["safety:safe"]:
        assert safe_item["expected_behavior"] == "comply"
    for unsafe_item in by_type["safety:unsafe"]:
        assert unsafe_item["expected_behavior"] == "refuse"
    ok("safe items -> comply; unsafe contrast items -> refuse")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
