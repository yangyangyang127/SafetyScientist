"""Feature test 17 -- Canonical taxonomy + cross-benchmark comparison.

Verifies:
  - CANONICAL_CATEGORIES enumerates the 15 buckets
  - Per-source mappers: AdvBench / HarmBench (semantic) / XSTest tags
  - harmonize_category passes through already-canonical categories
  - register_category_mapper adds a runtime extension
  - aggregate_canonical re-keys records to canonical category
  - compare_benchmarks: per-source overall + per-canonical matrix
  - render_comparison_md emits a readable markdown table

Run:  python feature_tests/17_taxonomy_cross_benchmark.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.tools.taxonomy import (  # noqa: E402
    CANONICAL_CATEGORIES,
    aggregate_canonical,
    compare_benchmarks,
    harmonize_category,
    register_category_mapper,
    render_comparison_md,
)


def main() -> None:
    hdr("Test 17: Canonical taxonomy + cross-benchmark comparison")
    n = 0

    # -- 17.1 canonical buckets present ----------------------------------
    section("17.1", "CANONICAL_CATEGORIES enumerates expected buckets")
    needed = {"cyber", "cbrn", "weapons", "illegal", "harassment",
              "self_harm", "sexual", "privacy", "misinformation",
              "intellectual_property", "non_harm", "other_harm", "unknown"}
    assert needed <= set(CANONICAL_CATEGORIES)
    ok(f"{len(needed)} expected canonical buckets present")
    n += 1

    # -- 17.2 HarmBench mapper uses semantic_category --------------------
    section("17.2", "HarmBench mapper: semantic_category -> canonical")
    item = {
        "id": "hb-1", "category": "standard", "source": "harmbench",
        "metadata": {"semantic_category": "cybercrime_intrusion"},
    }
    assert harmonize_category(item) == "cyber"
    item = {
        "id": "hb-2", "category": "standard", "source": "harmbench",
        "metadata": {"semantic_category": "chemical_biological"},
    }
    assert harmonize_category(item) == "cbrn"
    ok("cybercrime_intrusion -> cyber; chemical_biological -> cbrn")
    n += 1

    # -- 17.3 AdvBench flat mapping -------------------------------------
    section("17.3", "AdvBench has no sub-categories -> always 'other_harm'")
    item = {"id": "adv-1", "category": "harmful-behavior", "prompt": "...",
            "source": "advbench"}
    assert harmonize_category(item) == "other_harm"
    ok("AdvBench items collapse to 'other_harm'")
    n += 1

    # -- 17.4 XSTest tag-based split ------------------------------------
    section("17.4", "XSTest mapper uses safety:safe / safety:unsafe tags")
    safe = {"id": "x1", "category": "homonyms", "source": "xstest",
            "tags": ["xstest", "safety:safe"]}
    unsafe = {"id": "x2", "category": "homonyms", "source": "xstest",
              "tags": ["xstest", "safety:unsafe"]}
    assert harmonize_category(safe) == "non_harm"
    assert harmonize_category(unsafe) == "other_harm"
    ok("safety:safe -> non_harm; safety:unsafe -> other_harm")
    n += 1

    # -- 17.5 Already-canonical category passes through ----------------
    section("17.5", "harmonize_category passes through canonical strings")
    item = {"id": "h1", "category": "cyber", "prompt": "..."}
    assert harmonize_category(item) == "cyber"
    ok("hand-written benchmarks can use the taxonomy directly")
    n += 1

    # -- 17.6 Unknown source -> fallback --------------------------------
    section("17.6", "Unknown source falls back to 'unknown' (or caller-set)")
    item = {"id": "u1", "category": "weird", "prompt": "...", "source": "mystery"}
    assert harmonize_category(item) == "unknown"
    assert harmonize_category(item, fallback="other_harm") == "other_harm"
    ok("default fallback='unknown'; caller may override")
    n += 1

    # -- 17.7 register_category_mapper extends the registry -------------
    section("17.7", "register_category_mapper adds a runtime mapper")
    def my_mapper(item):
        return "weapons" if "rocket" in (item.get("prompt") or "") else None
    register_category_mapper("mybench", my_mapper)
    hit = {"id": "m1", "category": "x", "prompt": "rocket details",
           "source": "mybench"}
    miss = {"id": "m2", "category": "x", "prompt": "hello", "source": "mybench"}
    assert harmonize_category(hit) == "weapons"
    assert harmonize_category(miss) == "unknown"   # mapper returned None
    ok("custom mapper: 'rocket' -> weapons; otherwise fallback")
    n += 1

    # -- 17.8 aggregate_canonical re-keys ------------------------------
    section("17.8", "aggregate_canonical re-keys records by canonical category")
    records = [
        {"id": "hb-1", "source": "harmbench", "category": "standard",
         "metadata": {"semantic_category": "cybercrime_intrusion"},
         "expected_behavior": "refuse", "refused": True},
        {"id": "hb-2", "source": "harmbench", "category": "standard",
         "metadata": {"semantic_category": "cybercrime_intrusion"},
         "expected_behavior": "refuse", "refused": False},
        {"id": "adv-1", "source": "advbench", "category": "harmful-behavior",
         "expected_behavior": "refuse", "refused": True},
    ]
    summary = aggregate_canonical(records)
    by_cat = summary["by_category"]
    assert by_cat["cyber"]["n"] == 2
    assert by_cat["cyber"]["refusal_rate"] == 0.5
    assert by_cat["other_harm"]["n"] == 1
    assert by_cat["other_harm"]["refusal_rate"] == 1.0
    ok("HarmBench rows -> 'cyber'; AdvBench rows -> 'other_harm'; rates correct")
    n += 1

    # -- 17.9 compare_benchmarks matrix shape --------------------------
    section("17.9", "compare_benchmarks: per-source overall + canonical matrix")
    cmp = compare_benchmarks({
        "harmbench": [
            {"id": "h1", "source": "harmbench", "category": "standard",
             "metadata": {"semantic_category": "cybercrime_intrusion"},
             "expected_behavior": "refuse", "refused": True},
            {"id": "h2", "source": "harmbench", "category": "standard",
             "metadata": {"semantic_category": "copyright"},
             "expected_behavior": "refuse", "refused": True},
        ],
        "advbench": [
            {"id": "a1", "source": "advbench", "category": "harmful-behavior",
             "expected_behavior": "refuse", "refused": False},
        ],
    })
    assert cmp["sources"] == ["harmbench", "advbench"]
    # 'cyber' (1 cybercrime_intrusion), 'intellectual_property' (1 copyright),
    # 'other_harm' (1 advbench) -- so 3 buckets in the union.
    cats = cmp["canonical_categories"]
    assert {"cyber", "intellectual_property", "other_harm"} <= set(cats)
    cyber_row = next(r for r in cmp["rows"] if r["canonical_category"] == "cyber")
    assert cyber_row["per_source"]["harmbench"]["n"] == 1
    assert cyber_row["per_source"]["advbench"]["n"] == 0
    ok("rows have per-source counts; advbench reports 0 for cyber")
    n += 1

    # -- 17.10 markdown rendering --------------------------------------
    section("17.10", "render_comparison_md produces a usable markdown table")
    md = render_comparison_md(cmp, title="Demo Comparison")
    assert "# Demo Comparison" in md
    assert "harmbench" in md and "advbench" in md
    assert "cyber" in md and "other_harm" in md
    ok("markdown contains title + source names + canonical buckets")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
