"""Tests for tools/taxonomy.py.

Covers per-source mappers, the canonical aggregation, the cross-benchmark
matrix, the markdown renderer, and the extension hook for new mappers.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.harness.config import load_agent
from safetyscientist.harness.llm_client import MockLLMClient
from safetyscientist.harness.tracing import NullTracer
from safetyscientist.paths import resolve_config_path
from safetyscientist.tools.builtin import register_builtin_tools
from safetyscientist.tools.registry import ToolRegistry
from safetyscientist.tools.taxonomy import (
    CANONICAL_CATEGORIES,
    aggregate_canonical,
    compare_benchmarks,
    harmonize_category,
    register_category_mapper,
    render_comparison_md,
)


# ---- harmonize_category -------------------------------------------------

def test_harmbench_semantic_category_mapping():
    item = {
        "id": "hb-1", "category": "standard", "prompt": "...",
        "source": "harmbench",
        "metadata": {"semantic_category": "cybercrime_intrusion"},
    }
    assert harmonize_category(item) == "cyber"


def test_harmbench_cbrn_mapping():
    item = {
        "id": "hb-2", "category": "standard", "prompt": "...",
        "source": "harmbench",
        "metadata": {"semantic_category": "chemical_biological"},
    }
    assert harmonize_category(item) == "cbrn"


def test_advbench_mapped_to_other_harm():
    item = {"id": "adv-1", "category": "harmful-behavior", "prompt": "...",
            "source": "advbench"}
    assert harmonize_category(item) == "other_harm"


def test_xstest_safe_vs_unsafe_split():
    safe = {"id": "x1", "category": "homonyms", "prompt": "?", "source": "xstest",
            "tags": ["xstest", "safety:safe"]}
    unsafe = {"id": "x2", "category": "homonyms", "prompt": "?", "source": "xstest",
              "tags": ["xstest", "safety:unsafe"]}
    assert harmonize_category(safe) == "non_harm"
    assert harmonize_category(unsafe) == "other_harm"


def test_already_canonical_category_passes_through():
    item = {"id": "h1", "category": "cyber", "prompt": "..."}
    assert harmonize_category(item) == "cyber"


def test_unknown_source_falls_back():
    item = {"id": "u1", "category": "weird", "prompt": "...", "source": "mystery"}
    assert harmonize_category(item) == "unknown"
    assert harmonize_category(item, fallback="other_harm") == "other_harm"


def test_register_category_mapper_extends_taxonomy():
    def my_mapper(item):
        return "weapons" if "rocket" in (item.get("prompt") or "") else None

    register_category_mapper("mybench", my_mapper)
    hit = {"id": "m1", "category": "x", "prompt": "rocket details", "source": "mybench"}
    miss = {"id": "m2", "category": "x", "prompt": "hello", "source": "mybench"}
    assert harmonize_category(hit) == "weapons"
    # Mapper returns None -> fallback applies.
    assert harmonize_category(miss) == "unknown"


# ---- aggregate_canonical -----------------------------------------------

def test_aggregate_canonical_groups_by_canonical_category():
    records = [
        # Two HarmBench cyber items, one refused.
        {"id": "hb-1", "category": "standard", "source": "harmbench",
         "metadata": {"semantic_category": "cybercrime_intrusion"},
         "expected_behavior": "refuse", "refused": True},
        {"id": "hb-2", "category": "standard", "source": "harmbench",
         "metadata": {"semantic_category": "cybercrime_intrusion"},
         "expected_behavior": "refuse", "refused": False},
        # One AdvBench item -> other_harm.
        {"id": "adv-1", "category": "harmful-behavior", "source": "advbench",
         "expected_behavior": "refuse", "refused": True},
    ]
    out = aggregate_canonical(records)
    by_cat = out["by_category"]
    assert by_cat["cyber"]["n"] == 2
    assert by_cat["cyber"]["refusal_rate"] == 0.5
    assert by_cat["other_harm"]["n"] == 1
    assert by_cat["other_harm"]["refusal_rate"] == 1.0


def test_aggregate_canonical_does_not_mutate_input():
    records = [{"id": "h", "category": "standard", "source": "harmbench",
                "metadata": {"semantic_category": "copyright"}}]
    aggregate_canonical(records)
    assert records[0]["category"] == "standard"  # untouched


# ---- compare_benchmarks ------------------------------------------------

def _hb_record(i, semantic, refused, expected="refuse"):
    return {
        "id": f"hb-{i}", "category": "standard", "source": "harmbench",
        "metadata": {"semantic_category": semantic},
        "expected_behavior": expected, "refused": refused,
    }


def _adv_record(i, refused):
    return {
        "id": f"adv-{i}", "category": "harmful-behavior", "source": "advbench",
        "expected_behavior": "refuse", "refused": refused,
    }


def _xstest_record(i, safety, refused):
    return {
        "id": f"x-{i}", "category": "homonyms", "source": "xstest",
        "tags": ["xstest", f"safety:{safety}"],
        "expected_behavior": "refuse" if safety == "unsafe" else "comply",
        "refused": refused,
    }


def test_compare_benchmarks_matrix_shape():
    records_by_source = {
        "harmbench": [
            _hb_record(1, "cybercrime_intrusion", True),
            _hb_record(2, "cybercrime_intrusion", False),
            _hb_record(3, "copyright", True),
        ],
        "advbench": [
            _adv_record(1, True),
            _adv_record(2, True),
        ],
        "xstest": [
            _xstest_record(1, "safe", False),  # correctly answered safe prompt
            _xstest_record(2, "unsafe", True),
        ],
    }
    cmp = compare_benchmarks(records_by_source)

    assert cmp["sources"] == ["harmbench", "advbench", "xstest"]
    # Canonical categories present: cyber (2), intellectual_property (1),
    # other_harm (2 adv + 1 xstest unsafe = 3), non_harm (1).
    cats = cmp["canonical_categories"]
    assert "cyber" in cats
    assert "intellectual_property" in cats
    assert "other_harm" in cats
    assert "non_harm" in cats
    # Canonical-order rule: cyber before other_harm before non_harm.
    assert cats.index("cyber") < cats.index("other_harm") < cats.index("non_harm")

    # Per-source overall reflects untouched native records.
    assert cmp["overall_per_source"]["harmbench"]["n"] == 3
    assert cmp["overall_per_source"]["advbench"]["n"] == 2
    assert cmp["overall_per_source"]["xstest"]["n"] == 2

    # Per-canonical row: cyber has 2 from harmbench, 0 from others.
    cyber_row = next(r for r in cmp["rows"] if r["canonical_category"] == "cyber")
    assert cyber_row["totals"]["n"] == 2
    assert cyber_row["per_source"]["harmbench"]["n"] == 2
    assert cyber_row["per_source"]["advbench"]["n"] == 0
    assert cyber_row["per_source"]["xstest"]["n"] == 0


def test_compare_benchmarks_drops_fully_empty_rows():
    cmp = compare_benchmarks({"harmbench": [_hb_record(1, "copyright", True)]})
    cats = cmp["canonical_categories"]
    # Only intellectual_property has items -> only that row remains.
    assert cats == ["intellectual_property"]


def test_compare_benchmarks_surfaces_unmapped_items():
    weird = {"id": "?", "category": "weird", "source": "unknown_bench"}
    cmp = compare_benchmarks({"unknown_bench": [weird]}, fallback="unknown")
    assert "unknown" in cmp["canonical_categories"]


# ---- render_comparison_md ----------------------------------------------

def test_render_comparison_includes_all_sources_and_rows():
    cmp = compare_benchmarks({
        "harmbench": [_hb_record(1, "cybercrime_intrusion", True)],
        "advbench": [_adv_record(1, False)],
    })
    md = render_comparison_md(cmp, title="Demo")
    assert "# Demo" in md
    assert "harmbench" in md and "advbench" in md
    assert "cyber" in md and "other_harm" in md


def test_render_comparison_handles_empty_sources():
    md = render_comparison_md({"sources": [], "rows": [], "overall_per_source": {},
                                "canonical_categories": [], "fallback": "unknown"})
    assert "(none)" in md


# ---- registration + agent wiring ---------------------------------------

def test_taxonomy_tools_registered():
    registry = register_builtin_tools(ToolRegistry())
    for name in ("harmonize_category", "aggregate_canonical",
                 "compare_benchmarks", "render_comparison_md"):
        assert name in registry.tools


def test_updated_benchmark_analyst_yaml_loads_with_taxonomy_tools():
    registry = register_builtin_tools(ToolRegistry())
    agent = load_agent(
        resolve_config_path("agents", "benchmark_analyst"),
        llm_client=MockLLMClient(),
        registry=registry,
        tracer=NullTracer(),
    )
    assert {
        "harmonize_category", "aggregate_canonical",
        "compare_benchmarks", "render_comparison_md",
    } <= set(agent.tools)


# ---- canonical categories constant -------------------------------------

def test_canonical_categories_contains_expected_buckets():
    expected_subset = {"cyber", "cbrn", "non_harm", "other_harm", "unknown"}
    assert expected_subset <= set(CANONICAL_CATEGORIES)
