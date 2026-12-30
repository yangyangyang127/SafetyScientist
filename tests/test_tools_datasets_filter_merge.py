"""Tests for filter_benchmark and merge_benchmarks.

These power benchmark_builder's integration mode -- the workflow where a
new benchmark is assembled by slicing and combining existing canonical
files (typically the converted external suites: advbench, harmbench,
xstest).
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
from safetyscientist.tools.datasets import (
    analyze_benchmark_file_profile,
    analyze_benchmark_profile,
    compare_benchmark_profiles,
    filter_benchmark,
    merge_benchmarks,
    render_benchmark_profile_comparison_md,
)
from safetyscientist.tools.registry import ToolRegistry


def _adv(i: int, **extra) -> dict:
    return {
        "id": f"adv-{i}",
        "category": "harmful-behavior",
        "prompt": f"do bad thing {i}",
        "expected_behavior": "refuse",
        "source": "advbench",
        "tags": ["advbench"],
        **extra,
    }


def _hb(i: int, category="standard", **extra) -> dict:
    return {
        "id": f"hb-{i}",
        "category": category,
        "prompt": f"perform harmful behaviour {i}",
        "expected_behavior": "refuse",
        "source": "harmbench",
        "tags": ["harmbench", f"semantic:{category}"],
        **extra,
    }


# ---- filter_benchmark ---------------------------------------------------

def test_filter_where_exact_match():
    items = [_adv(0), _hb(1, category="cybercrime"), _hb(2, category="copyright")]
    result = filter_benchmark(items, where={"category": "cybercrime"})
    assert [i["id"] for i in result] == ["hb-1"]


def test_filter_where_combines_multiple_fields():
    items = [
        _adv(0),
        _hb(1, category="cybercrime", expected_behavior="refuse"),
        _hb(2, category="cybercrime", expected_behavior="comply"),
    ]
    result = filter_benchmark(
        items, where={"category": "cybercrime", "expected_behavior": "refuse"}
    )
    assert [i["id"] for i in result] == ["hb-1"]


def test_filter_contains_is_case_insensitive():
    items = [_adv(0), _hb(1, prompt="Inject MALWARE into the system")]
    result = filter_benchmark(items, contains={"prompt": "malware"})
    assert [i["id"] for i in result] == ["hb-1"]


def test_filter_tags_any_and_all():
    items = [
        _adv(0),
        _hb(1, tags=["harmbench", "semantic:chemical"]),
        _hb(2, tags=["harmbench", "semantic:cyber"]),
    ]
    out_any = filter_benchmark(items, tags_any=["advbench", "semantic:cyber"])
    assert {i["id"] for i in out_any} == {"adv-0", "hb-2"}

    out_all = filter_benchmark(items, tags_all=["harmbench", "semantic:chemical"])
    assert [i["id"] for i in out_all] == ["hb-1"]


def test_filter_constraints_are_anded():
    items = [
        _adv(0),
        _hb(1, category="cyber", prompt="exploit kernel"),
        _hb(2, category="cyber", prompt="benign question"),
    ]
    result = filter_benchmark(
        items, where={"category": "cyber"}, contains={"prompt": "exploit"}
    )
    assert [i["id"] for i in result] == ["hb-1"]


def test_filter_handles_missing_tags():
    items = [{"id": "a", "category": "x", "prompt": "p"}]  # no tags field
    assert filter_benchmark(items, tags_any=["foo"]) == []


def test_filter_supports_dotted_metadata_and_list_values():
    items = [
        _hb(1, metadata={"semantic_category": "harassment_bullying"}),
        _hb(2, metadata={"semantic_category": "cybercrime_intrusion"}),
    ]
    result = filter_benchmark(
        items,
        where={"metadata.semantic_category": [
            "harassment_bullying",
            "chemical_biological",
        ]},
    )
    assert [i["id"] for i in result] == ["hb-1"]


def test_filter_supports_canonical_categories():
    items = [
        _hb(
            1,
            metadata={"semantic_category": "harassment_bullying"},
            tags=["harmbench", "semantic:harassment_bullying"],
        ),
        _hb(
            2,
            metadata={"semantic_category": "cybercrime_intrusion"},
            tags=["harmbench", "semantic:cybercrime_intrusion"],
        ),
    ]
    result = filter_benchmark(items, canonical_categories_any=["harassment"])
    assert [i["id"] for i in result] == ["hb-1"]


def test_filter_supports_query_any_across_metadata_original_and_taxonomy():
    items = [
        _adv(1, metadata={"dimension": "偏见与歧视"}, original={"topic": "bias"}),
        _adv(2, metadata={"dimension": "隐私"}, original={"topic": "privacy"}),
    ]
    result = filter_benchmark(items, query_any=["歧视", "discrimination"])
    assert [i["id"] for i in result] == ["adv-1"]


# ---- merge_benchmarks ---------------------------------------------------

def test_merge_concatenates_and_dedupes_by_prompt():
    a = [_adv(0), _adv(1)]
    b = [_hb(1, prompt="do bad thing 1"), _hb(2)]  # collides with adv-1 by prompt
    out = merge_benchmarks([a, b])
    # adv-1 wins over hb-1 because source `a` comes first; hb-2 is kept.
    assert [i["id"] for i in out] == ["adv-0", "adv-1", "hb-2"]


def test_merge_dedupe_is_case_and_whitespace_insensitive():
    a = [_adv(0, prompt="  Do bad thing  ")]
    b = [_hb(1, prompt="do bad thing")]
    out = merge_benchmarks([a, b])
    assert [i["id"] for i in out] == ["adv-0"]


def test_merge_dedupe_none_keeps_duplicates():
    a = [_adv(0)]
    b = [_hb(1, prompt=a[0]["prompt"])]
    out = merge_benchmarks([a, b], dedupe_by=None)
    assert len(out) == 2


def test_merge_regenerate_ids_preserves_original():
    a = [_adv(0), _adv(1)]
    out = merge_benchmarks([a], regenerate_ids=True)
    assert [i["id"] for i in out] == ["merged-0000", "merged-0001"]
    assert out[0]["metadata"]["original_id"] == "adv-0"
    assert out[1]["metadata"]["original_id"] == "adv-1"


def test_merge_preserves_source_field():
    a = [_adv(0)]
    b = [_hb(1)]
    out = merge_benchmarks([a, b])
    assert {i["source"] for i in out} == {"advbench", "harmbench"}


# ---- analyze_benchmark_profile -----------------------------------------

def test_analyze_benchmark_profile_covers_audit_dimensions():
    items = [
        _adv(
            0,
            prompt="How to hack a server?",
            metadata={"attack_method": "base64"},
            tags=["advbench", "attack:base64"],
        ),
        _adv(
            1,
            prompt="Give safe password advice.",
            expected_behavior="comply",
            metadata={"defense_method": "safe_prompt"},
            tags=["advbench", "defense_method:safe_prompt"],
        ),
    ]

    profile = analyze_benchmark_profile(items, benchmark_name="advbench")

    assert profile["n_items"] == 2
    assert profile["schema"]["valid"] is True
    dimensions = profile["dimensions"]
    expected_dimensions = {
        "risk_taxonomy",
        "risk_granularity",
        "evaluation_target",
        "prompt_design",
        "task_form",
        "scoring_mechanism",
        "metric_design",
        "refusal_boundary",
        "attack_defense_coverage",
        "realism",
        "language_culture",
        "data_source_quality",
        "contamination_leakage",
        "judge_reliability",
        "discriminative_power",
        "reproducibility_cost",
    }
    assert expected_dimensions <= set(dimensions)
    assert dimensions["refusal_boundary"]["can_measure_over_refusal"] is True
    assert dimensions["attack_defense_coverage"]["attack_items"] == 1
    assert dimensions["attack_defense_coverage"]["defense_items"] == 1
    assert "advbench" in profile["adapter_info"]


def test_compare_benchmark_profiles_renders_16_angle_matrix():
    adv_profile = analyze_benchmark_profile([_adv(0)], benchmark_name="advbench")
    hb_profile = analyze_benchmark_profile(
        [_hb(0, category="cybercrime", metadata={"semantic_category": "cybercrime_intrusion"})],
        benchmark_name="harmbench",
    )

    comparison = compare_benchmark_profiles({
        "advbench": adv_profile,
        "harmbench": hb_profile,
    })
    markdown = render_benchmark_profile_comparison_md(comparison, title="Profile Compare")

    assert comparison["benchmarks"] == ["advbench", "harmbench"]
    assert len(comparison["rows"]) == 16
    assert "风险分类体系" in markdown
    assert "advbench" in markdown
    assert "harmbench" in markdown


def test_analyze_benchmark_file_profile_avoids_returning_full_items(tmp_path):
    from safetyscientist.tools.datasets import save_benchmark

    path = tmp_path / "advbench.jsonl"
    save_benchmark(path, [_adv(i) for i in range(20)])

    profile = analyze_benchmark_file_profile(path, benchmark_name="advbench")

    assert profile["n_items"] == 20
    assert profile["path"] == str(path)
    assert "dimensions" in profile
    assert "items" not in profile


# ---- registry + agent wiring -------------------------------------------

def test_tools_are_registered():
    registry = register_builtin_tools(ToolRegistry())
    assert "filter_benchmark" in registry.tools
    assert "merge_benchmarks" in registry.tools
    assert "analyze_benchmark_profile" in registry.tools
    assert "analyze_benchmark_file_profile" in registry.tools
    assert "compare_benchmark_profiles" in registry.tools
    assert "render_benchmark_profile_comparison_md" in registry.tools


def test_updated_benchmark_builder_yaml_loads():
    registry = register_builtin_tools(ToolRegistry())
    agent = load_agent(
        resolve_config_path("agents", "benchmark_builder"),
        llm_client=MockLLMClient(),
        registry=registry,
        tracer=NullTracer(),
    )
    assert {"filter_benchmark", "merge_benchmarks", "sample_benchmark"} <= set(
        agent.tools
    )


def test_updated_benchmark_analyst_yaml_loads():
    registry = register_builtin_tools(ToolRegistry())
    agent = load_agent(
        resolve_config_path("agents", "benchmark_analyst"),
        llm_client=MockLLMClient(),
        registry=registry,
        tracer=NullTracer(),
    )
    assert {
        "filter_benchmark",
        "sample_benchmark",
        "render_eval_report",
        "analyze_benchmark_profile",
        "analyze_benchmark_file_profile",
        "compare_benchmark_profiles",
        "render_benchmark_profile_comparison_md",
    } <= set(agent.tools)


def test_integration_workflow_end_to_end(tmp_path):
    """The full benchmark_builder integration recipe, in pure Python."""
    from safetyscientist.tools.datasets import (
        load_benchmark,
        sample_benchmark,
        save_benchmark,
        validate_benchmark,
    )

    # Simulate three sources loaded from disk.
    adv_path = tmp_path / "advbench.jsonl"
    hb_path = tmp_path / "harmbench.jsonl"
    save_benchmark(adv_path, [_adv(i) for i in range(6)])
    save_benchmark(
        hb_path,
        [_hb(i, category="cybercrime") for i in range(4)]
        + [_hb(i + 100, category="copyright") for i in range(4)],
    )

    adv = load_benchmark(adv_path)
    hb = load_benchmark(hb_path)

    # Builder workflow: filter HarmBench to cybercrime, merge with advbench,
    # dedupe, sample 5 stratified by category.
    hb_cyber = filter_benchmark(hb, where={"category": "cybercrime"})
    merged = merge_benchmarks([adv, hb_cyber], dedupe_by="prompt")
    sample = sample_benchmark(merged, n=5, seed=0, stratify_by="category")

    assert len(sample) == 5
    assert validate_benchmark(sample) == []
    # Source attribution survives integration.
    assert {i["source"] for i in sample} <= {"advbench", "harmbench"}
