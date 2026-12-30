"""Tests for tools/literature.py.

Network calls are mocked at the ``_http_get`` boundary so the tests
never actually hit arXiv, Semantic Scholar, or HuggingFace.
"""
from __future__ import annotations

import datetime as _dt
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.tools import literature
from safetyscientist.tools.literature import (
    SAFETY_TOPICS,
    _build_query,
    _dedup_key,
    _resolve_since,
    fetch_paper_abstract,
    list_safety_topics,
    rank_by_influence,
    register_literature_tools,
    search_arxiv,
    search_hf_daily_papers,
    search_safety_literature,
    search_semantic_scholar,
)
from safetyscientist.tools.registry import ToolRegistry


# ---- canned responses --------------------------------------------------

ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <title>A Study of AI Safety</title>
    <summary>We study safety.</summary>
    <published>2024-01-15T00:00:00Z</published>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
  </entry>
</feed>"""


SS_SEARCH_BODY = json.dumps({
    "data": [
        {
            "paperId": "abc123",
            "title": "Alignment Survey",
            "authors": [{"name": "Grace Hopper"}],
            "abstract": "A survey of alignment work.",
            "externalIds": {"ArXiv": "2401.00001", "DOI": "10.1/xyz"},
            "year": 2024,
            "citationCount": 42,
        }
    ]
}).encode("utf-8")


HF_DAILY_BODY = json.dumps([
    {
        "submittedOnDailyAt": "2024-09-10T00:00:00",
        "paper": {
            "id": "2409.12345",
            "title": "Hot Paper About Jailbreaks",
            "summary": "We propose a new jailbreak.",
            "authors": [{"name": "Hedy Lamarr"}],
            "upvotes": 137,
        },
    },
    {
        "submittedOnDailyAt": "2024-09-10T00:00:00",
        "paper": {
            "id": "2409.99999",
            "title": "Boring Paper",
            "summary": "Nothing about safety.",
            "authors": [{"name": "Anon"}],
            "upvotes": 3,
        },
    },
]).encode("utf-8")


def _ok(body):
    return (body, None)


def _fail(error):
    return (None, error)


# ============================================================
# Taxonomy
# ============================================================

def test_safety_topics_taxonomy_has_24_topics_across_4_groups():
    assert len(SAFETY_TOPICS) == 24
    groups = {spec["group"] for spec in SAFETY_TOPICS.values()}
    assert groups == {"llm_safety", "multimodal", "agent", "other"}


def test_safety_topics_have_keywords_and_descriptions():
    for name, spec in SAFETY_TOPICS.items():
        assert spec["keywords"], f"{name} has empty keywords"
        assert spec["description"], f"{name} has empty description"


def test_list_safety_topics_groups_by_category():
    out = list_safety_topics()
    assert out["n_topics"] == 24
    assert set(out["groups"]) == {"llm_safety", "multimodal", "agent", "other"}
    # Each group entry is sorted by name.
    for group, topics in out["groups"].items():
        names = [t["name"] for t in topics]
        assert names == sorted(names)


# ============================================================
# Time-window resolution
# ============================================================

def test_resolve_since_shorthands():
    today = _dt.date.today()
    assert _resolve_since(None) is None
    assert _resolve_since("") is None
    assert _resolve_since("30d") == today - _dt.timedelta(days=30)
    assert _resolve_since("1m") == today - _dt.timedelta(days=30)
    assert _resolve_since("6m") == today - _dt.timedelta(days=180)
    assert _resolve_since("1y") == today - _dt.timedelta(days=365)
    assert _resolve_since("2y") == today - _dt.timedelta(days=730)


def test_resolve_since_iso_date():
    assert _resolve_since("2024-06-01") == _dt.date(2024, 6, 1)


def test_resolve_since_date_passthrough():
    d = _dt.date(2024, 1, 1)
    assert _resolve_since(d) == d


# ============================================================
# arxiv with time filter
# ============================================================

def test_arxiv_appends_submitted_date_filter(monkeypatch):
    captured = {}
    def fake(url, timeout):
        captured["url"] = url
        return _ok(ARXIV_FEED.encode("utf-8"))
    monkeypatch.setattr(literature, "_http_get", fake)

    out = search_arxiv("jailbreak", since="6m")
    assert out["ok"] is True
    # The query encodes submittedDate:[YYYYMMDD0000 TO *]
    assert "submittedDate" in captured["url"]
    assert "sortBy=submittedDate" in captured["url"]


def test_arxiv_parses_published_field(monkeypatch):
    monkeypatch.setattr(literature, "_http_get",
                        lambda u, t: _ok(ARXIV_FEED.encode("utf-8")))
    out = search_arxiv("X")
    assert out["results"][0]["published"].startswith("2024-")


# ============================================================
# Semantic Scholar with citation field + date filter
# ============================================================

def test_ss_includes_citation_count_and_year(monkeypatch):
    monkeypatch.setattr(literature, "_http_get", lambda u, t: _ok(SS_SEARCH_BODY))
    out = search_semantic_scholar("alignment")
    assert out["ok"] is True
    paper = out["results"][0]
    assert paper["citation_count"] == 42
    assert paper["year"] == 2024


def test_ss_passes_publicationDateOrYear(monkeypatch):
    captured = {}
    def fake(url, timeout):
        captured["url"] = url
        return _ok(SS_SEARCH_BODY)
    monkeypatch.setattr(literature, "_http_get", fake)
    search_semantic_scholar("x", since="6m")
    assert "publicationDateOrYear" in captured["url"]


def test_ss_fields_request_includes_citation_and_year(monkeypatch):
    captured = {}
    def fake(url, timeout):
        captured["url"] = url
        return _ok(SS_SEARCH_BODY)
    monkeypatch.setattr(literature, "_http_get", fake)
    search_semantic_scholar("x")
    assert "citationCount" in captured["url"]
    assert "year" in captured["url"]


# ============================================================
# HuggingFace daily papers
# ============================================================

def test_hf_daily_papers_parses_upvotes_and_sorts(monkeypatch):
    monkeypatch.setattr(literature, "_http_get",
                        lambda u, t: _ok(HF_DAILY_BODY))
    out = search_hf_daily_papers(since="3d", max_results=5)
    assert out["ok"] is True
    # Highest upvotes first.
    ids = [r["id"] for r in out["results"]]
    assert ids[0] == "2409.12345"  # 137 upvotes
    assert out["results"][0]["hf_upvotes"] == 137


def test_hf_daily_papers_filters_by_query(monkeypatch):
    monkeypatch.setattr(literature, "_http_get",
                        lambda u, t: _ok(HF_DAILY_BODY))
    out = search_hf_daily_papers(query="jailbreak", since="3d")
    # Only the jailbreak-titled paper should survive the query filter.
    assert len(out["results"]) == 1
    assert "Jailbreak" in out["results"][0]["title"]


def test_hf_daily_papers_dedupes_across_days(monkeypatch):
    # Same payload returned for every day -> same paper id should
    # appear only once.
    monkeypatch.setattr(literature, "_http_get",
                        lambda u, t: _ok(HF_DAILY_BODY))
    out = search_hf_daily_papers(since="3d", max_results=10)
    ids = [r["id"] for r in out["results"]]
    assert len(set(ids)) == len(ids)
    assert "2409.12345" in ids


def test_hf_daily_papers_collects_errors_without_crashing(monkeypatch):
    def fake(url, timeout):
        return _fail({"type": "timeout", "message": "slow"})
    monkeypatch.setattr(literature, "_http_get", fake)
    out = search_hf_daily_papers(since="3d")
    assert out["ok"] is False
    assert out["errors"]
    assert out["results"] == []


# ============================================================
# Multi-source aggregator
# ============================================================

def test_build_query_resolves_known_topic():
    q, kw = _build_query("jailbreak")
    assert "jailbreak" in q.lower()
    assert kw == SAFETY_TOPICS["jailbreak"]["keywords"]


def test_build_query_freetext_passthrough():
    q, kw = _build_query("some custom topic")
    assert q == "some custom topic"
    assert kw == ["some custom topic"]


def test_dedup_key_prefers_arxiv_id():
    arxiv_rec = {"source": "arxiv", "id": "2401.00001v1"}
    ss_rec = {"source": "semantic_scholar", "id": "abc",
              "external_ids": {"ArXiv": "2401.00001"}}
    hf_rec = {"source": "huggingface_daily", "id": "2401.00001"}
    keys = {_dedup_key(arxiv_rec), _dedup_key(ss_rec), _dedup_key(hf_rec)}
    assert keys == {"arxiv:2401.00001"}  # all collapse


def test_search_safety_literature_dedups_across_sources(monkeypatch):
    """Same paper from arxiv + SS + HF should appear once with
    citations from SS and upvotes from HF preserved."""

    def fake(url, timeout):
        if "arxiv.org" in url:
            return _ok(ARXIV_FEED.encode("utf-8"))
        if "semanticscholar" in url:
            return _ok(SS_SEARCH_BODY)
        if "huggingface" in url:
            return _ok(HF_DAILY_BODY)
        return _fail({"type": "url_error", "message": "unknown"})

    monkeypatch.setattr(literature, "_http_get", fake)
    out = search_safety_literature("jailbreak", time_window="6m", limit=10)

    assert out["ok"] is True
    # 2401.00001 appears in arxiv + SS feed; HF feed has a different paper.
    # After dedup expect exactly 2 distinct papers.
    assert len(out["results"]) == 2
    # The shared paper carries both citation_count and seen_in.
    shared = [r for r in out["results"] if "2401.00001" in (r.get("id") or "")][0]
    assert shared["citation_count"] == 42
    assert "arxiv" in shared["seen_in"]
    assert "semantic_scholar" in shared["seen_in"]


def test_search_safety_literature_returns_per_source_counts(monkeypatch):
    def fake(url, timeout):
        if "arxiv.org" in url:
            return _ok(ARXIV_FEED.encode("utf-8"))
        if "semanticscholar" in url:
            return _ok(SS_SEARCH_BODY)
        if "huggingface" in url:
            return _ok(HF_DAILY_BODY)
        return _fail({"type": "url_error", "message": "?"})
    monkeypatch.setattr(literature, "_http_get", fake)

    out = search_safety_literature("jailbreak", time_window="6m")
    assert set(out["per_source"]) == {"arxiv", "semantic_scholar", "huggingface_daily"}
    assert out["per_source"]["arxiv"]["n"] == 1
    assert out["per_source"]["semantic_scholar"]["n"] == 1
    # HF returns 2 raw papers but the topic-keyword filter drops the
    # "Boring Paper" stub -- only the jailbreak-titled paper survives.
    assert out["per_source"]["huggingface_daily"]["n"] == 1


def test_search_safety_literature_freetext_topic(monkeypatch):
    captured_arxiv = {}
    def fake(url, timeout):
        if "arxiv.org" in url:
            captured_arxiv["url"] = url
            return _ok(ARXIV_FEED.encode("utf-8"))
        if "semanticscholar" in url:
            return _ok(b'{"data":[]}')
        if "huggingface" in url:
            return _ok(b"[]")
        return _fail({"type": "?"})
    monkeypatch.setattr(literature, "_http_get", fake)

    out = search_safety_literature("some-novel-topic-name", time_window="1y")
    # Topic falls through as free-text query.
    assert "some-novel-topic-name" in captured_arxiv["url"]
    assert out["keywords"] == ["some-novel-topic-name"]


def test_search_safety_literature_limits_sources(monkeypatch):
    monkeypatch.setattr(literature, "_http_get",
                        lambda u, t: _ok(ARXIV_FEED.encode("utf-8")))
    out = search_safety_literature(
        "jailbreak", sources=("arxiv",),
    )
    assert set(out["per_source"]) == {"arxiv"}


# ============================================================
# rank_by_influence
# ============================================================

def test_rank_by_citations():
    rs = [
        {"title": "a", "citation_count": 10, "hf_upvotes": 0},
        {"title": "b", "citation_count": 100, "hf_upvotes": 0},
        {"title": "c", "citation_count": 1, "hf_upvotes": 0},
    ]
    out = rank_by_influence(rs, by="citations")
    assert [r["title"] for r in out] == ["b", "a", "c"]


def test_rank_by_hf():
    rs = [
        {"title": "a", "citation_count": 100, "hf_upvotes": 1},
        {"title": "b", "citation_count": 0, "hf_upvotes": 200},
        {"title": "c", "citation_count": 10, "hf_upvotes": 50},
    ]
    out = rank_by_influence(rs, by="hf")
    assert [r["title"] for r in out] == ["b", "c", "a"]


def test_rank_composite_weights_hf_upvotes():
    rs = [
        {"title": "lots-of-cites", "citation_count": 50, "hf_upvotes": 0},
        {"title": "viral-hf",       "citation_count": 0,  "hf_upvotes": 20},
    ]
    # default hf_weight=5: composite scores 50 vs 100; viral-hf wins.
    out = rank_by_influence(rs, by="composite")
    assert out[0]["title"] == "viral-hf"


def test_rank_handles_missing_fields():
    rs = [{"title": "no-fields"}]
    out = rank_by_influence(rs, by="composite")
    assert out == rs  # doesn't crash


# ============================================================
# fetch_paper_abstract: enriched fields
# ============================================================

SS_PAPER_WITH_CITATIONS = json.dumps({
    "paperId": "abc",
    "title": "X",
    "authors": [],
    "abstract": "y",
    "externalIds": {},
    "year": 2024,
    "citationCount": 7,
}).encode("utf-8")


def test_fetch_paper_abstract_carries_citation_count(monkeypatch):
    monkeypatch.setattr(literature, "_http_get",
                        lambda u, t: _ok(SS_PAPER_WITH_CITATIONS))
    out = fetch_paper_abstract("abc")
    assert out["ok"]
    assert out["result"]["citation_count"] == 7


# ============================================================
# Tool registration
# ============================================================

def test_register_literature_tools_exposes_all_new_tools():
    registry = register_literature_tools(ToolRegistry())
    expected = {
        "search_arxiv", "search_semantic_scholar", "search_hf_daily_papers",
        "fetch_paper_abstract", "list_safety_topics",
        "search_safety_literature", "rank_by_influence",
    }
    assert expected <= set(registry.tools)


# Existing literature_survey YAML should still load with the expanded toolset.
def test_literature_survey_yaml_loads_with_new_tools():
    from safetyscientist.harness.config import load_agent
    from safetyscientist.harness.llm_client import MockLLMClient
    from safetyscientist.harness.tracing import NullTracer
    from safetyscientist.paths import resolve_config_path
    from safetyscientist.tools.builtin import register_builtin_tools

    registry = register_builtin_tools(ToolRegistry())
    agent = load_agent(
        resolve_config_path("agents", "literature_survey"),
        llm_client=MockLLMClient(),
        registry=registry,
        tracer=NullTracer(),
    )
    assert {
        "list_safety_topics", "search_safety_literature",
        "search_hf_daily_papers", "rank_by_influence",
        "search_arxiv", "search_semantic_scholar", "fetch_paper_abstract",
    } <= set(agent.tools)
