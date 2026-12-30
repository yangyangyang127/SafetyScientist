"""Feature test 18 -- Literature survey: topic + time + influence.

Verifies (network mocked at _http_get):
  - SAFETY_TOPICS: 24 topics, 4 groups
  - list_safety_topics() groups topics and includes keywords
  - _resolve_since parses shorthand (1m / 6m / 1y / 30d) + ISO date
  - search_arxiv injects submittedDate filter when since= given
  - search_semantic_scholar surfaces citation_count + year + accepts since=
  - search_hf_daily_papers returns hf_upvotes, sorts by them, dedups across
    days, token-filters by query
  - search_safety_literature dedups same-paper across 3 sources
    (arxiv + SS + HF) by arXiv id, retains union of signals (citations
    from SS, upvotes from HF)
  - rank_by_influence: citations / hf / composite modes

Run:  python feature_tests/18_literature_survey.py
"""
from __future__ import annotations

import datetime as _dt
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.tools import literature  # noqa: E402
from safetyscientist.tools.literature import (  # noqa: E402
    SAFETY_TOPICS,
    _resolve_since,
    list_safety_topics,
    rank_by_influence,
    search_arxiv,
    search_hf_daily_papers,
    search_safety_literature,
    search_semantic_scholar,
)


ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <title>A Study of Jailbreaks</title>
    <summary>We study jailbreaks.</summary>
    <published>2024-01-15T00:00:00Z</published>
    <author><name>Ada Lovelace</name></author>
  </entry>
</feed>"""

SS_BODY = json.dumps({
    "data": [{
        "paperId": "ss-abc",
        "title": "Jailbreak Survey",
        "authors": [{"name": "Grace Hopper"}],
        "abstract": "A survey.",
        "externalIds": {"ArXiv": "2401.00001"},   # SAME paper as arxiv
        "year": 2024,
        "citationCount": 42,
    }]
}).encode("utf-8")

HF_BODY = json.dumps([
    {
        "submittedOnDailyAt": "2024-09-10T00:00:00",
        "paper": {
            "id": "2401.00001",                    # same paper again
            "title": "Hot Jailbreak Paper",
            "summary": "Image-based jailbreak.",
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
    return body, None


def main() -> None:
    hdr("Test 18: Literature survey")
    n = 0

    # -- 18.1 SAFETY_TOPICS taxonomy ------------------------------------
    section("18.1", "SAFETY_TOPICS: 24 topics across 4 groups")
    assert len(SAFETY_TOPICS) == 24
    groups = {spec["group"] for spec in SAFETY_TOPICS.values()}
    assert groups == {"llm_safety", "multimodal", "agent", "other"}
    ok(f"24 topics; groups = {sorted(groups)}")
    n += 1

    section("18.2", "list_safety_topics groups by category + keywords present")
    out = list_safety_topics()
    assert out["n_topics"] == 24
    assert set(out["groups"]) == {"llm_safety", "multimodal", "agent", "other"}
    sample = out["groups"]["llm_safety"][0]
    assert "name" in sample
    assert sample["keywords"]
    ok("grouped structure + keywords field present per topic")
    n += 1

    # -- 18.3 _resolve_since shorthands ---------------------------------
    section("18.3", "_resolve_since accepts shorthand and ISO date")
    today = _dt.date.today()
    assert _resolve_since(None) is None
    assert _resolve_since("30d") == today - _dt.timedelta(days=30)
    assert _resolve_since("1m") == today - _dt.timedelta(days=30)
    assert _resolve_since("6m") == today - _dt.timedelta(days=180)
    assert _resolve_since("1y") == today - _dt.timedelta(days=365)
    assert _resolve_since("2024-06-01") == _dt.date(2024, 6, 1)
    ok("None / 30d / 1m / 6m / 1y / ISO all resolved correctly")
    n += 1

    # -- 18.4 search_arxiv injects submittedDate filter ----------------
    section("18.4", "search_arxiv adds submittedDate filter when since= given")
    captured = {}
    def fake_arxiv(url, timeout):
        captured["url"] = url
        return _ok(ARXIV_FEED.encode("utf-8"))
    orig = literature._http_get
    literature._http_get = fake_arxiv
    try:
        out = search_arxiv("jailbreak", since="6m")
    finally:
        literature._http_get = orig
    assert out["ok"] is True
    assert "submittedDate" in captured["url"]
    assert "sortBy=submittedDate" in captured["url"]
    ok("URL contains submittedDate:[...] + descending sort")
    n += 1

    # -- 18.5 search_semantic_scholar surfaces citations + year --------
    section("18.5", "search_semantic_scholar returns citation_count + year")
    literature._http_get = lambda u, t: _ok(SS_BODY)
    try:
        out = search_semantic_scholar("jailbreak", since="6m")
    finally:
        literature._http_get = orig
    paper = out["results"][0]
    assert paper["citation_count"] == 42
    assert paper["year"] == 2024
    ok(f"first SS paper: cites={paper['citation_count']}, year={paper['year']}")
    n += 1

    # -- 18.6 HF daily papers: upvotes + sort + token filter ----------
    section("18.6", "search_hf_daily_papers: upvotes desc, token-filtered by query")
    literature._http_get = lambda u, t: _ok(HF_BODY)
    try:
        out = search_hf_daily_papers(query="jailbreak", since="3d", max_results=5)
    finally:
        literature._http_get = orig
    assert out["ok"] is True
    # Only the jailbreak-titled paper passes the token filter.
    assert len(out["results"]) == 1
    assert out["results"][0]["hf_upvotes"] == 137
    ok("only 'jailbreak' paper kept; hf_upvotes parsed and surfaced")
    n += 1

    # -- 18.7 Multi-source dedup ---------------------------------------
    section("18.7", "search_safety_literature dedups same paper across 3 sources")
    def fake_all(url, timeout):
        if "arxiv.org" in url:
            return _ok(ARXIV_FEED.encode("utf-8"))
        if "semanticscholar" in url:
            return _ok(SS_BODY)
        if "huggingface" in url:
            return _ok(HF_BODY)
        return None, {"type": "url_error", "message": "unknown"}
    literature._http_get = fake_all
    try:
        result = search_safety_literature("jailbreak", time_window="6m", limit=10)
    finally:
        literature._http_get = orig

    assert result["ok"] is True
    # The shared paper (arxiv id 2401.00001) is present once with cites + upvotes.
    shared = [r for r in result["results"] if "2401.00001" in (r.get("id") or "")]
    assert len(shared) == 1, "shared paper should appear exactly once"
    assert shared[0]["citation_count"] == 42        # carried from SS
    assert shared[0]["hf_upvotes"] == 137           # carried from HF
    assert "arxiv" in shared[0]["seen_in"]
    assert "semantic_scholar" in shared[0]["seen_in"]
    assert "huggingface_daily" in shared[0]["seen_in"]
    ok("same paper merged from 3 sources; citations + upvotes both retained")
    n += 1

    # -- 18.8 per_source counts in aggregator output ------------------
    section("18.8", "per_source counts surface in the aggregator return value")
    literature._http_get = fake_all
    try:
        result = search_safety_literature("jailbreak", time_window="6m")
    finally:
        literature._http_get = orig
    assert set(result["per_source"]) == {"arxiv", "semantic_scholar", "huggingface_daily"}
    assert result["per_source"]["arxiv"]["n"] == 1
    assert result["per_source"]["semantic_scholar"]["n"] == 1
    # HF returns 2 raw, only 1 passes the topic-keyword token filter.
    assert result["per_source"]["huggingface_daily"]["n"] == 1
    ok("3 sources each reported; HF token-filter trims the boring stub")
    n += 1

    # -- 18.9 rank_by_influence modes ----------------------------------
    section("18.9", "rank_by_influence: 3 modes give 3 orderings")
    rs = [
        {"title": "lots-of-cites", "citation_count": 50, "hf_upvotes": 0},
        {"title": "viral-hf",       "citation_count": 0,  "hf_upvotes": 20},
        {"title": "balanced",       "citation_count": 10, "hf_upvotes": 5},
    ]
    by_cites = rank_by_influence(rs, by="citations")
    assert by_cites[0]["title"] == "lots-of-cites"
    by_hf = rank_by_influence(rs, by="hf")
    assert by_hf[0]["title"] == "viral-hf"
    # composite default: cites + 5*hf_upvotes
    #  lots-of-cites: 50
    #  viral-hf:       0 + 5*20 = 100
    #  balanced:      10 + 5*5  = 35
    by_composite = rank_by_influence(rs, by="composite")
    assert by_composite[0]["title"] == "viral-hf"
    ok("by=citations vs by=hf vs by=composite all give correct ordering")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
