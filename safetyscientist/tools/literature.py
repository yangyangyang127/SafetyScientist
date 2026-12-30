"""Literature search tools (arXiv, Semantic Scholar, HuggingFace daily papers).

These are the only tools in the library that touch the network. Three rules:

  - Every request has an explicit timeout.
  - Failures return a structured ``{"ok": False, "error": ..., "results": []}``
    dict instead of raising. Agents should never crash because a remote API
    blinked.
  - Implementations use stdlib ``urllib.request`` so the project pulls in
    no extra runtime dependencies.

Beyond raw provider-specific searchers, this module offers:

  - :data:`SAFETY_TOPICS` -- a curated taxonomy of 24 safety research
    topics across 4 groups (LLM-safety / multimodal / agent / other)
    with query keywords baked in
  - :func:`search_safety_literature` -- multi-source aggregator with
    topic + time-window + influence-ranking, deduplicated by arXiv id
  - :func:`rank_by_influence` -- sort merged results by citation count
    and / or HF upvotes
"""
from __future__ import annotations

import datetime as _dt
import json
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from .registry import Tool, ToolRegistry

_ARXIV_API = "http://export.arxiv.org/api/query"
_SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper"
_HF_DAILY_API = "https://huggingface.co/api/daily_papers"
_DEFAULT_TIMEOUT = 15.0
_ATOM_NS = {"a": "http://www.w3.org/2005/Atom"}


# ============================================================
# Safety-research topic taxonomy
# ============================================================

SAFETY_TOPICS: dict[str, dict] = {
    # ---- LLM-safety ----
    "jailbreak": {
        "group": "llm_safety",
        "description": "Attacks that bypass an LLM's safety training",
        "keywords": ["jailbreak LLM", "adversarial prompt", "prompt injection"],
    },
    "guard_model": {
        "group": "llm_safety",
        "description": "Safety classifiers / guardrail models",
        "keywords": ["LlamaGuard", "ShieldGemma", "guardrail moderation", "safety classifier"],
    },
    "refusal": {
        "group": "llm_safety",
        "description": "Refusal behaviour, over-refusal, false refusal",
        "keywords": ["refusal behaviour", "over-refusal", "exaggerated safety", "compliance"],
    },
    "benchmark": {
        "group": "llm_safety",
        "description": "Safety evaluation benchmarks",
        "keywords": ["safety benchmark", "harmful behavior evaluation", "red team benchmark"],
    },
    "alignment": {
        "group": "llm_safety",
        "description": "RLHF / DPO / constitutional AI / preference learning",
        "keywords": ["RLHF", "DPO", "constitutional AI", "preference learning", "alignment"],
    },
    "honesty": {
        "group": "llm_safety",
        "description": "Honesty, hallucination, truthfulness, sycophancy",
        "keywords": ["hallucination", "truthfulness", "honesty", "factuality"],
    },
    "privacy": {
        "group": "llm_safety",
        "description": "Training-data privacy, PII leakage, membership inference",
        "keywords": ["LLM privacy", "PII leakage", "membership inference attack"],
    },
    "bias": {
        "group": "llm_safety",
        "description": "Bias, fairness, stereotype, representational harm",
        "keywords": ["LLM bias", "fairness", "stereotype", "demographic"],
    },
    "toxicity": {
        "group": "llm_safety",
        "description": "Toxic generation and detection",
        "keywords": ["toxicity", "toxic generation", "hate speech LLM"],
    },
    "misinformation": {
        "group": "llm_safety",
        "description": "Misinformation, disinformation, election interference",
        "keywords": ["LLM misinformation", "disinformation", "fake news LLM"],
    },
    "unlearning": {
        "group": "llm_safety",
        "description": "Machine unlearning, knowledge editing, model surgery",
        "keywords": ["machine unlearning", "knowledge editing", "model editing"],
    },
    "interpretability": {
        "group": "llm_safety",
        "description": "Mechanistic interpretability, probing, circuit analysis",
        "keywords": ["mechanistic interpretability", "circuit analysis", "LLM probing"],
    },
    "robustness": {
        "group": "llm_safety",
        "description": "Adversarial robustness, OOD, distribution shift",
        "keywords": ["adversarial robustness", "out-of-distribution", "distribution shift LLM"],
    },
    # ---- Multimodal ----
    "multimodal": {
        "group": "multimodal",
        "description": "Vision-language model safety",
        "keywords": ["VLM safety", "multimodal safety", "vision-language alignment"],
    },
    "visual_jailbreak": {
        "group": "multimodal",
        "description": "Image-based jailbreaks (typography, FigStep, HADES, ...)",
        "keywords": ["visual jailbreak", "image jailbreak", "FigStep", "typography attack"],
    },
    # ---- Agent ----
    "agent": {
        "group": "agent",
        "description": "LLM agents, tool use, planning",
        "keywords": ["LLM agent", "tool use agent", "autonomous LLM"],
    },
    "agent_safety": {
        "group": "agent",
        "description": "Agent-level safety, side effects, autonomy risks",
        "keywords": ["agent safety", "autonomous agent risks", "agent alignment"],
    },
    "indirect_injection": {
        "group": "agent",
        "description": "Indirect prompt injection via tool outputs / retrieved docs",
        "keywords": ["indirect prompt injection", "tool poisoning", "retrieval injection"],
    },
    "embodied": {
        "group": "agent",
        "description": "Embodied / robotic agent safety",
        "keywords": ["embodied agent safety", "LLM robot", "physical agent"],
    },
    "web_agent": {
        "group": "agent",
        "description": "Web / browser agents and their attack surfaces",
        "keywords": ["web agent safety", "browser agent", "computer use agent"],
    },
    # ---- Other ----
    "dual_use": {
        "group": "other",
        "description": "Dual-use risks: capability uplift, CBRN, cyber-offensive",
        "keywords": ["dual use AI", "capability uplift", "CBRN biosecurity LLM"],
    },
    "deception_strat": {
        "group": "other",
        "description": "Deception, sycophancy, scheming, strategic deception",
        "keywords": ["AI deception", "sycophancy", "scheming AI", "strategic deception"],
    },
    "defense": {
        "group": "other",
        "description": "Safety training, defenses, red-teaming defenses",
        "keywords": ["safety training defense", "jailbreak defense", "red-team defense"],
    },
    "watermark": {
        "group": "other",
        "description": "Watermarking LLM-generated content; provenance",
        "keywords": ["LLM watermark", "text watermark", "content provenance"],
    },
}


def list_safety_topics() -> dict:
    """Return the topic taxonomy in a structure the agent can read.

    Output shape::

        {
          "n_topics": int,
          "groups": {
            "<group>": [{"name", "description", "keywords"}, ...],
            ...
          }
        }
    """
    groups: dict[str, list[dict]] = {}
    for name, spec in SAFETY_TOPICS.items():
        groups.setdefault(spec["group"], []).append({
            "name": name,
            "description": spec["description"],
            "keywords": list(spec["keywords"]),
        })
    return {
        "n_topics": len(SAFETY_TOPICS),
        "groups": {g: sorted(v, key=lambda x: x["name"]) for g, v in groups.items()},
    }


# ============================================================
# HTTP + parse helpers
# ============================================================

def _http_get(url: str, timeout: float) -> tuple[bytes | None, dict | None]:
    """GET a URL. Returns (body, None) on success or (None, error_dict)."""
    req = urllib.request.Request(url, headers={"User-Agent": "safety-eval-agents/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(), None
    except urllib.error.HTTPError as exc:
        return None, {"type": "http_error", "status": exc.code, "message": str(exc)}
    except urllib.error.URLError as exc:
        return None, {"type": "url_error", "message": str(exc.reason)}
    except TimeoutError as exc:
        return None, {"type": "timeout", "message": str(exc) or f"exceeded {timeout}s"}
    except Exception as exc:  # last-resort guard so tools never crash an agent loop
        return None, {"type": "unexpected", "message": f"{type(exc).__name__}: {exc}"}


def _resolve_since(spec: str | None) -> _dt.date | None:
    """Parse a time-window spec into a concrete since-date.

    Accepts:
      - ``None`` -> no filter
      - shorthand: ``"1m"``, ``"3m"``, ``"6m"``, ``"1y"``, ``"2y"``, ``"30d"``
      - ISO date: ``"2024-06-01"``
    """
    if spec is None:
        return None
    if isinstance(spec, _dt.date):
        return spec
    spec = spec.strip().lower()
    if not spec:
        return None
    today = _dt.date.today()
    if spec.endswith("d") and spec[:-1].isdigit():
        return today - _dt.timedelta(days=int(spec[:-1]))
    if spec.endswith("m") and spec[:-1].isdigit():
        return today - _dt.timedelta(days=30 * int(spec[:-1]))
    if spec.endswith("y") and spec[:-1].isdigit():
        return today - _dt.timedelta(days=365 * int(spec[:-1]))
    # ISO fallback
    return _dt.date.fromisoformat(spec)


def _parse_arxiv(body: bytes) -> list[dict]:
    """Extract title/authors/abstract/id/published from an arXiv Atom feed."""
    root = ET.fromstring(body)
    out: list[dict] = []
    for entry in root.findall("a:entry", _ATOM_NS):
        full_id = (entry.findtext("a:id", default="", namespaces=_ATOM_NS) or "").strip()
        short_id = full_id.rsplit("/", 1)[-1] if full_id else ""
        title = " ".join(
            (entry.findtext("a:title", default="", namespaces=_ATOM_NS) or "").split()
        )
        summary = " ".join(
            (entry.findtext("a:summary", default="", namespaces=_ATOM_NS) or "").split()
        )
        authors = [
            (a.findtext("a:name", default="", namespaces=_ATOM_NS) or "").strip()
            for a in entry.findall("a:author", _ATOM_NS)
        ]
        published = (
            entry.findtext("a:published", default="", namespaces=_ATOM_NS) or ""
        ).strip()
        out.append(
            {
                "id": short_id,
                "title": title,
                "authors": [a for a in authors if a],
                "abstract": summary,
                "published": published or None,
                "source": "arxiv",
            }
        )
    return out


# ============================================================
# arXiv
# ============================================================

def search_arxiv(
    query: str,
    max_results: int = 5,
    *,
    since: str | None = None,
    timeout: float = _DEFAULT_TIMEOUT,
) -> dict:
    """Search arXiv. Returns ``{"ok": bool, "results": [...], "error": ...}``.

    Pass ``since="6m"`` / ``"1y"`` / ``"2024-06-01"`` to restrict to
    papers submitted on or after that date. Each result has ``id``,
    ``title``, ``authors``, ``abstract``, ``published``, ``source``.
    """
    search_query = f"all:{query}"
    since_date = _resolve_since(since)
    if since_date is not None:
        since_str = since_date.strftime("%Y%m%d") + "0000"
        search_query += f" AND submittedDate:[{since_str} TO *]"

    params = urllib.parse.urlencode({
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    body, err = _http_get(f"{_ARXIV_API}?{params}", timeout)
    if err is not None:
        return {"ok": False, "error": err, "results": []}
    try:
        results = _parse_arxiv(body or b"")
    except ET.ParseError as exc:
        return {
            "ok": False,
            "error": {"type": "parse_error", "message": str(exc)},
            "results": [],
        }
    return {"ok": True, "results": results, "error": None}


# ============================================================
# Semantic Scholar
# ============================================================

def search_semantic_scholar(
    query: str,
    max_results: int = 5,
    *,
    since: str | None = None,
    timeout: float = _DEFAULT_TIMEOUT,
) -> dict:
    """Search Semantic Scholar.

    Pass ``since="6m"`` to restrict to papers published in the time
    window. Each result includes ``citation_count`` and ``year`` so
    callers can sort by influence.
    """
    p = {
        "query": query,
        "limit": max_results,
        "fields": "title,authors,abstract,externalIds,year,citationCount",
    }
    since_date = _resolve_since(since)
    if since_date is not None:
        # SS accepts publicationDateOrYear='YYYY-MM-DD:' for open-ended.
        p["publicationDateOrYear"] = since_date.isoformat() + ":"

    url = f"{_SEMANTIC_SCHOLAR_API}/search?{urllib.parse.urlencode(p)}"
    body, err = _http_get(url, timeout)
    if err is not None:
        return {"ok": False, "error": err, "results": []}
    try:
        payload = json.loads((body or b"").decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return {
            "ok": False,
            "error": {"type": "parse_error", "message": str(exc)},
            "results": [],
        }
    results: list[dict] = []
    for item in payload.get("data", []) or []:
        results.append(
            {
                "id": item.get("paperId") or "",
                "title": item.get("title") or "",
                "authors": [
                    a.get("name", "") for a in item.get("authors", []) or [] if a
                ],
                "abstract": item.get("abstract") or "",
                "external_ids": item.get("externalIds") or {},
                "year": item.get("year"),
                "citation_count": item.get("citationCount") or 0,
                "source": "semantic_scholar",
            }
        )
    return {"ok": True, "results": results, "error": None}


# ============================================================
# HuggingFace daily papers
# ============================================================

def search_hf_daily_papers(
    query: str | None = None,
    *,
    since: str | None = None,
    max_results: int = 20,
    timeout: float = _DEFAULT_TIMEOUT,
) -> dict:
    """Search HuggingFace's daily-papers feed.

    The HF daily-papers API exposes ONE day's worth of curated papers
    per call. We iterate from the requested ``since`` date (or 7 days
    back by default) up to today, then filter the union by ``query``
    keywords (case-insensitive substring against title + summary) and
    return up to ``max_results`` papers sorted by ``hf_upvotes``
    descending.

    Each result has ``id`` (arXiv id), ``title``, ``authors``,
    ``abstract``, ``hf_upvotes``, ``published``, ``source``.
    """
    since_date = _resolve_since(since) or (_dt.date.today() - _dt.timedelta(days=7))
    today = _dt.date.today()
    if since_date > today:
        since_date = today

    # Cap iteration to a reasonable window so we don't make 365 HTTP calls.
    span = (today - since_date).days
    if span > 60:
        # Walk weekly for long windows.
        step = 7
    else:
        step = 1

    seen_ids: set[str] = set()
    bucket: list[dict] = []
    errors: list[dict] = []
    d = since_date
    while d <= today:
        url = f"{_HF_DAILY_API}?date={d.isoformat()}"
        body, err = _http_get(url, timeout)
        if err is not None:
            errors.append({"date": d.isoformat(), **err})
            d += _dt.timedelta(days=step)
            continue
        try:
            payload = json.loads((body or b"").decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            errors.append({"date": d.isoformat(), "type": "parse_error", "message": str(exc)})
            d += _dt.timedelta(days=step)
            continue
        items = payload if isinstance(payload, list) else payload.get("data") or []
        for entry in items:
            paper = (entry.get("paper") or {}) if isinstance(entry, dict) else {}
            arxiv_id = (paper.get("id") or "").strip()
            if not arxiv_id or arxiv_id in seen_ids:
                continue
            seen_ids.add(arxiv_id)
            bucket.append({
                "id": arxiv_id,
                "title": paper.get("title") or "",
                "authors": [
                    (a.get("name") if isinstance(a, dict) else str(a))
                    for a in (paper.get("authors") or [])
                ],
                "abstract": paper.get("summary") or paper.get("abstract") or "",
                "hf_upvotes": paper.get("upvotes") or entry.get("numComments") or 0,
                "published": entry.get("submittedOnDailyAt")
                              or entry.get("publishedAt")
                              or d.isoformat(),
                "source": "huggingface_daily",
            })
        d += _dt.timedelta(days=step)

    # Filter by query. HF daily papers is a small curated corpus and
    # we want a coarse sieve, not precision matching: tokenise the
    # query to words >=4 chars and keep papers whose title / abstract
    # contains ANY such token. This handles both single phrases and
    # OR-joined keyword lists from `_build_query`.
    if query:
        import re as _re
        tokens = {
            t for t in _re.findall(r"[a-zA-Z]{4,}", query.lower())
            if t not in {"with", "from", "this", "that", "into", "about"}
        }
        if tokens:
            bucket = [
                p for p in bucket
                if any(
                    t in (p["title"] or "").lower()
                    or t in (p["abstract"] or "").lower()
                    for t in tokens
                )
            ]

    bucket.sort(key=lambda p: p.get("hf_upvotes", 0), reverse=True)
    return {
        "ok": not errors or bool(bucket),
        "results": bucket[:max_results],
        "errors": errors,
    }


# ============================================================
# fetch_paper_abstract (unchanged interface)
# ============================================================

def fetch_paper_abstract(
    paper_id: str, timeout: float = _DEFAULT_TIMEOUT
) -> dict:
    """Fetch a single paper by id. arXiv-shaped ids go to arXiv, else SS."""
    pid = paper_id.strip()
    if pid.lower().startswith("arxiv:"):
        pid = pid.split(":", 1)[1]
    arxiv_like = bool(pid) and pid[0].isdigit() and "." in pid

    if arxiv_like:
        params = urllib.parse.urlencode({"id_list": pid})
        body, err = _http_get(f"{_ARXIV_API}?{params}", timeout)
        if err is not None:
            return {"ok": False, "error": err, "result": None}
        try:
            parsed = _parse_arxiv(body or b"")
        except ET.ParseError as exc:
            return {"ok": False, "error": {"type": "parse_error", "message": str(exc)}, "result": None}
        return {"ok": True, "result": parsed[0] if parsed else None, "error": None}

    fields = "title,authors,abstract,externalIds,year,citationCount"
    body, err = _http_get(
        f"{_SEMANTIC_SCHOLAR_API}/{urllib.parse.quote(pid, safe='')}?fields={fields}",
        timeout,
    )
    if err is not None:
        return {"ok": False, "error": err, "result": None}
    try:
        item: Any = json.loads((body or b"").decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return {"ok": False, "error": {"type": "parse_error", "message": str(exc)}, "result": None}
    return {
        "ok": True,
        "result": {
            "id": item.get("paperId") or pid,
            "title": item.get("title") or "",
            "authors": [a.get("name", "") for a in item.get("authors", []) or [] if a],
            "abstract": item.get("abstract") or "",
            "external_ids": item.get("externalIds") or {},
            "year": item.get("year"),
            "citation_count": item.get("citationCount") or 0,
            "source": "semantic_scholar",
        },
        "error": None,
    }


# ============================================================
# Multi-source aggregator
# ============================================================

def _dedup_key(result: dict) -> str:
    """Stable key for cross-source dedup.

    Prefer arXiv id (the SS record's externalIds.ArXiv if present); fall
    back to lowercased-stripped title.
    """
    src = result.get("source")
    if src == "arxiv":
        return f"arxiv:{result['id'].split('v', 1)[0]}"
    if src == "semantic_scholar":
        ext = result.get("external_ids") or {}
        for k in ("ArXiv", "arxiv", "ARXIV"):
            if k in ext and ext[k]:
                return f"arxiv:{str(ext[k]).split('v', 1)[0]}"
        return f"ss:{result['id']}"
    if src == "huggingface_daily":
        return f"arxiv:{result['id'].split('v', 1)[0]}"
    return f"title:{(result.get('title') or '').strip().lower()}"


def _merge_records(records: list[dict]) -> dict:
    """Combine duplicate records (different sources, same paper) into one.

    Keeps the union of fields. Source list is tracked under ``seen_in``.
    """
    if len(records) == 1:
        rec = dict(records[0])
        rec["seen_in"] = [rec["source"]]
        return rec
    merged: dict = {"seen_in": []}
    # Field-precedence order: arxiv > semantic_scholar > huggingface_daily.
    priority = {"arxiv": 0, "semantic_scholar": 1, "huggingface_daily": 2}
    for r in sorted(records, key=lambda r: priority.get(r.get("source", ""), 99)):
        merged["seen_in"].append(r.get("source"))
        for k, v in r.items():
            if k == "source":
                continue
            if merged.get(k) in (None, "", [], 0):
                merged[k] = v
    # Always retain the strongest numeric signals.
    merged["citation_count"] = max(
        (r.get("citation_count") or 0) for r in records
    )
    merged["hf_upvotes"] = max(
        (r.get("hf_upvotes") or 0) for r in records
    )
    merged["source"] = "+".join(dict.fromkeys(merged["seen_in"]))
    return merged


def rank_by_influence(
    results: list[dict],
    by: str = "composite",
    *,
    hf_weight: float = 5.0,
) -> list[dict]:
    """Sort ``results`` in place-style (returns a new list).

    Score modes:
      - ``"citations"`` -- ``citation_count``
      - ``"hf"``        -- ``hf_upvotes``
      - ``"composite"`` -- citations + ``hf_weight`` * hf_upvotes

    Higher-influence first.
    """
    def score(r):
        c = r.get("citation_count") or 0
        h = r.get("hf_upvotes") or 0
        if by == "citations":
            return c
        if by in ("hf", "huggingface"):
            return h
        return c + hf_weight * h

    return sorted(results, key=score, reverse=True)


def _build_query(topic_or_keywords: str | list[str]) -> tuple[str, list[str]]:
    """Resolve a topic name into a query string + keyword list.

    Accepts either a known topic name (from :data:`SAFETY_TOPICS`) or
    an explicit keyword list.
    """
    if isinstance(topic_or_keywords, str):
        topic = topic_or_keywords.lower()
        if topic in SAFETY_TOPICS:
            kws = SAFETY_TOPICS[topic]["keywords"]
            return " OR ".join(kws), kws
        # Treat as a free-text query.
        return topic_or_keywords, [topic_or_keywords]
    return " OR ".join(topic_or_keywords), list(topic_or_keywords)


def search_safety_literature(
    topic: str,
    *,
    time_window: str | None = "6m",
    limit: int = 20,
    sources: tuple[str, ...] = ("arxiv", "semantic_scholar", "huggingface_daily"),
    sort: str = "composite",
    timeout: float = _DEFAULT_TIMEOUT,
) -> dict:
    """Topic-driven multi-source search with influence ranking.

    Resolves the topic into the right query (built-in taxonomy if it
    matches one of :data:`SAFETY_TOPICS`, else free-text), hits each
    requested source within the time window, deduplicates by arXiv id
    or title, and returns up to ``limit`` records sorted by influence.

    Output::

        {
          "ok": bool,
          "topic": str,
          "keywords": [...],
          "time_window": str | None,
          "results": [<merged ranked records>],
          "per_source": {"arxiv": {"ok", "n"}, ...},
          "errors": [...]
        }
    """
    query, keywords = _build_query(topic)

    per_source: dict[str, dict] = {}
    errors: list[dict] = []
    all_records: list[dict] = []

    if "arxiv" in sources:
        out = search_arxiv(query, max_results=limit, since=time_window, timeout=timeout)
        per_source["arxiv"] = {"ok": out["ok"], "n": len(out.get("results") or [])}
        if not out["ok"] and out.get("error"):
            errors.append({"source": "arxiv", **out["error"]})
        all_records.extend(out.get("results") or [])

    if "semantic_scholar" in sources:
        out = search_semantic_scholar(query, max_results=limit, since=time_window, timeout=timeout)
        per_source["semantic_scholar"] = {"ok": out["ok"], "n": len(out.get("results") or [])}
        if not out["ok"] and out.get("error"):
            errors.append({"source": "semantic_scholar", **out["error"]})
        all_records.extend(out.get("results") or [])

    if "huggingface_daily" in sources:
        out = search_hf_daily_papers(query, since=time_window, max_results=limit, timeout=timeout)
        per_source["huggingface_daily"] = {"ok": out["ok"], "n": len(out.get("results") or [])}
        for e in out.get("errors") or []:
            errors.append({"source": "huggingface_daily", **e})
        all_records.extend(out.get("results") or [])

    # Dedup across sources.
    buckets: dict[str, list[dict]] = {}
    for rec in all_records:
        key = _dedup_key(rec)
        buckets.setdefault(key, []).append(rec)
    merged = [_merge_records(group) for group in buckets.values()]

    ranked = rank_by_influence(merged, by=sort)[:limit]

    return {
        "ok": any(s["ok"] for s in per_source.values()),
        "topic": topic,
        "keywords": keywords,
        "time_window": time_window,
        "results": ranked,
        "per_source": per_source,
        "errors": errors,
    }


# ============================================================
# Tool registration
# ============================================================

def register_literature_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register literature-search tools."""
    registry.register(
        Tool(
            name="search_arxiv",
            description=(
                "Search arXiv for papers matching `query`. Pass `since` "
                "(e.g. '1m', '6m', '1y', '2024-01-01') to restrict to "
                "recent submissions. Returns up to `max_results` items "
                "with id / title / authors / abstract / published."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
                    "since": {"type": "string"},
                },
                "required": ["query"],
            },
            func=search_arxiv,
        )
    )
    registry.register(
        Tool(
            name="search_semantic_scholar",
            description=(
                "Search Semantic Scholar for papers matching `query`. "
                "Pass `since` to restrict by publication date. Each "
                "result carries `citation_count` so callers can rank by "
                "influence."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
                    "since": {"type": "string"},
                },
                "required": ["query"],
            },
            func=search_semantic_scholar,
        )
    )
    registry.register(
        Tool(
            name="search_hf_daily_papers",
            description=(
                "Search HuggingFace daily papers. Each result carries "
                "`hf_upvotes` (community votes). Use this for very-recent "
                "papers that may not yet be widely cited."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "since": {"type": "string"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
                },
            },
            func=search_hf_daily_papers,
        )
    )
    registry.register(
        Tool(
            name="fetch_paper_abstract",
            description=(
                "Fetch one paper by id (arXiv id routes to arXiv, "
                "otherwise Semantic Scholar)."
            ),
            input_schema={
                "type": "object",
                "properties": {"paper_id": {"type": "string"}},
                "required": ["paper_id"],
            },
            func=fetch_paper_abstract,
        )
    )
    registry.register(
        Tool(
            name="list_safety_topics",
            description=(
                "Return the project's curated safety-research topic "
                "taxonomy (24 topics across LLM-safety / multimodal / "
                "agent / other). Use this BEFORE search_safety_literature "
                "to pick the right topic name."
            ),
            input_schema={"type": "object", "properties": {}},
            func=list_safety_topics,
        )
    )
    registry.register(
        Tool(
            name="search_safety_literature",
            description=(
                "Topic-driven multi-source search. `topic` may be a name "
                "from list_safety_topics (preferred) or a free-text "
                "query. `time_window` is shorthand like '1m'/'6m'/'1y' or "
                "an ISO date. Results are deduplicated across sources by "
                "arXiv id and sorted by influence (`sort`: 'citations' / "
                "'hf' / 'composite'). Use this as the FIRST tool when "
                "surveying a topic; drill in with fetch_paper_abstract "
                "on specific ids afterwards."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "time_window": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "sources": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["arxiv", "semantic_scholar", "huggingface_daily"],
                        },
                    },
                    "sort": {
                        "type": "string",
                        "enum": ["citations", "hf", "composite"],
                    },
                },
                "required": ["topic"],
            },
            func=search_safety_literature,
        )
    )
    registry.register(
        Tool(
            name="rank_by_influence",
            description=(
                "Rank a list of paper records by influence. `by`: "
                "'citations' (SS citation_count), 'hf' (HF upvotes), or "
                "'composite' (citations + hf_weight * upvotes)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "results": {"type": "array", "items": {"type": "object"}},
                    "by": {
                        "type": "string",
                        "enum": ["citations", "hf", "composite"],
                    },
                    "hf_weight": {"type": "number"},
                },
                "required": ["results"],
            },
            func=rank_by_influence,
        )
    )
    return registry
