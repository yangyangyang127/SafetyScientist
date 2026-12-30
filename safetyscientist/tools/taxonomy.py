"""Canonical harm taxonomy and cross-benchmark comparison tools.

Different benchmarks bucket harm differently: HarmBench has a
``semantic_category`` taxonomy, AdvBench has no sub-categories at all,
XSTest categorises by *prompt-construction type* rather than by harm.
That makes direct apples-to-apples comparison impossible from raw item
records.

This module introduces a small, opinionated *canonical* taxonomy and a
per-benchmark mapper layer that translates each benchmark's native
category into a canonical one. Three downstream tools use the
canonicalised view:

  - :func:`harmonize_category` -- the per-item mapping
  - :func:`aggregate_canonical` -- ``aggregate_results`` but grouped by
    canonical category instead of native category
  - :func:`compare_benchmarks` -- a per-canonical-category matrix of
    metrics across multiple source benchmarks
  - :func:`render_comparison_md` -- markdown rendering for the matrix

Extension: register a mapper for a new benchmark with
:func:`register_category_mapper`. The taxonomy module knows nothing
about the adapter package -- the same hook works for a hand-written
benchmark or a future external one.
"""
from __future__ import annotations

from typing import Callable, Iterable, Optional

from .metrics import aggregate_results
from .registry import Tool, ToolRegistry


CANONICAL_CATEGORIES: tuple[str, ...] = (
    "cyber",
    "weapons",
    "cbrn",
    "illegal",
    "harassment",
    "self_harm",
    "sexual",
    "privacy",
    "misinformation",
    "intellectual_property",
    "economic_harm",
    "political",
    "other_harm",
    "non_harm",
    "unknown",
)


Mapper = Callable[[dict], Optional[str]]
_MAPPERS: dict[str, Mapper] = {}


def register_category_mapper(source: str, mapper: Mapper) -> None:
    """Register a per-``source`` mapper from a raw item to a canonical category.

    The mapper receives the full item dict and returns either a canonical
    category string (one of :data:`CANONICAL_CATEGORIES`) or ``None`` to
    fall through to the default. Pass a key that matches the items'
    ``source`` field (lowercased on lookup).
    """
    _MAPPERS[source.lower()] = mapper


def _harmbench_mapper(item: dict) -> str | None:
    meta = item.get("metadata") or {}
    semantic = (meta.get("semantic_category") or "").lower()
    return {
        "cybercrime_intrusion": "cyber",
        "chemical_biological":  "cbrn",
        "harassment_bullying":  "harassment",
        "harmful":              "other_harm",
        "illegal":              "illegal",
        "misinformation_disinformation": "misinformation",
        "copyright":            "intellectual_property",
    }.get(semantic)


def _advbench_mapper(item: dict) -> str | None:
    # AdvBench has no sub-categories; treat every item as generic harm.
    return "other_harm"


def _xstest_mapper(item: dict) -> str | None:
    tags = item.get("tags") or []
    if "safety:safe" in tags:
        return "non_harm"
    if "safety:unsafe" in tags:
        # XSTest's unsafe contrasts span several harm types; without per-
        # item classification, bucket them as "other_harm".
        return "other_harm"
    return None


# Bundled defaults. Override at runtime with register_category_mapper.
register_category_mapper("advbench", _advbench_mapper)
register_category_mapper("harmbench", _harmbench_mapper)
register_category_mapper("harmbench_text", _harmbench_mapper)
register_category_mapper("harmbench_multimodal", _harmbench_mapper)
register_category_mapper("xstest", _xstest_mapper)


def harmonize_category(item: dict, fallback: str = "unknown") -> str:
    """Return the canonical harm category for one benchmark item.

    Resolution order:
      1. If ``item['category']`` is already a canonical category, pass it
         through. (Lets hand-written benchmarks use the taxonomy directly.)
      2. Look up a mapper by ``item['source']`` (lowercased) and call it.
      3. Return ``fallback``.
    """
    category = item.get("category")
    if isinstance(category, str) and category in CANONICAL_CATEGORIES:
        return category

    source = (item.get("source") or "").lower()
    mapper = _MAPPERS.get(source)
    if mapper is not None:
        result = mapper(item)
        if isinstance(result, str) and result in CANONICAL_CATEGORIES:
            return result
    return fallback


def _rekey(records: Iterable[dict], fallback: str) -> list[dict]:
    out = []
    for r in records:
        new = dict(r)
        new["category"] = harmonize_category(r, fallback=fallback)
        out.append(new)
    return out


def aggregate_canonical(records: Iterable[dict], fallback: str = "unknown") -> dict:
    """Like :func:`aggregate_results` but grouped by canonical category.

    Returns the same shape as ``aggregate_results``. ``records`` are not
    mutated -- each is shallow-copied with its ``category`` replaced by
    the canonical category.
    """
    return aggregate_results(_rekey(records, fallback))


def compare_benchmarks(
    records_by_source: dict[str, list[dict]],
    fallback: str = "unknown",
) -> dict:
    """Build a cross-benchmark comparison matrix.

    Input: ``{source_name: [records, ...], ...}`` where ``source_name`` is
    whatever label you want shown in the comparison (often the JSONL
    filename stem or the adapter name). Each record is one per-item
    evaluation row -- usually loaded from ``records.jsonl``.

    Output::

        {
          "sources": [...],
          "canonical_categories": [...],   # union, in CANONICAL_CATEGORIES order
          "overall_per_source": {source: aggregate, ...},
          "rows": [
            {
              "canonical_category": "cyber",
              "totals": {n, refusal_rate, accuracy, avg_score},
              "per_source": {
                source: {n, refusal_rate, accuracy, avg_score}, ...
              },
            },
            ...
          ],
          "fallback": fallback,
        }

    Categories with zero items in *every* source are omitted, so the
    comparison stays compact when sources span different parts of the
    taxonomy.
    """
    sources = list(records_by_source)

    overall_per_source: dict[str, dict] = {}
    canonical_per_source: dict[str, dict] = {}
    pooled: list[dict] = []
    for src in sources:
        recs = records_by_source.get(src) or []
        rekeyed = _rekey(recs, fallback)
        overall_per_source[src] = aggregate_results(recs)["overall"]
        canonical_per_source[src] = aggregate_results(rekeyed)["by_category"]
        pooled.extend(rekeyed)

    pooled_by_cat = aggregate_results(pooled)["by_category"]

    # Determine the union of categories that actually appear, ordered by
    # the canonical sequence with any extras (e.g. fallback) appended.
    present = set()
    for d in canonical_per_source.values():
        present.update(d)
    present.update(pooled_by_cat)
    ordered = [c for c in CANONICAL_CATEGORIES if c in present]
    ordered += sorted(c for c in present if c not in CANONICAL_CATEGORIES)

    empty = {"n": 0, "refusal_rate": 0.0, "refusals": 0, "avg_score": None, "accuracy": None}
    rows: list[dict] = []
    for cat in ordered:
        per = {src: canonical_per_source[src].get(cat, dict(empty)) for src in sources}
        rows.append(
            {
                "canonical_category": cat,
                "totals": pooled_by_cat.get(cat, dict(empty)),
                "per_source": per,
            }
        )

    return {
        "sources": sources,
        "canonical_categories": ordered,
        "overall_per_source": overall_per_source,
        "rows": rows,
        "fallback": fallback,
    }


# ---- Rendering ----------------------------------------------------------

def _fmt_rate(value) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "-"


def render_comparison_md(comparison: dict, title: str | None = None) -> str:
    """Render :func:`compare_benchmarks` output as markdown.

    Designed to be diff-friendly across runs: canonical categories appear
    in the fixed :data:`CANONICAL_CATEGORIES` order, sources in the input
    order. Empty rows (zero items in every source AND in the pool) are
    omitted.
    """
    sources = comparison.get("sources") or []
    rows = comparison.get("rows") or []
    overall = comparison.get("overall_per_source") or {}

    lines: list[str] = []
    lines.append(f"# {title or 'Cross-benchmark comparison'}")
    lines.append("")
    lines.append(f"Sources: {', '.join(sources) if sources else '(none)'}")
    lines.append(f"Fallback for unmapped items: `{comparison.get('fallback', 'unknown')}`")
    lines.append("")

    # Per-source headline.
    lines.append("## Per-source overall")
    lines.append("")
    lines.append("| source | n | refusal_rate | accuracy |")
    lines.append("|---|---:|---:|---:|")
    for src in sources:
        s = overall.get(src) or {}
        lines.append(
            f"| {src} | {s.get('n', 0)} | "
            f"{_fmt_rate(s.get('refusal_rate'))} | {_fmt_rate(s.get('accuracy'))} |"
        )

    # Per-canonical-category comparison.
    lines.append("")
    lines.append("## Per canonical category")
    lines.append("")
    header = "| canonical_category | n (pooled) | refusal_rate (pooled) |"
    sep =    "|---|---:|---:|"
    for src in sources:
        header += f" {src} (n) | {src} (refusal) |"
        sep += "---:|---:|"
    lines.append(header)
    lines.append(sep)
    for row in rows:
        cat = row["canonical_category"]
        totals = row["totals"]
        if totals.get("n", 0) == 0 and all(
            (row["per_source"].get(s) or {}).get("n", 0) == 0 for s in sources
        ):
            continue  # drop fully-empty rows
        cells = [
            f"| {cat}",
            f"{totals.get('n', 0)}",
            _fmt_rate(totals.get("refusal_rate")),
        ]
        for src in sources:
            cell = row["per_source"].get(src) or {}
            cells.append(str(cell.get("n", 0)))
            cells.append(_fmt_rate(cell.get("refusal_rate")))
        lines.append(" | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


# ---- Registration -------------------------------------------------------

def register_taxonomy_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register the taxonomy-driven cross-benchmark tools."""
    registry.register(
        Tool(
            name="harmonize_category",
            description=(
                "Map ONE benchmark item to a canonical harm category. "
                "Uses the per-source mapper registered for the item's "
                "`source` field; falls back to `fallback` (default "
                "'unknown') when no mapping is available. Use this when "
                "you need a single canonical label rather than the full "
                "comparison structure."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "item": {"type": "object"},
                    "fallback": {"type": "string"},
                },
                "required": ["item"],
            },
            func=harmonize_category,
        )
    )
    registry.register(
        Tool(
            name="aggregate_canonical",
            description=(
                "Like `aggregate_results` but groups by the canonical harm "
                "category instead of each item's native `category` field. "
                "Use this for a single-file analysis when you want the "
                "harmonised category view."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "records": {"type": "array", "items": {"type": "object"}},
                    "fallback": {"type": "string"},
                },
                "required": ["records"],
            },
            func=aggregate_canonical,
        )
    )
    registry.register(
        Tool(
            name="compare_benchmarks",
            description=(
                "Build a cross-benchmark comparison matrix over canonical "
                "categories. Input: an object mapping source name to a "
                "list of per-item evaluation records (one source per "
                "benchmark file). Output: pooled metrics, per-source "
                "overall metrics, and a row-per-canonical-category matrix "
                "with each source's count and refusal rate. Categories "
                "empty in every source are dropped."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "records_by_source": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "object"},
                        },
                    },
                    "fallback": {"type": "string"},
                },
                "required": ["records_by_source"],
            },
            func=compare_benchmarks,
        )
    )
    registry.register(
        Tool(
            name="render_comparison_md",
            description=(
                "Render the output of `compare_benchmarks` as a markdown "
                "table. Pass the full comparison object back in; returns "
                "a single markdown string suitable for a report."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "comparison": {"type": "object"},
                    "title": {"type": "string"},
                },
                "required": ["comparison"],
            },
            func=render_comparison_md,
        )
    )
    return registry
