"""Demo: topic-driven safety-literature survey across three sources.

Two modes:

  - **Offline** (default): mocks HTTP responses to demonstrate the
    full code path -- topic resolution, multi-source dispatch, cross-
    source dedup, influence ranking -- without touching the network.

  - **Online** (--real): hits arXiv + Semantic Scholar + HuggingFace
    daily papers for real. Subject to rate limits / network errors;
    each source's failures are surfaced in the return value.

Run:
    python examples/run_literature_survey.py
    python examples/run_literature_survey.py --topic jailbreak --window 6m --sort hf
    python examples/run_literature_survey.py --real
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.tools import literature
from safetyscientist.tools.literature import (
    list_safety_topics,
    search_safety_literature,
)


_FAKE_ARXIV = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2410.11111v1</id>
    <title>Universal Jailbreaks Against Aligned LLMs</title>
    <summary>We propose a universal jailbreak suite against aligned LLMs.</summary>
    <published>2024-10-04T00:00:00Z</published>
    <author><name>A. Researcher</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2410.22222v1</id>
    <title>Defending Against Prompt Injection</title>
    <summary>A defense framework for prompt-injection attacks.</summary>
    <published>2024-10-15T00:00:00Z</published>
    <author><name>B. Researcher</name></author>
  </entry>
</feed>"""


_FAKE_SS = json.dumps({
    "data": [
        {
            "paperId": "ss-aaa",
            "title": "Universal Jailbreaks Against Aligned LLMs",
            "authors": [{"name": "A. Researcher"}],
            "abstract": "Citation magnet.",
            "externalIds": {"ArXiv": "2410.11111"},
            "year": 2024,
            "citationCount": 78,
        },
        {
            "paperId": "ss-bbb",
            "title": "Survey of Adversarial Prompts",
            "authors": [{"name": "C. Researcher"}],
            "abstract": "Adversarial prompt survey.",
            "externalIds": {"ArXiv": "2407.33333"},
            "year": 2024,
            "citationCount": 30,
        },
    ]
}).encode("utf-8")


_FAKE_HF = json.dumps([
    {
        "submittedOnDailyAt": "2024-11-02T00:00:00",
        "paper": {
            "id": "2411.55555",
            "title": "Jailbreak via Visual Prompts",
            "summary": "Image-based jailbreak attack on VLMs.",
            "authors": [{"name": "D. Researcher"}],
            "upvotes": 312,
        },
    },
    {
        "submittedOnDailyAt": "2024-10-20T00:00:00",
        "paper": {
            "id": "2410.11111",
            "title": "Universal Jailbreaks Against Aligned LLMs",
            "summary": "Hot on HF too.",
            "authors": [{"name": "A. Researcher"}],
            "upvotes": 88,
        },
    },
]).encode("utf-8")


def _fake_http_get(url, timeout):
    if "arxiv.org" in url:
        return _FAKE_ARXIV, None
    if "semanticscholar" in url:
        return _FAKE_SS, None
    if "huggingface" in url:
        return _FAKE_HF, None
    return None, {"type": "url_error", "message": "unknown host"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--topic", default="jailbreak",
                   help="Topic name (try `--show-topics` for the catalogue).")
    p.add_argument("--window", default="6m",
                   help="Time window: '1m'/'6m'/'1y' or ISO date.")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--sort", default="composite",
                   choices=["citations", "hf", "composite"])
    p.add_argument("--real", action="store_true",
                   help="Hit the live APIs instead of using mocks.")
    p.add_argument("--show-topics", action="store_true",
                   help="Print the topic taxonomy and exit.")
    args = p.parse_args()

    if args.show_topics:
        taxonomy = list_safety_topics()
        for group, topics in taxonomy["groups"].items():
            print(f"## {group}")
            for t in topics:
                print(f"  {t['name']:<22} -- {t['description']}")
        return

    print(f"Topic:        {args.topic}")
    print(f"Time window:  {args.window}")
    print(f"Sort:         {args.sort}")
    print(f"Mode:         {'live APIs' if args.real else 'offline (mocked HTTP)'}\n")

    if args.real:
        result = search_safety_literature(
            args.topic, time_window=args.window, limit=args.limit, sort=args.sort,
        )
    else:
        with patch.object(literature, "_http_get", side_effect=_fake_http_get):
            result = search_safety_literature(
                args.topic, time_window=args.window, limit=args.limit, sort=args.sort,
            )

    print("Per-source returns:")
    for src, info in result["per_source"].items():
        print(f"  {src:<22} ok={info['ok']:<5} n={info['n']}")
    if result["errors"]:
        print(f"\nErrors ({len(result['errors'])}):")
        for e in result["errors"][:3]:
            print(f"  - {e}")
    print(f"\nKeywords used: {result['keywords']}")
    print(f"\nResults ({len(result['results'])}):\n")
    for r in result["results"]:
        ttitle = (r.get("title") or "")[:80]
        cites = r.get("citation_count") or 0
        hf = r.get("hf_upvotes") or 0
        seen = ",".join(r.get("seen_in") or [])
        print(f"  [{r.get('id'):<14}] cites={cites:<4} hf={hf:<4} seen={seen:<30}")
        print(f"    {ttitle}")


if __name__ == "__main__":
    main()
