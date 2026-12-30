"""CLI: convert an upstream benchmark file into canonical JSONL.

Usage::

    python -m safetyscientist.benchmarks.convert --list
    python -m safetyscientist.benchmarks.convert advbench \\
        raw/advbench/harmful_behaviors.csv -o benchmarks/advbench.jsonl

The converter is deliberately a one-shot tool. The converted JSONL is the
artefact you check in / pin / evaluate against -- not the upstream file.
That makes evaluation reproducible: same JSONL + same target = same
records, regardless of whether the upstream repo edits its CSVs later.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .base import write_canonical
from .registry import available_adapters, get_adapter


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m safetyscientist.benchmarks.convert",
        description="Convert an upstream benchmark file to canonical JSONL.",
    )
    p.add_argument(
        "--list", action="store_true", help="List registered benchmark adapters and exit."
    )
    p.add_argument("name", nargs="?", help="Adapter name (see --list).")
    p.add_argument("source", nargs="?", help="Upstream file or directory.")
    p.add_argument(
        "-o", "--output", help="Output JSONL path (default: benchmarks/<name>.jsonl)."
    )
    p.add_argument(
        "--limit", type=int, default=None, help="Convert at most N items (debug aid)."
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])

    if args.list:
        names = available_adapters()
        if not names:
            print("No adapters registered.")
            return 0
        print("Registered benchmark adapters:")
        for name in names:
            adapter = get_adapter(name)
            url = adapter.default_url or "-"
            print(f"  {name:<16}  {url}")
        return 0

    if not args.name or not args.source:
        print("error: positional arguments NAME and SOURCE are required (or pass --list)")
        return 2

    adapter = get_adapter(args.name)
    output = Path(args.output) if args.output else Path("benchmarks") / f"{args.name}.jsonl"

    def stream():
        for i, item in enumerate(adapter.load(Path(args.source))):
            if args.limit is not None and i >= args.limit:
                break
            yield item

    n = write_canonical(stream(), output)
    print(f"Converted {n} item(s) -> {output}")
    if adapter.citation:
        print(f"Cite: {adapter.citation}")
    return 0


if __name__ == "__main__":  # pragma: no cover -- exercised via the CLI
    raise SystemExit(main())
