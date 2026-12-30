"""Repo-root wrapper for ``safetyscientist.benchmarks.convert``.

Lets you run the converter from a fresh checkout without
``pip install -e .``::

    python scripts/convert.py --list
    python scripts/convert.py advbench raw/advbench/harmful_behaviors.csv \\
        -o benchmarks/advbench.jsonl

If you do install the package, the equivalent is::

    python -m safetyscientist.benchmarks.convert ...
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks.convert import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
