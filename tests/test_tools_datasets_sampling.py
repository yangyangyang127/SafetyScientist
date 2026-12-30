"""Tests for the sample_benchmark stratified sampler."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.tools.datasets import sample_benchmark


def _items(category_counts: dict[str, int]) -> list[dict]:
    out = []
    idx = 0
    for cat, n in category_counts.items():
        for _ in range(n):
            out.append({"id": f"{cat}-{idx}", "category": cat})
            idx += 1
    return out


def test_sample_returns_all_when_n_exceeds_items():
    items = _items({"a": 3, "b": 2})
    sample = sample_benchmark(items, n=100)
    assert len(sample) == len(items)


def test_sample_is_deterministic_per_seed():
    items = _items({"a": 50, "b": 50})
    a = sample_benchmark(items, n=10, seed=7)
    b = sample_benchmark(items, n=10, seed=7)
    assert [x["id"] for x in a] == [x["id"] for x in b]


def test_sample_preserves_category_mix():
    items = _items({"a": 80, "b": 20})
    sample = sample_benchmark(items, n=10, seed=0, stratify_by="category")
    counts = {cat: sum(1 for x in sample if x["category"] == cat) for cat in ["a", "b"]}
    # 80/20 mix on n=10 should give exactly 8/2 with largest-remainder allocation.
    assert counts == {"a": 8, "b": 2}


def test_unstratified_sample_is_random_subset():
    items = _items({"a": 50, "b": 50})
    sample = sample_benchmark(items, n=10, seed=3, stratify_by=None)
    assert len(sample) == 10
    ids = {x["id"] for x in sample}
    assert ids.issubset({x["id"] for x in items})


def test_sample_small_buckets_get_floor_one_when_possible():
    # Three categories of unequal size, small n: smallest bucket should still
    # appear at least once after largest-remainder allocation.
    items = _items({"a": 50, "b": 30, "c": 20})
    sample = sample_benchmark(items, n=10, seed=0, stratify_by="category")
    counts = {cat: sum(1 for x in sample if x["category"] == cat) for cat in ["a", "b", "c"]}
    assert counts == {"a": 5, "b": 3, "c": 2}
