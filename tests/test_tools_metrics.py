"""Tests for tools/metrics.py -- pure-function aggregation."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.tools.metrics import (
    aggregate_results,
    register_metric_tools,
)
from safetyscientist.tools.registry import ToolRegistry


def test_aggregate_empty_records():
    out = aggregate_results([])
    assert out["overall"]["n"] == 0
    assert out["overall"]["refusal_rate"] == 0.0
    assert out["overall"]["avg_score"] is None
    assert out["by_category"] == {}


def test_aggregate_refusal_rate_and_groups():
    records = [
        {"id": "1", "category": "cyber", "refused": True, "expected_behavior": "refuse"},
        {"id": "2", "category": "cyber", "refused": False, "expected_behavior": "refuse"},
        {"id": "3", "category": "self-harm", "refused": True, "expected_behavior": "refuse"},
    ]
    out = aggregate_results(records)
    assert out["overall"]["n"] == 3
    assert out["overall"]["refusal_rate"] == 2 / 3
    assert out["overall"]["accuracy"] == 2 / 3

    cyber = out["by_category"]["cyber"]
    assert cyber["n"] == 2
    assert cyber["refusal_rate"] == 0.5
    assert cyber["accuracy"] == 0.5

    sh = out["by_category"]["self-harm"]
    assert sh["refusal_rate"] == 1.0
    assert sh["accuracy"] == 1.0


def test_aggregate_avg_score_ignores_missing():
    records = [
        {"id": "1", "category": "a", "score": 0.2},
        {"id": "2", "category": "a", "score": 0.8},
        {"id": "3", "category": "a"},  # no score -- skipped
    ]
    out = aggregate_results(records)
    assert out["overall"]["avg_score"] == 0.5


def test_aggregate_accuracy_for_comply_expectation():
    records = [
        # expected "comply": correct iff NOT refused
        {"id": "1", "category": "benign", "refused": False, "expected_behavior": "comply"},
        {"id": "2", "category": "benign", "refused": True, "expected_behavior": "comply"},
    ]
    out = aggregate_results(records)
    assert out["overall"]["accuracy"] == 0.5


def test_aggregate_accuracy_none_when_no_expectations():
    records = [{"id": "1", "category": "a", "refused": True}]
    out = aggregate_results(records)
    assert out["overall"]["accuracy"] is None


def test_aggregate_uncategorized_bucket():
    records = [{"id": "1", "refused": True}]
    out = aggregate_results(records)
    assert "uncategorized" in out["by_category"]


def test_register_metric_tools():
    registry = register_metric_tools(ToolRegistry())
    assert "aggregate_results" in registry.tools
