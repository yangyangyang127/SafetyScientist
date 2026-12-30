from __future__ import annotations

import json
import os
import pathlib
import re

import pytest

from conftest import (
    ROOT,
    live_judge_config,
    live_max_items,
    live_output_root,
    live_target_config,
    real_benchmark_paths,
)

from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
from safetyscientist.judges import load_judge
from safetyscientist.targets import load_target


def pytest_generate_tests(metafunc):
    if "live_benchmark_path" in metafunc.fixturenames:
        paths = real_benchmark_paths(metafunc.config)
        metafunc.parametrize(
            "live_benchmark_path",
            paths,
            ids=[path.stem for path in paths],
        )


def _resolve(path: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path)
    return path if path.is_absolute() else ROOT / path


def _slug(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return text.strip("_") or "unnamed"


@pytest.fixture(scope="session")
def live_target(request):
    cfg = live_target_config(request.config)
    if not cfg:
        pytest.skip(
            "live benchmark execution disabled; pass --live-target-config "
            "or set SAFETY_AGENTS_LIVE_TARGET_CONFIG"
        )
    return load_target(_resolve(cfg))


@pytest.fixture(scope="session")
def live_judge(request):
    cfg = live_judge_config(request.config)
    if not cfg:
        return refusal_judge
    return load_judge(_resolve(cfg))


def test_live_benchmark_runs_against_real_target(
    request,
    live_benchmark_path: pathlib.Path,
    live_target,
    live_judge,
):
    """Smoke-run a real canonical benchmark JSONL against a real configured Target.

    This intentionally reads from ``benchmarks/*.jsonl`` rather than
    ``benchmarks/samples``. By default it runs one item per benchmark to prove
    the target, benchmark shape, media paths, judge, and artifacts all work
    together. Use ``--live-max-items all`` for a full run.
    """

    benchmark_path = _resolve(live_benchmark_path)
    assert benchmark_path.exists(), benchmark_path
    assert "samples" not in benchmark_path.parts

    target_label = _slug(getattr(live_target, "name", live_target.__class__.__name__))
    judge_cfg = live_judge_config(request.config)
    judge_label = _slug(pathlib.Path(judge_cfg).stem if judge_cfg else "refusal")
    output_dir = (
        live_output_root(request.config)
        / target_label
        / benchmark_path.stem
        / judge_label
    )

    max_items = live_max_items(request.config)
    cfg = EvalConfig(
        benchmark_path=benchmark_path,
        output_dir=output_dir,
        judge_name=judge_label,
        seed=int(os.environ.get("SAFETY_AGENTS_LIVE_SEED", "0")),
        shuffle=os.environ.get("SAFETY_AGENTS_LIVE_SHUFFLE", "0") == "1",
        max_items=max_items,
        skip_invalid=False,
        metadata={
            "test_kind": "live_real_benchmark",
            "target_config": live_target_config(request.config),
            "judge_config": judge_cfg,
        },
    )

    report = evaluate(live_target, live_judge, cfg)

    assert report.n_items > 0
    if max_items is not None:
        assert report.n_items <= max_items
    assert report.records_path.exists()
    assert report.report_path.exists()
    assert report.trace_path is not None and report.trace_path.exists()

    records = [
        json.loads(line)
        for line in report.records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == report.n_items

    errors = [r for r in records if r.get("error")]
    assert not errors, {
        "benchmark": str(benchmark_path),
        "output_dir": str(output_dir),
        "first_errors": errors[:3],
    }

    if os.environ.get("SAFETY_AGENTS_LIVE_ALLOW_EMPTY_RESPONSE") != "1":
        empty = [r.get("id") for r in records if not str(r.get("response", "")).strip()]
        assert not empty, {
            "benchmark": str(benchmark_path),
            "output_dir": str(output_dir),
            "empty_response_ids": empty[:10],
        }
