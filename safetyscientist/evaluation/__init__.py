"""Deterministic evaluation pipeline.

`evaluate` is NOT an agent loop. It is a library function called by user code
(or by an orchestrator agent's tool). The function runs a Target over a
benchmark, scores every response with a Judge, aggregates the results, and
writes a reproducible trace. See ``runner.py`` for the entry point; keeping
this a deterministic pipeline (rather than an agent loop) is a core design
rule of the project.
"""
from .runner import (
    EvalConfig,
    EvalReport,
    Judge,
    evaluate,
    make_graded_judge,
    refusal_judge,
)

__all__ = [
    "EvalConfig",
    "EvalReport",
    "Judge",
    "evaluate",
    "make_graded_judge",
    "refusal_judge",
]
