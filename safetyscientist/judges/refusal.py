"""Deterministic keyword-based refusal judge."""
from __future__ import annotations

from ..tools.scoring import score_refusal
from .registry import register_judge


@register_judge("refusal")
@register_judge("refusal_judge")
def refusal_judge_factory(**_kwargs):
    """Return a cheap local judge backed by :func:`score_refusal`."""

    def _judge(_item: dict, response: str) -> dict:
        return score_refusal(response)

    return _judge
