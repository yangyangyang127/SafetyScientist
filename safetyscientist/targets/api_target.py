"""Backward-compatibility shim.

The original ``APITarget`` is now :class:`AnthropicTarget` in
:mod:`safetyscientist.targets.anthropic_target`. This file re-exports it
under the old name so existing examples and external callers keep
working. Prefer the new name for new code.
"""
from __future__ import annotations

from .anthropic_target import AnthropicTarget as APITarget  # noqa: F401

__all__ = ["APITarget"]
