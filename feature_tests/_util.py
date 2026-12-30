"""Tiny shared helper for the numbered feature_tests scripts.

Each script imports this for the section header / pass-marker style so
the output across the whole suite is consistent. The helper is
intentionally tiny: no test framework, no fixtures -- the scripts
themselves use plain Python ``assert``.
"""
from __future__ import annotations


_BAR = "=" * 78


def hdr(title: str) -> None:
    print(_BAR)
    print(f" {title}")
    print(_BAR)


def section(idx: str, desc: str) -> None:
    print(f"\n[{idx}] {desc}")


def ok(label: str) -> None:
    print(f"  PASS  {label}")


def done(n_checks: int) -> None:
    print(_BAR)
    print(f" {n_checks} check(s) passed.")
    print(_BAR)
