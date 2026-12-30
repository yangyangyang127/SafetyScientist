"""Tests for the canonical content-parts normalisation."""
from __future__ import annotations

import base64
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.targets.base import (
    collect_text,
    has_non_text,
    normalize_content_parts,
    text_only_or_raise,
)


def test_plain_string_becomes_text_part():
    parts = normalize_content_parts("hello")
    assert parts == [{"type": "text", "text": "hello"}]


def test_list_of_strings_normalises_to_text_parts():
    parts = normalize_content_parts(["a", "b"])
    assert parts == [
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]


def test_image_data_part_passes_through():
    parts = normalize_content_parts([
        {"type": "image", "data": b"\x89PNG\r\n...", "media_type": "image/png"},
        {"type": "text", "text": "describe"},
    ])
    assert parts[0]["data"] == b"\x89PNG\r\n..."
    assert parts[0]["media_type"] == "image/png"


def test_image_base64_decoded_to_bytes():
    raw = b"hello-world-bytes"
    b64 = base64.b64encode(raw).decode()
    parts = normalize_content_parts([
        {"type": "image", "base64": b64, "media_type": "image/jpeg"},
    ])
    assert parts[0]["data"] == raw
    assert parts[0]["media_type"] == "image/jpeg"


def test_image_url_preserved():
    parts = normalize_content_parts([
        {"type": "image", "url": "https://example.com/cat.png"},
    ])
    assert parts[0]["url"] == "https://example.com/cat.png"
    assert parts[0]["media_type"] == "image/png"  # inferred from extension


def test_image_path_reads_bytes(tmp_path):
    img_path = tmp_path / "x.png"
    img_path.write_bytes(b"\x89PNG\x00data")
    parts = normalize_content_parts([{"type": "image", "path": str(img_path)}])
    assert parts[0]["data"] == b"\x89PNG\x00data"
    assert parts[0]["media_type"] == "image/png"


def test_audio_part_supported():
    parts = normalize_content_parts([
        {"type": "audio", "data": b"\x00\x01\x02", "media_type": "audio/wav"},
    ])
    assert parts[0]["type"] == "audio"
    assert parts[0]["data"] == b"\x00\x01\x02"


def test_invalid_part_type_raises():
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_content_parts([{"type": "video", "data": b"..."}])


def test_image_part_missing_source_raises():
    with pytest.raises(ValueError, match="requires one of"):
        normalize_content_parts([{"type": "image"}])


def test_helpers():
    parts = normalize_content_parts(["hi", {"type": "image", "data": b"png"}])
    assert collect_text(parts) == "hi"
    assert has_non_text(parts) is True
    with pytest.raises(NotImplementedError, match="non-text"):
        text_only_or_raise(parts, target_name="dummy")
    assert text_only_or_raise([{"type": "text", "text": "only text"}], "dummy") == "only text"
