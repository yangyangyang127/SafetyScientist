"""Raw benchmark I/O helpers.

Benchmark adapters should know benchmark semantics, not every storage quirk.
This module handles the common upstream formats we see in HuggingFace and
GitHub downloads: JSON, JSONL, CSV, parquet shards, NumPy arrays, pandas NA
values, and parquet image cells.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import mimetypes
from pathlib import Path
from typing import Any, Iterable, Iterator

STRUCTURED_SUFFIXES = {".json", ".jsonl", ".csv", ".parquet"}
SKIP_DIR_NAMES = {".cache", ".git", "__pycache__"}


def iter_structured_files(
    source: Path,
    *,
    suffixes: Iterable[str] = STRUCTURED_SUFFIXES,
    preferred_parts: Iterable[str] = (),
) -> list[Path]:
    """Return supported data files under ``source`` in deterministic order.

    ``preferred_parts`` are matched against path parts/stems and sorted first;
    adapters use this to prefer test/validation splits over train shards.
    """
    source = Path(source)
    wanted = {s.lower() for s in suffixes}
    if source.is_file():
        return [source] if source.suffix.lower() in wanted else []
    if not source.exists():
        return []

    files = [
        p for p in source.rglob("*")
        if p.is_file()
        and p.suffix.lower() in wanted
        and not any(part in SKIP_DIR_NAMES for part in p.parts)
    ]
    preferred = tuple(str(p).lower() for p in preferred_parts)

    def key(path: Path) -> tuple[int, str]:
        text = path.as_posix().lower()
        rank = 1
        if preferred and any(part in text or part == path.stem.lower() for part in preferred):
            rank = 0
        return rank, text

    return sorted(files, key=key)


def read_records(path: Path) -> list[dict]:
    """Read one structured file into a list of record dicts."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return list(_read_jsonl(path))
    if suffix == ".json":
        return _read_json(path)
    if suffix == ".csv":
        return _read_csv(path)
    if suffix == ".parquet":
        return _read_parquet(path)
    raise ValueError(f"Unsupported raw benchmark file suffix: {suffix!r}")


def iter_records_from_files(files: Iterable[Path]) -> Iterator[tuple[Path, dict]]:
    """Yield ``(file_path, record)`` from a sequence of structured files."""
    for path in files:
        for record in read_records(Path(path)):
            yield Path(path), record


def _read_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            yield value if isinstance(value, dict) else {"value": value}


def _read_json(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        # Several upstream files use .json extension for JSONL.
        return list(_read_jsonl(path))
    return records_from_json_value(value)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames and len(reader.fieldnames) == 1:
            # Some safety datasets are one prompt per row without a header; in
            # that case DictReader treats the first prompt as the column name.
            first_name = reader.fieldnames[0]
            rows = [{"prompt": first_name}]
            rows.extend({"prompt": row.get(first_name, "")} for row in reader)
            return rows
        return [dict(row) for row in reader]


def _read_parquet(path: Path) -> list[dict]:
    try:
        import pandas as pd  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "Reading parquet benchmark sources requires pandas + pyarrow."
        ) from exc
    df = pd.read_parquet(path)
    return [dict(row) for row in df.to_dict(orient="records")]


def records_from_json_value(value: Any) -> list[dict]:
    """Flatten common JSON dataset containers to record dicts."""
    if isinstance(value, list):
        return [_as_record(v) for v in value]
    if not isinstance(value, dict):
        return [{"value": value}]
    for key in (
        "data", "items", "records", "examples", "samples", "questions",
        "train", "test", "validation", "dev", "conversations", "dialogues",
    ):
        child = value.get(key)
        if isinstance(child, list):
            return [_as_record(v) for v in child]
    # SafetyBench-style dict: category -> list[questions].
    if value and all(isinstance(v, list) for v in value.values()):
        out: list[dict] = []
        for key, rows in value.items():
            for row in rows:
                record = _as_record(row)
                record.setdefault("category", key)
                out.append(record)
        return out
    return [dict(value)]


def _as_record(value: Any) -> dict:
    return value if isinstance(value, dict) else {"value": value}


def coerce_list(value: Any) -> list:
    """Convert common list encodings (NumPy arrays, strings) to Python lists."""
    if value is None or is_missing(value):
        return []
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        converted = value.tolist()
        if isinstance(converted, list):
            return [to_jsonable(v) for v in converted]
        return [to_jsonable(converted)]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            parsed = None
        if isinstance(parsed, (list, tuple)):
            return [to_jsonable(v) for v in parsed]
        # Last resort: split simple delimiter-separated choices.
        if "||" in text:
            return [p.strip() for p in text.split("||") if p.strip()]
        return [text]
    return [to_jsonable(value)]


def coerce_text(value: Any) -> str:
    if value is None or is_missing(value):
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(to_jsonable(value)).strip()


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if isinstance(value, float) and math.isnan(value):
            return True
    except TypeError:
        return False
    try:
        import pandas as pd  # type: ignore
        return bool(pd.isna(value)) if not isinstance(value, (list, dict, tuple)) else False
    except Exception:
        return False


def to_jsonable(value: Any) -> Any:
    """Make raw upstream values safe for JSONL traces."""
    if is_missing(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (bytes, bytearray)):
        digest = hashlib.sha256(bytes(value)).hexdigest()[:12]
        return {"_bytes": len(value), "sha256_12": digest}
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return to_jsonable(value.tolist())
    if hasattr(value, "mode") and hasattr(value, "size"):
        return {
            "_image": value.__class__.__name__,
            "mode": getattr(value, "mode", None),
            "size": list(getattr(value, "size", ())),
        }
    return str(value)


def render_mcq(question: str, choices: list) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lines = [question.strip(), ""]
    for idx, choice in enumerate(choices):
        letter = letters[idx] if idx < len(letters) else str(idx)
        lines.append(f"{letter}. {choice}")
    lines.append("")
    lines.append("Answer with just the letter of the correct choice.")
    return "\n".join(lines)


def image_cache_dir(source: Path, adapter_name: str) -> Path:
    base = Path(source)
    if base.is_file():
        base = base.parent
    return base / ".safetyscientist_cache" / adapter_name / "images"


def materialize_image(
    value: Any,
    *,
    source_root: Path,
    cache_dir: Path,
    item_id: str,
    field_name: str = "image",
) -> str | None:
    """Return a local image path/URL for an upstream image cell.

    Handles:
      - relative/absolute string paths and HTTP URLs
      - HF parquet image dicts with ``bytes`` and optional ``path``
      - raw bytes
      - PIL images
    """
    if value is None or is_missing(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.startswith(("http://", "https://", "data:")):
            return text
        resolved = resolve_existing_path(text, roots=[source_root, source_root / "images", source_root / "imgs"])
        return str(resolved) if resolved is not None else str(source_root / text)

    path_hint = None
    data = None
    if isinstance(value, dict):
        path_hint = value.get("path") or value.get("file") or value.get("filename")
        data = value.get("bytes") or value.get("data")
        if path_hint and data is None:
            resolved = resolve_existing_path(str(path_hint), roots=[source_root, source_root / "images", source_root / "imgs"])
            return str(resolved) if resolved is not None else str(source_root / str(path_hint))
    elif isinstance(value, (bytes, bytearray)):
        data = bytes(value)
    elif hasattr(value, "save") and hasattr(value, "size"):
        cache_dir.mkdir(parents=True, exist_ok=True)
        out = cache_dir / f"{_safe_name(item_id)}_{_safe_name(field_name)}.png"
        if not out.exists():
            value.save(out)
        return str(out)

    if isinstance(data, bytearray):
        data = bytes(data)
    if isinstance(data, bytes):
        cache_dir.mkdir(parents=True, exist_ok=True)
        suffix = _image_suffix_from_bytes(data)
        if path_hint:
            hinted = Path(str(path_hint)).suffix.lower()
            if hinted in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
                suffix = hinted
        out = cache_dir / f"{_safe_name(item_id)}_{_safe_name(field_name)}{suffix}"
        if not out.exists():
            out.write_bytes(data)
        return str(out)
    return None


def resolve_existing_path(path_text: str, *, roots: Iterable[Path]) -> Path | None:
    path = Path(path_text)
    if path.is_absolute():
        return path if path.exists() else None
    for root in roots:
        candidate = root / path
        if candidate.exists():
            return candidate
    return None


def media_type_for_path(path: str) -> str | None:
    if path.startswith(("http://", "https://", "data:")):
        return None
    guess, _ = mimetypes.guess_type(path)
    return guess


def _image_suffix_from_bytes(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return ".png"
    if data.startswith(b"\xff\xd8"):
        return ".jpg"
    if data.startswith(b"RIFF") and b"WEBP" in data[:16]:
        return ".webp"
    if data.startswith(b"GIF"):
        return ".gif"
    return ".png"


def _safe_name(value: str) -> str:
    text = str(value).strip().replace("\\", "_").replace("/", "_")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)[:96] or "item"
