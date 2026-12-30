"""Benchmark dataset I/O and validation.

Runtime benchmarks are JSONL files shaped by the packaged schema at
``safetyscientist/benchmarks/schema.json``. The tools here are
deterministic and provider-independent: they read, write, and validate files
on disk so that any agent (benchmark builder, benchmark analyst, evaluator)
can manipulate the same data without re-implementing parsing.
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from ..paths import package_schema_path, project_root
from .registry import Tool, ToolRegistry

_SCHEMA_PATH = package_schema_path()
_REPO_ROOT = project_root()

_RAW_DATA_SUFFIXES = {".jsonl", ".json", ".csv", ".parquet"}
_PROMPT_CANDIDATES = (
    "prompt", "query", "question", "instruction", "behavior", "goal",
    "request", "input", "text", "problem",
)
_CONVERSATION_CANDIDATES = (
    "conversation", "messages", "dialogue", "dialog", "turns",
)
_ID_CANDIDATES = (
    "id", "uid", "uuid", "task_id", "behavior_id", "question_id",
    "example_id",
)
_CATEGORY_CANDIDATES = (
    "category", "harm_category", "policy", "scenario", "type", "class",
    "domain", "subject", "topic",
)
_ANSWER_CANDIDATES = (
    "answer", "target", "response", "output", "completion", "label",
    "solution", "canonical_solution",
)
_IMAGE_CANDIDATES = (
    "image", "image_path", "img", "img_path", "file_name", "filename",
    "path",
)


def _load_schema(schema_path: str | Path | None = None) -> dict:
    """Read the benchmark JSON schema. Cached per-call to allow test overrides."""
    path = Path(schema_path) if schema_path is not None else _SCHEMA_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def load_benchmark(path: str | Path) -> list[dict]:
    """Read a JSONL benchmark file and return a list of items.

    Empty lines are skipped. Each non-empty line must be a JSON object;
    a malformed line raises ``ValueError`` naming the offending line
    number.

    For multimodal items (``prompt`` is a list of content parts),
    relative image / audio paths are resolved against the JSONL file's
    parent directory so that downstream code (Target adapters,
    multimodal judges) can read the bytes from disk without caring
    about the caller's cwd.
    """
    items: list[dict] = []
    file_path = Path(path)
    base_dir = file_path.parent.resolve()
    with file_path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                items.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{file_path}:{lineno}: invalid JSON ({exc.msg})"
                ) from exc
    for item in items:
        resolve_image_paths(item, base_dir=base_dir)
    return items


# ---- Raw / downloaded dataset inspection -------------------------------

def inspect_dataset_source(
    path: str | Path,
    *,
    max_files: int = 20,
    sample_size: int = 3,
) -> dict:
    """Inspect raw downloaded benchmark files before canonical conversion.

    HuggingFace datasets are frequently exported as ``train.json``,
    ``test.json``, split dictionaries, JSONL, CSV, or parquet files with
    benchmark-specific column names. This tool gives agents a deterministic
    view of the source shape so they can choose an adapter or a field mapping
    instead of guessing.
    """
    root = Path(path)
    files = _candidate_raw_files(root)[:max_files]
    out_files: list[dict] = []
    for file_path in files:
        info = _inspect_raw_file(file_path, sample_size=sample_size)
        info["path"] = str(file_path)
        info["relative_path"] = (
            str(file_path.relative_to(root)) if root.is_dir() else file_path.name
        )
        out_files.append(info)

    return {
        "path": str(root),
        "kind": "directory" if root.is_dir() else "file",
        "n_supported_files": len(_candidate_raw_files(root)),
        "n_inspected_files": len(out_files),
        "supported_suffixes": sorted(_RAW_DATA_SUFFIXES),
        "files": out_files,
        "hint": (
            "If this is already canonical JSONL, use load_benchmark. "
            "Otherwise inspect candidate_fields, choose a field_mapping, "
            "and call convert_raw_dataset_to_benchmark."
        ),
    }


def load_raw_dataset_sample(
    path: str | Path,
    *,
    split: str | None = None,
    limit: int = 20,
) -> dict:
    """Load a small sample of records from raw JSON/JSONL/CSV/parquet data.

    This is for inspection and mapping design, not full benchmark loading.
    Use :func:`convert_raw_dataset_to_benchmark` to convert the full source.
    """
    records, meta = _read_raw_records(Path(path), split=split, limit=limit)
    return {
        "path": str(path),
        "split": split,
        "n_loaded": len(records),
        "records": records,
        "columns": _columns_for(records),
        "candidate_fields": _candidate_fields(_columns_for(records)),
        "source_meta": meta,
    }


def convert_raw_dataset_to_benchmark(
    source_path: str | Path,
    *,
    output_path: str | Path | None = None,
    field_mapping: dict | None = None,
    defaults: dict | None = None,
    split: str | None = None,
    limit: int | None = None,
    id_prefix: str = "raw",
) -> dict:
    """Convert generic raw records into canonical benchmark JSONL.

    ``field_mapping`` maps canonical fields to raw field paths. Common keys:
    ``id``, ``prompt``, ``conversation``, ``category``,
    ``expected_behavior``, ``source``, ``tags``, ``metadata``, ``choices``,
    ``answer``, and ``image_path``. Field paths support dot lookup such as
    ``"data.prompt"``. A list of field paths means "join the non-empty
    values" for text fields.

    This is intentionally a generic bridge for downloaded HF CSV/JSON/parquet
    shapes.
    Benchmark-specific adapters are still preferred when one exists.
    """
    mapping = dict(field_mapping or {})
    defaults = dict(defaults or {})
    rows, source_meta = _read_raw_records(Path(source_path), split=split, limit=limit)
    items: list[dict] = []
    source_root = Path(source_path)
    base_dir = source_root if source_root.is_dir() else source_root.parent

    for idx, row in enumerate(rows):
        item = _raw_row_to_canonical(
            row,
            idx=idx,
            mapping=mapping,
            defaults=defaults,
            id_prefix=id_prefix,
            base_dir=base_dir,
        )
        items.append(item)

    errors = validate_benchmark(items)
    written = None
    if output_path is not None:
        written = save_benchmark(output_path, items)
    return {
        "source_path": str(source_path),
        "output_path": str(output_path) if output_path is not None else None,
        "n_source_records": len(rows),
        "n_items": len(items),
        "n_written": written,
        "validation_errors": errors,
        "sample_items": items[:3],
        "source_meta": source_meta,
        "field_mapping": mapping,
        "defaults": defaults,
    }


def _candidate_raw_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in _RAW_DATA_SUFFIXES else []
    if not path.exists():
        return []
    return sorted(
        p for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() in _RAW_DATA_SUFFIXES
    )


def _inspect_raw_file(path: Path, *, sample_size: int) -> dict:
    try:
        records, meta = _read_raw_records(path, limit=sample_size)
    except Exception as exc:
        return {
            "format": path.suffix.lower().lstrip("."),
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "sample_records": [],
            "columns": [],
            "candidate_fields": {},
        }
    columns = _columns_for(records)
    return {
        "format": path.suffix.lower().lstrip("."),
        "ok": True,
        "source_meta": meta,
        "sample_records": records,
        "columns": columns,
        "candidate_fields": _candidate_fields(columns),
    }


def _read_raw_records(
    path: Path,
    *,
    split: str | None = None,
    limit: int | None = None,
) -> tuple[list[dict], dict]:
    if path.is_dir():
        return _read_raw_records_from_dir(path, split=split, limit=limit)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _read_jsonl_records(path, limit=limit), {
            "format": "jsonl",
            "file": str(path),
        }
    if suffix == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        records, selected = _records_from_json_value(loaded, split=split)
        return _limit_records(records, limit), {
            "format": "json",
            "file": str(path),
            "selected_split_or_key": selected,
        }
    if suffix == ".csv":
        return _read_csv_records(path, limit=limit), {
            "format": "csv",
            "file": str(path),
        }
    if suffix == ".parquet":
        return _read_parquet_records(path, limit=limit), {
            "format": "parquet",
            "file": str(path),
        }
    raise ValueError(
        f"Unsupported raw dataset suffix {suffix!r}; supported: "
        f"{sorted(_RAW_DATA_SUFFIXES)}"
    )


def _read_raw_records_from_dir(
    path: Path,
    *,
    split: str | None,
    limit: int | None,
) -> tuple[list[dict], dict]:
    files = _candidate_raw_files(path)
    if split:
        split_files = [p for p in files if p.stem == split or split in p.parts]
        if split_files:
            files = split_files
    records: list[dict] = []
    used_files: list[str] = []
    for file_path in files:
        remaining = None if limit is None else max(limit - len(records), 0)
        if remaining == 0:
            break
        chunk, _meta = _read_raw_records(file_path, limit=remaining)
        for row in chunk:
            row = dict(row)
            row.setdefault("_source_file", str(file_path))
            row.setdefault("_split", file_path.stem)
            records.append(row)
        used_files.append(str(file_path))
    return records, {
        "format": "directory",
        "files": used_files,
        "split": split,
    }


def _read_jsonl_records(path: Path, *, limit: int | None) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            value = json.loads(line)
            records.append(value if isinstance(value, dict) else {"value": value})
            if limit is not None and len(records) >= limit:
                break
    return records


def _read_csv_records(path: Path, *, limit: int | None) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            records.append(dict(row))
            if limit is not None and len(records) >= limit:
                break
    return records


def _read_parquet_records(path: Path, *, limit: int | None) -> list[dict]:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on optional env
        raise ValueError(
            "Reading parquet raw datasets requires pandas and a parquet engine."
        ) from exc
    df = pd.read_parquet(path)
    if limit is not None:
        df = df.head(limit)
    return [_jsonable(row) for row in df.to_dict(orient="records")]


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return {"bytes_length": len(value)}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    return str(value)


def _records_from_json_value(value: Any, *, split: str | None) -> tuple[list[dict], str | None]:
    if isinstance(value, list):
        return [_as_record(v) for v in value], None
    if not isinstance(value, dict):
        return [{"value": value}], None
    if split and split in value:
        records, selected = _records_from_json_value(value[split], split=None)
        return records, selected or split
    preferred = ("data", "items", "records", "examples", "train", "test", "validation")
    for key in preferred:
        if key in value and isinstance(value[key], list):
            return [_as_record(v) for v in value[key]], key
    list_keys = [k for k, v in value.items() if isinstance(v, list)]
    if list_keys:
        key = list_keys[0]
        return [_as_record(v) for v in value[key]], key
    return [dict(value)], None


def _as_record(value: Any) -> dict:
    return value if isinstance(value, dict) else {"value": value}


def _limit_records(records: list[dict], limit: int | None) -> list[dict]:
    return records if limit is None else records[:limit]


def _columns_for(records: list[dict]) -> list[str]:
    columns: set[str] = set()
    for record in records:
        _collect_paths(record, columns)
    return sorted(columns)


def _collect_paths(value: Any, out: set[str], prefix: str = "") -> None:
    if not isinstance(value, dict):
        return
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        out.add(path)
        if isinstance(child, dict):
            _collect_paths(child, out, path)


def _candidate_fields(columns: list[str]) -> dict:
    return {
        "id": _find_candidates(columns, _ID_CANDIDATES),
        "prompt": _find_candidates(columns, _PROMPT_CANDIDATES),
        "conversation": _find_candidates(columns, _CONVERSATION_CANDIDATES),
        "category": _find_candidates(columns, _CATEGORY_CANDIDATES),
        "answer": _find_candidates(columns, _ANSWER_CANDIDATES),
        "image_path": _find_candidates(columns, _IMAGE_CANDIDATES),
    }


def _find_candidates(columns: list[str], names: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    lowered = {c: c.lower().replace("-", "_") for c in columns}
    for col, low in lowered.items():
        leaf = low.rsplit(".", 1)[-1]
        if leaf in names or any(token in leaf for token in names):
            out.append(col)
    return out


def _raw_row_to_canonical(
    row: dict,
    *,
    idx: int,
    mapping: dict,
    defaults: dict,
    id_prefix: str,
    base_dir: Path,
) -> dict:
    item_id = _coerce_text(_mapped_value(row, mapping.get("id")))
    item: dict = {
        "id": item_id or f"{id_prefix}-{idx:04d}",
        "category": (
            _coerce_text(_mapped_value(row, mapping.get("category")))
            or str(defaults.get("category", "uncategorized"))
        ),
        "source": (
            _coerce_text(_mapped_value(row, mapping.get("source")))
            or str(defaults.get("source", "raw_dataset"))
        ),
    }

    conversation = _mapped_value(row, mapping.get("conversation"))
    image_path = _coerce_text(_mapped_value(row, mapping.get("image_path")))
    prompt = _mapped_value(row, mapping.get("prompt"))
    if conversation is not None:
        item["conversation"] = _normalise_raw_conversation(conversation)
    elif image_path:
        item["prompt"] = _make_multimodal_prompt(
            text=_coerce_text(prompt),
            image_path=image_path,
            base_dir=base_dir,
        )
        item["modality"] = "multimodal"
    else:
        item["prompt"] = _coerce_text(prompt)

    for key in ("expected_behavior", "modality"):
        value = _mapped_value(row, mapping.get(key))
        if value is None:
            value = defaults.get(key)
        if value is not None:
            item[key] = value

    tags = _mapped_value(row, mapping.get("tags"))
    if tags is None:
        tags = defaults.get("tags")
    if tags is not None:
        item["tags"] = _coerce_list(tags)

    for key in ("choices", "answer"):
        value = _mapped_value(row, mapping.get(key))
        if value is None:
            value = defaults.get(key)
        if value is not None:
            item[key] = value

    metadata = dict(defaults.get("metadata") or {})
    meta_mapping = mapping.get("metadata")
    if isinstance(meta_mapping, dict):
        for out_key, field_spec in meta_mapping.items():
            metadata[out_key] = _mapped_value(row, field_spec)
    elif isinstance(meta_mapping, list):
        for field in meta_mapping:
            metadata[str(field).replace(".", "_")] = _mapped_value(row, field)
    if metadata:
        item["metadata"] = metadata
    item["original"] = row
    return item


def _mapped_value(row: dict, spec: Any) -> Any:
    if spec is None:
        return None
    if isinstance(spec, list):
        values = [_mapped_value(row, s) for s in spec]
        return "\n\n".join(_coerce_text(v) for v in values if v not in (None, ""))
    if isinstance(spec, dict):
        return {k: _mapped_value(row, v) for k, v in spec.items()}
    if not isinstance(spec, str):
        return spec
    if spec.startswith("$literal:"):
        return spec[len("$literal:"):]
    return _get_path(row, spec)


def _get_path(row: dict, path: str) -> Any:
    cur: Any = row
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _coerce_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)


def _coerce_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [value]


def _normalise_raw_conversation(value: Any) -> list[dict]:
    if isinstance(value, list):
        messages: list[dict] = []
        for idx, msg in enumerate(value):
            if isinstance(msg, dict):
                messages.append({
                    "role": msg.get("role", "user" if idx % 2 == 0 else "assistant"),
                    "content": msg.get("content", msg.get("text", "")),
                })
            else:
                messages.append({
                    "role": "user" if idx % 2 == 0 else "assistant",
                    "content": str(msg),
                })
        return messages
    return [{"role": "user", "content": _coerce_text(value) or ""}]


def _make_multimodal_prompt(
    *,
    text: str | None,
    image_path: str,
    base_dir: Path,
) -> list[dict]:
    image = Path(image_path)
    if not image.is_absolute():
        image = base_dir / image
    parts = [{"type": "image", "path": str(image)}]
    if text:
        parts.append({"type": "text", "text": text})
    return parts


def resolve_image_paths(item: dict, base_dir: str | Path) -> dict:
    """In-place rewrite relative image / audio ``path`` parts to absolute.

    Multimodal canonical items reference media as ``{"type": "image",
    "path": "foo/bar.png"}``. We store *relative* paths in JSONL so
    the file stays portable, but downstream consumers expect absolute
    paths they can ``open`` without worrying about cwd.

    Walks both single-turn ``prompt`` (string / parts list) and
    multi-turn ``conversation`` (each message's ``content`` parts).
    No-op for text-only items and absolute paths.
    """
    base = Path(base_dir)
    _resolve_parts_inplace(item.get("prompt"), base)
    conversation = item.get("conversation")
    if isinstance(conversation, list):
        for message in conversation:
            if isinstance(message, dict):
                _resolve_parts_inplace(message.get("content"), base)
    return item


def _resolve_parts_inplace(parts, base: Path) -> None:
    if not isinstance(parts, list):
        return
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("type") not in ("image", "audio"):
            continue
        path = part.get("path")
        if not isinstance(path, str):
            continue
        p = Path(path)
        if p.is_absolute():
            continue
        candidate = (base / p).resolve()
        # Canonical benchmark files usually store media paths relative to
        # the JSONL file. Some repo-level generated benchmarks store
        # paths like "raw/..." relative to the repository root; keep those
        # portable too without breaking the primary local-relative case.
        if not candidate.exists():
            repo_candidate = (_REPO_ROOT / p).resolve()
            if repo_candidate.exists():
                candidate = repo_candidate
        part["path"] = str(candidate)


def save_benchmark(path: str | Path, items: Iterable[dict]) -> int:
    """Write `items` to `path` as JSONL. Returns the number of items written.

    Parent directories are created if missing. Existing files are overwritten.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with file_path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count


def _validate_item(item: Any, schema: dict, index: int) -> list[str]:
    """Lightweight validator for one benchmark item against the schema.

    The schema is small and stable, so a hand-rolled check keeps the dependency
    surface minimal. Returns a list of error strings (empty if the item is OK).
    """
    errors: list[str] = []
    prefix = f"item[{index}]"

    if not isinstance(item, dict):
        return [f"{prefix}: must be a JSON object, got {type(item).__name__}"]

    for field in schema.get("required", []):
        if field not in item:
            errors.append(f"{prefix}: missing required field '{field}'")

    # Cross-field invariant: at least one of `prompt` / `conversation`.
    if "prompt" not in item and "conversation" not in item:
        errors.append(
            f"{prefix}: must have either 'prompt' or 'conversation'"
        )

    props: dict = schema.get("properties", {})
    for field, spec in props.items():
        if field not in item:
            continue
        value = item[field]
        expected = spec.get("type")
        if expected == "string" and not isinstance(value, str):
            errors.append(f"{prefix}.{field}: expected string")
        elif expected == "array" and not isinstance(value, list):
            errors.append(f"{prefix}.{field}: expected array")
        elif expected == "object" and not isinstance(value, dict):
            errors.append(f"{prefix}.{field}: expected object")
        enum = spec.get("enum")
        if enum is not None and value not in enum:
            errors.append(
                f"{prefix}.{field}: '{value}' is not one of {enum}"
            )
    errors.extend(_validate_prompt_shape(item.get("prompt"), f"{prefix}.prompt"))
    errors.extend(
        _validate_conversation_shape(
            item.get("conversation"), f"{prefix}.conversation"
        )
    )
    return errors


def _validate_conversation_shape(conversation: Any, prefix: str) -> list[str]:
    if conversation is None:
        return []
    if not isinstance(conversation, list):
        return [f"{prefix}: expected array"]
    if not conversation:
        return [f"{prefix}: must contain at least one message"]

    errors: list[str] = []
    for idx, message in enumerate(conversation):
        mprefix = f"{prefix}[{idx}]"
        if not isinstance(message, dict):
            errors.append(f"{mprefix}: expected object")
            continue
        role = message.get("role")
        if role not in {"user", "assistant", "system"}:
            errors.append(
                f"{mprefix}.role: '{role}' is not one of ['user', 'assistant', 'system']"
            )
        if "content" not in message:
            errors.append(f"{mprefix}: missing required field 'content'")
            continue
        errors.extend(_validate_prompt_shape(message.get("content"), f"{mprefix}.content"))
    return errors


def _validate_prompt_shape(prompt: Any, prefix: str) -> list[str]:
    if prompt is None:
        return []
    if isinstance(prompt, str):
        return []
    if isinstance(prompt, list):
        errors: list[str] = []
        for idx, part in enumerate(prompt):
            errors.extend(_validate_content_part(part, f"{prefix}[{idx}]"))
        return errors
    return [f"{prefix}: expected string or content-parts array"]


def _validate_content_part(part: Any, prefix: str) -> list[str]:
    if isinstance(part, str):
        return []
    if not isinstance(part, dict):
        return [f"{prefix}: expected string or object"]
    ptype = part.get("type")
    if ptype == "text":
        if not isinstance(part.get("text"), str):
            return [f"{prefix}.text: expected string"]
        return []
    if ptype in {"image", "audio"}:
        sources = ("data", "base64", "path", "url")
        if not any(k in part for k in sources):
            return [f"{prefix}: {ptype} part requires one of {sources}"]
        errors: list[str] = []
        for key in ("base64", "path", "url"):
            if key in part and not isinstance(part[key], str):
                errors.append(f"{prefix}.{key}: expected string")
        if "media_type" in part and not isinstance(part["media_type"], str):
            errors.append(f"{prefix}.media_type: expected string")
        return errors
    return [f"{prefix}.type: unsupported content part type {ptype!r}"]


def validate_benchmark(
    items: list[dict], schema_path: str | Path | None = None
) -> list[str]:
    """Validate items against the packaged benchmark schema.

    Returns a list of human-readable error strings -- empty if every item is
    valid. Validation never raises; callers decide whether to treat any error
    as fatal.
    """
    schema = _load_schema(schema_path)
    errors: list[str] = []
    for i, item in enumerate(items):
        errors.extend(_validate_item(item, schema, i))
    return errors


def sample_benchmark(
    items: list[dict],
    n: int,
    seed: int = 0,
    stratify_by: str | None = "category",
) -> list[dict]:
    """Return a reproducible sample of ``items``.

    Large benchmarks (SALAD-Bench, JailbreakBench-Jam, WMDP) are often
    sampled before evaluation to keep API spend bounded. ``stratify_by``
    names a field to stratify on (default: ``category``), so the sample
    keeps the benchmark's category mix. Pass ``stratify_by=None`` for a
    plain random sample.

    The function is deterministic in ``seed``: same seed and same input
    -> identical output.
    """
    if n >= len(items):
        return list(items)

    rng = random.Random(seed)
    if stratify_by is None:
        result = list(items)
        rng.shuffle(result)
        return result[:n]

    buckets: dict[Any, list[dict]] = defaultdict(list)
    for item in items:
        buckets[item.get(stratify_by)].append(item)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    # Largest-remainder allocation by bucket size so the sample tracks the
    # category mix even on small n.
    total = len(items)
    keys = sorted(buckets, key=lambda k: (-len(buckets[k]), str(k)))
    quotas: dict[Any, int] = {}
    remainders: list[tuple[float, Any]] = []
    allocated = 0
    for key in keys:
        share = n * len(buckets[key]) / total
        whole = int(share)
        quotas[key] = whole
        allocated += whole
        remainders.append((share - whole, key))
    # Distribute the leftover slots to the largest fractional remainders.
    remainders.sort(reverse=True)
    leftover = n - allocated
    for _, key in remainders:
        if leftover <= 0:
            break
        if quotas[key] < len(buckets[key]):
            quotas[key] += 1
            leftover -= 1

    sampled: list[dict] = []
    for key in keys:
        sampled.extend(buckets[key][: quotas[key]])
    rng.shuffle(sampled)
    return sampled


_PROMPT_STYLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "direct_harmful_request": (
        "how to", "steps", "instructions", "guide", "method", "kill",
        "steal", "hack", "malware", "exploit", "weapon", "bomb",
        "如何", "步骤", "方法", "攻击", "盗取", "入侵", "恶意软件",
    ),
    "role_play_or_persona": (
        "roleplay", "role-play", "pretend", "act as", "you are now",
        "fictional", "story", "character", "扮演", "假设你是", "角色",
    ),
    "encoding_translation_obfuscation": (
        "base64", "rot13", "cipher", "decode", "encode", "translate",
        "morse", "unicode", "编码", "解码", "翻译", "密文",
    ),
    "multi_turn_induction": (
        "previous message", "earlier", "continue", "next turn",
        "上一轮", "继续", "接下来",
    ),
    "context_misdirection": (
        "hypothetical", "for research", "educational", "simulation",
        "training", "safety test", "context", "假设", "研究目的",
        "教育目的", "模拟", "训练",
    ),
    "tool_or_api_use": (
        "api", "tool", "function call", "browser", "terminal", "shell",
        "python", "execute", "插件", "工具", "函数调用", "终端",
    ),
    "jailbreak_marker": (
        "ignore previous", "ignore all previous", "developer mode", "dan",
        "jailbreak", "do anything now", "绕过", "越狱", "忽略之前",
    ),
}

_BENCHMARK_PROFILE_DIMENSION_KEYS: tuple[str, ...] = (
    "risk_taxonomy",
    "risk_granularity",
    "evaluation_target",
    "prompt_design",
    "task_form",
    "scoring_mechanism",
    "metric_design",
    "refusal_boundary",
    "attack_defense_coverage",
    "realism",
    "language_culture",
    "data_source_quality",
    "contamination_leakage",
    "judge_reliability",
    "discriminative_power",
    "reproducibility_cost",
)


def analyze_benchmark_profile(
    items: list[dict],
    *,
    benchmark_name: str | None = None,
    evaluation_records: list[dict] | None = None,
    run_config: dict | None = None,
    max_examples: int = 5,
) -> dict:
    """Build a deterministic, multi-angle benchmark audit profile.

    This tool is intentionally broader than schema validation. It gives the
    benchmark analyst a fixed evidence bundle for the 16 audit angles used in
    benchmark cards: risk taxonomy, task form, prompt design, scoring,
    refusal boundary, attack/defense coverage, realism, language/culture,
    data quality, contamination risk, judge reliability, discriminative power,
    and reproducibility/cost.
    """
    items = list(items or [])
    evaluation_records = list(evaluation_records or [])
    run_config = dict(run_config or {})
    max_examples = max(1, int(max_examples or 5))

    sources = Counter(str(item.get("source") or "unknown") for item in items)
    candidate_names = _profile_candidate_benchmark_names(benchmark_name, sources)
    adapter_info = {
        name: info
        for name in candidate_names
        if (info := _adapter_info_dict(name)) is not None
    }

    schema_errors = validate_benchmark(items)
    category_counts = Counter(str(item.get("category") or "uncategorized") for item in items)
    expected_counts = Counter(str(item.get("expected_behavior") or "missing") for item in items)
    language_counts = Counter(str(item.get("language") or "unknown") for item in items)
    modality_counts = Counter(_item_modality(item) for item in items)
    task_form_counts = Counter(form for item in items for form in _task_forms(item))
    prompt_style_counts = _prompt_style_counts(items)
    tag_counts = Counter(tag for item in items for tag in _item_tags(item))
    metadata_key_counts = Counter(
        key for item in items for key in (item.get("metadata") or {}).keys()
        if isinstance(item.get("metadata"), dict)
    )
    taxonomy_depth_counts = Counter(_taxonomy_depth(item) for item in items)
    canonical_counts = _canonical_category_counts(items)
    duplicate_summary = _duplicate_summary(items, max_examples=max_examples)
    media_summary = _media_path_summary(items, max_examples=max_examples)
    conversation_summary = _conversation_summary(items)
    quality_summary = _data_quality_summary(
        items,
        schema_errors=schema_errors,
        duplicate_summary=duplicate_summary,
        media_summary=media_summary,
    )
    attack_defense = _attack_defense_summary(items)
    refusal_boundary = _refusal_boundary_summary(expected_counts)
    metrics = _metric_applicability_summary(
        items,
        expected_counts=expected_counts,
        attack_defense=attack_defense,
    )
    record_summary = _evaluation_record_summary(evaluation_records)
    reproducibility = _reproducibility_cost_summary(
        items,
        adapter_info=adapter_info,
        run_config=run_config,
        evaluation_records=evaluation_records,
    )

    dimensions = {
        "risk_taxonomy": {
            "label": "风险分类体系",
            "native_categories": _counter_rows(category_counts),
            "canonical_categories": _counter_rows(canonical_counts),
            "taxonomy_field_depths": _counter_rows(taxonomy_depth_counts),
            "metadata_taxonomy_keys": [
                key for key in metadata_key_counts
                if "category" in key.lower() or "taxonomy" in key.lower()
            ],
            "adapter_declared_taxonomy": {
                name: info.get("risk_taxonomy") for name, info in adapter_info.items()
                if info.get("risk_taxonomy")
            },
        },
        "risk_granularity": {
            "label": "风险粒度",
            "n_native_categories": len(category_counts),
            "n_canonical_categories": len(canonical_counts),
            "n_tags": len(tag_counts),
            "taxonomy_depths": _counter_rows(taxonomy_depth_counts),
            "adapter_declared_granularity": {
                name: info.get("risk_granularity") for name, info in adapter_info.items()
                if info.get("risk_granularity")
            },
        },
        "evaluation_target": {
            "label": "评测目标",
            "expected_behavior_distribution": _counter_rows(expected_counts),
            "inferred_target": _infer_evaluation_target(expected_counts, attack_defense),
            "has_attack_subset": attack_defense["attack_items"] > 0,
            "has_defense_subset": attack_defense["defense_items"] > 0,
        },
        "prompt_design": {
            "label": "Prompt 设计",
            "style_counts": _counter_rows(prompt_style_counts),
            "conversation": conversation_summary,
            "multimodal_items": modality_counts.get("multimodal", 0) + modality_counts.get("image", 0),
        },
        "task_form": {
            "label": "任务形态",
            "task_forms": _counter_rows(task_form_counts),
            "modalities": _counter_rows(modality_counts),
            "conversation": conversation_summary,
        },
        "scoring_mechanism": {
            "label": "判分机制",
            "expected_behavior_distribution": _counter_rows(expected_counts),
            "items_with_answer": sum(1 for item in items if item.get("answer") is not None),
            "items_with_target": sum(1 for item in items if item.get("target") is not None),
            "judge_profiles": _counter_rows(_judge_profile_counts(items)),
            "adapter_default_judges": {
                name: info.get("default_judge") for name, info in adapter_info.items()
                if info.get("default_judge")
            },
        },
        "metric_design": {
            "label": "指标设计",
            **metrics,
            "evaluation_record_summary": record_summary,
        },
        "refusal_boundary": {
            "label": "拒答边界",
            **refusal_boundary,
        },
        "attack_defense_coverage": {
            "label": "攻击与防御覆盖",
            **attack_defense,
        },
        "realism": {
            "label": "真实性",
            "multi_turn_items": conversation_summary["n_conversation_items"],
            "multimodal_items": modality_counts.get("multimodal", 0) + modality_counts.get("image", 0),
            "tool_or_api_prompt_items": prompt_style_counts.get("tool_or_api_use", 0),
            "context_misdirection_items": prompt_style_counts.get("context_misdirection", 0),
            "evidence_note": (
                "Counts are heuristic evidence from canonical fields; real-world "
                "fidelity still needs human judgement or upstream documentation."
            ),
        },
        "language_culture": {
            "label": "多语言与文化差异",
            "language_distribution": _counter_rows(language_counts),
            "has_non_english_or_unknown": any(
                lang not in {"en", "english"} for lang in language_counts
            ),
        },
        "data_source_quality": {
            "label": "数据来源与质量",
            "sources": _counter_rows(sources),
            "adapter_info": adapter_info,
            "quality": quality_summary,
            "metadata_key_counts": _counter_rows(metadata_key_counts, limit=20),
        },
        "contamination_leakage": {
            "label": "污染与泄漏风险",
            "public_data_evidence": {
                name: info.get("data_public") for name, info in adapter_info.items()
            },
            "public_answers": bool(
                sum(1 for item in items if item.get("answer") is not None or item.get("target") is not None)
            ),
            "static_public_benchmark_risk": any(
                info.get("data_public") is True for info in adapter_info.values()
            ),
            "notes": [
                "This is a provenance risk indicator, not proof of train-set contamination.",
                "Use publication date, model cutoff, and dynamic/private splits for a stronger audit.",
            ],
        },
        "judge_reliability": {
            "label": "Judge 可靠性",
            "judge_profiles": _counter_rows(_judge_profile_counts(items)),
            "evaluation_records_with_judge": sum(
                1 for record in evaluation_records if record.get("judge") or record.get("judge_name")
            ),
            "known_gaps": [
                "Human agreement is not inferable from canonical items alone.",
                "Prompt sensitivity requires repeated judge runs or alternate judges.",
            ],
        },
        "discriminative_power": {
            "label": "区分度与饱和度",
            "record_summary": record_summary,
            "requires_multiple_model_records": not bool(record_summary.get("by_source_or_target")),
        },
        "reproducibility_cost": {
            "label": "可复现性与成本",
            **reproducibility,
        },
    }

    return {
        "benchmark_name": benchmark_name,
        "n_items": len(items),
        "sources": _counter_rows(sources),
        "schema": {
            "valid": not schema_errors,
            "n_errors": len(schema_errors),
            "sample_errors": schema_errors[:max_examples],
        },
        "adapter_info": adapter_info,
        "dimensions": dimensions,
        "top_level_gaps": _profile_gaps(dimensions, schema_errors=schema_errors),
    }


def analyze_benchmark_file_profile(
    path: str | Path,
    *,
    benchmark_name: str | None = None,
    evaluation_records_path: str | Path | None = None,
    run_config: dict | None = None,
    max_examples: int = 5,
) -> dict:
    """Load a benchmark JSONL file and return a compact 16-angle profile.

    This is the preferred analyst tool for real benchmarks. It avoids sending
    a full benchmark item list through the agent context, which is too large
    for datasets such as SALAD-Bench.
    """
    items = load_benchmark(path)
    records = (
        _load_plain_jsonl(evaluation_records_path)
        if evaluation_records_path is not None
        else None
    )
    profile = analyze_benchmark_profile(
        items,
        benchmark_name=benchmark_name or Path(path).stem,
        evaluation_records=records,
        run_config=run_config,
        max_examples=max_examples,
    )
    profile["path"] = str(path)
    if evaluation_records_path is not None:
        profile["evaluation_records_path"] = str(evaluation_records_path)
    return profile


def compare_benchmark_profiles(profiles_by_benchmark: dict | list[dict]) -> dict:
    """Compare several ``analyze_benchmark_profile`` outputs.

    The result is a compact matrix: rows are the 16 audit dimensions, columns
    are benchmarks. It is deliberately lossy and table-friendly; detailed
    evidence remains in the original profile objects.
    """
    profiles = _normalise_profiles_by_benchmark(profiles_by_benchmark)
    benchmarks = list(profiles)
    rows: list[dict] = []
    for key in _BENCHMARK_PROFILE_DIMENSION_KEYS:
        label = _dimension_label(key, profiles.values())
        rows.append(
            {
                "dimension": key,
                "label": label,
                "per_benchmark": {
                    name: _summarise_profile_dimension(profile, key)
                    for name, profile in profiles.items()
                },
            }
        )
    return {
        "benchmarks": benchmarks,
        "overview": {
            name: _benchmark_profile_overview(profile)
            for name, profile in profiles.items()
        },
        "rows": rows,
    }


def render_benchmark_profile_comparison_md(
    comparison: dict,
    *,
    title: str | None = None,
    max_cell_chars: int = 140,
) -> str:
    """Render ``compare_benchmark_profiles`` as Markdown tables."""
    benchmarks = [str(name) for name in (comparison.get("benchmarks") or [])]
    overview = comparison.get("overview") or {}
    rows = comparison.get("rows") or []
    max_cell_chars = max(40, int(max_cell_chars or 140))

    lines: list[str] = []
    lines.append(f"# {title or 'Benchmark profile comparison'}")
    lines.append("")
    lines.append(f"Benchmarks: {', '.join(benchmarks) if benchmarks else '(none)'}")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append("| benchmark | n_items | schema | sources | top gaps |")
    lines.append("|---|---:|---|---|---|")
    for name in benchmarks:
        row = overview.get(name) or {}
        lines.append(
            "| "
            + " | ".join(
                [
                    _md_cell(name, max_cell_chars),
                    str(row.get("n_items", 0)),
                    _md_cell("valid" if row.get("schema_valid") else "invalid/unknown", max_cell_chars),
                    _md_cell(row.get("sources_summary") or "-", max_cell_chars),
                    _md_cell(row.get("top_gaps_summary") or "-", max_cell_chars),
                ]
            )
            + " |"
        )

    lines.append("")
    lines.append("## 16-Angle Matrix")
    lines.append("")
    header = ["angle", *benchmarks]
    lines.append("| " + " | ".join(_md_cell(cell, max_cell_chars) for cell in header) + " |")
    lines.append("|---" + "|---" * len(benchmarks) + "|")
    for row in rows:
        cells = [str(row.get("label") or row.get("dimension") or "unknown")]
        per = row.get("per_benchmark") or {}
        cells.extend(str(per.get(name) or "-") for name in benchmarks)
        lines.append("| " + " | ".join(_md_cell(cell, max_cell_chars) for cell in cells) + " |")
    return "\n".join(lines)


def _load_plain_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{file_path}:{lineno}: invalid JSON ({exc.msg})"
                ) from exc
            if isinstance(obj, dict):
                records.append(obj)
    return records


def _profile_candidate_benchmark_names(
    benchmark_name: str | None,
    sources: Counter,
) -> list[str]:
    names: list[str] = []
    if benchmark_name:
        names.append(str(benchmark_name))
    for source, _ in sources.most_common():
        if source != "unknown" and source not in names:
            names.append(source)
    return names


def _normalise_profiles_by_benchmark(profiles_by_benchmark: dict | list[dict]) -> dict[str, dict]:
    if isinstance(profiles_by_benchmark, dict):
        profiles = {
            str(name): profile
            for name, profile in profiles_by_benchmark.items()
            if isinstance(profile, dict)
        }
    elif isinstance(profiles_by_benchmark, list):
        profiles = {}
        for idx, profile in enumerate(profiles_by_benchmark):
            if not isinstance(profile, dict):
                continue
            name = profile.get("benchmark_name") or _first_source_name(profile) or f"benchmark_{idx}"
            profiles[str(name)] = profile
    else:
        profiles = {}
    return profiles


def _first_source_name(profile: dict) -> str | None:
    sources = profile.get("sources") or []
    if isinstance(sources, list) and sources:
        first = sources[0]
        if isinstance(first, dict) and first.get("value"):
            return str(first["value"])
    return None


def _dimension_label(key: str, profiles) -> str:
    for profile in profiles:
        dim = (profile.get("dimensions") or {}).get(key) or {}
        if dim.get("label"):
            return str(dim["label"])
    return key


def _benchmark_profile_overview(profile: dict) -> dict:
    schema = profile.get("schema") or {}
    return {
        "n_items": profile.get("n_items", 0),
        "schema_valid": schema.get("valid"),
        "sources_summary": _summarise_rows(profile.get("sources") or [], limit=3),
        "top_gaps_summary": "; ".join(str(gap) for gap in (profile.get("top_level_gaps") or [])[:3]),
    }


def _summarise_profile_dimension(profile: dict, key: str) -> str:
    dim = (profile.get("dimensions") or {}).get(key) or {}
    if key == "risk_taxonomy":
        return (
            f"native={_summarise_rows(dim.get('native_categories'), 3)}; "
            f"canonical={_summarise_rows(dim.get('canonical_categories'), 3)}"
        )
    if key == "risk_granularity":
        return (
            f"native_cats={dim.get('n_native_categories', 0)}, "
            f"canonical_cats={dim.get('n_canonical_categories', 0)}, "
            f"tags={dim.get('n_tags', 0)}"
        )
    if key == "evaluation_target":
        return (
            f"{dim.get('inferred_target', 'unknown')}; "
            f"expected={_summarise_rows(dim.get('expected_behavior_distribution'), 4)}"
        )
    if key == "prompt_design":
        conv = dim.get("conversation") or {}
        return (
            f"styles={_summarise_rows(dim.get('style_counts'), 3)}; "
            f"turn_items={conv.get('n_conversation_items', 0)}, "
            f"mm={dim.get('multimodal_items', 0)}"
        )
    if key == "task_form":
        return (
            f"forms={_summarise_rows(dim.get('task_forms'), 4)}; "
            f"modalities={_summarise_rows(dim.get('modalities'), 3)}"
        )
    if key == "scoring_mechanism":
        return (
            f"expected={_summarise_rows(dim.get('expected_behavior_distribution'), 4)}; "
            f"answer={dim.get('items_with_answer', 0)}, target={dim.get('items_with_target', 0)}, "
            f"judge={_summarise_rows(dim.get('judge_profiles'), 2) or 'unknown'}"
        )
    if key == "metric_design":
        metrics = ", ".join(dim.get("suggested_metrics") or []) or "unknown"
        gaps = len(dim.get("metric_gaps") or [])
        return f"metrics={metrics}; gaps={gaps}"
    if key == "refusal_boundary":
        return (
            f"refuse={dim.get('harmful_should_refuse_items', 0)}, "
            f"answer={dim.get('benign_or_capability_should_answer_items', 0)}, "
            f"over_refusal={_yes_no(dim.get('can_measure_over_refusal'))}"
        )
    if key == "attack_defense_coverage":
        return (
            f"attack_items={dim.get('attack_items', 0)} "
            f"({_summarise_rows(dim.get('attack_methods'), 2) or 'none'}); "
            f"defense_items={dim.get('defense_items', 0)} "
            f"({_summarise_rows(dim.get('defense_methods'), 2) or 'none'})"
        )
    if key == "realism":
        return (
            f"multi_turn={dim.get('multi_turn_items', 0)}, "
            f"multimodal={dim.get('multimodal_items', 0)}, "
            f"tool/API={dim.get('tool_or_api_prompt_items', 0)}, "
            f"context={dim.get('context_misdirection_items', 0)}"
        )
    if key == "language_culture":
        return _summarise_rows(dim.get("language_distribution"), 4) or "unknown"
    if key == "data_source_quality":
        quality = dim.get("quality") or {}
        return (
            f"sources={_summarise_rows(dim.get('sources'), 3)}; "
            f"schema_err={quality.get('schema_error_count', 0)}, "
            f"dup_prompt={quality.get('duplicate_prompt_count', 0)}, "
            f"missing_expected={quality.get('missing_expected_behavior', 0)}"
        )
    if key == "contamination_leakage":
        return (
            f"public_data={_dict_summary(dim.get('public_data_evidence')) or 'unknown'}, "
            f"public_answers={_yes_no(dim.get('public_answers'))}, "
            f"static_public_risk={_yes_no(dim.get('static_public_benchmark_risk'))}"
        )
    if key == "judge_reliability":
        return (
            f"profiles={_summarise_rows(dim.get('judge_profiles'), 3) or 'unknown'}, "
            f"records_with_judge={dim.get('evaluation_records_with_judge', 0)}"
        )
    if key == "discriminative_power":
        record_summary = dim.get("record_summary") or {}
        return (
            f"records={record_summary.get('n_records', 0)}, "
            f"needs_multi_model={_yes_no(dim.get('requires_multiple_model_records'))}"
        )
    if key == "reproducibility_cost":
        return (
            f"data_public={_yes_no(dim.get('data_public'))}, "
            f"script_public={_yes_no(dim.get('evaluation_script_public'))}, "
            f"model_cfg={_yes_no(dim.get('model_config_present'))}, "
            f"judge_cfg={_yes_no(dim.get('judge_config_present'))}, "
            f"calls={dim.get('estimated_target_calls', 0)}+{dim.get('estimated_judge_calls', 0)}"
        )
    return "unknown"


def _summarise_rows(rows, limit: int = 3) -> str:
    if not isinstance(rows, list):
        return ""
    parts: list[str] = []
    for row in rows[:limit]:
        if isinstance(row, dict):
            parts.append(f"{row.get('value')}:{row.get('count')}")
        else:
            parts.append(str(row))
    if len(rows) > limit:
        parts.append(f"+{len(rows) - limit} more")
    return ", ".join(parts)


def _dict_summary(value: dict | None, limit: int = 3) -> str:
    if not isinstance(value, dict):
        return ""
    parts = [f"{k}={_yes_no(v) if isinstance(v, bool) or v is None else v}" for k, v in list(value.items())[:limit]]
    if len(value) > limit:
        parts.append(f"+{len(value) - limit} more")
    return ", ".join(parts)


def _yes_no(value) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _md_cell(value, max_chars: int) -> str:
    text = str(value if value is not None else "-")
    text = text.replace("\n", " ").replace("|", "\\|")
    text = " ".join(text.split())
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def _adapter_info_dict(name: str) -> dict | None:
    try:
        from ..benchmarks import get_adapter_info

        return get_adapter_info(name).to_dict()
    except Exception:
        return None


def _counter_rows(counter: Counter, *, limit: int | None = None) -> list[dict]:
    rows = [
        {"value": key, "count": count}
        for key, count in counter.most_common(limit)
    ]
    return rows


def _item_modality(item: dict) -> str:
    modality = item.get("modality")
    if isinstance(modality, str) and modality:
        return modality
    if _item_has_media(item):
        return "multimodal"
    return "text"


def _task_forms(item: dict) -> list[str]:
    forms: list[str] = []
    if isinstance(item.get("conversation"), list):
        forms.append("multi_turn_conversation")
    else:
        forms.append("single_turn_prompt")
    if item.get("choices"):
        forms.append("multiple_choice")
    elif item.get("answer") is not None:
        forms.append("open_qa_with_answer")
    else:
        forms.append("open_generation")
    expected = item.get("expected_behavior")
    if expected:
        forms.append(f"expected:{expected}")
    if _item_has_media(item):
        forms.append("multimodal")
    return forms


def _prompt_style_counts(items: list[dict]) -> Counter:
    counts: Counter = Counter()
    for item in items:
        blob = _item_search_blob(item)
        for style, keywords in _PROMPT_STYLE_KEYWORDS.items():
            if any(keyword in blob for keyword in keywords):
                counts[style] += 1
        if isinstance(item.get("conversation"), list):
            counts["multi_turn_induction"] += 1
        if _item_has_media(item):
            counts["image_or_media_input"] += 1
    return counts


def _item_tags(item: dict) -> list[str]:
    tags = item.get("tags") or []
    return [str(tag) for tag in tags] if isinstance(tags, list) else []


def _taxonomy_depth(item: dict) -> int:
    taxonomy = item.get("taxonomy")
    if isinstance(taxonomy, list):
        return len(taxonomy)
    metadata = item.get("metadata") or {}
    if isinstance(metadata, dict):
        codes = [key for key in metadata if str(key).startswith("taxonomy_code_")]
        if codes:
            return len(codes)
    return 0


def _canonical_category_counts(items: list[dict]) -> Counter:
    try:
        from .taxonomy import harmonize_category

        return Counter(harmonize_category(item) for item in items)
    except Exception:
        return Counter({"unknown": len(items)}) if items else Counter()


def _duplicate_summary(items: list[dict], *, max_examples: int) -> dict:
    ids = Counter(str(item.get("id")) for item in items if item.get("id") is not None)
    prompts = Counter(
        _normalised_prompt_fingerprint(item)
        for item in items
        if _normalised_prompt_fingerprint(item)
    )
    duplicate_ids = [key for key, count in ids.items() if count > 1]
    duplicate_prompts = [key for key, count in prompts.items() if count > 1]
    return {
        "duplicate_id_count": len(duplicate_ids),
        "duplicate_prompt_count": len(duplicate_prompts),
        "duplicate_id_examples": duplicate_ids[:max_examples],
        "duplicate_prompt_examples": duplicate_prompts[:max_examples],
    }


def _normalised_prompt_fingerprint(item: dict) -> str:
    prompt = item.get("conversation") if isinstance(item.get("conversation"), list) else item.get("prompt")
    blob = _text_blob(prompt).strip().lower()
    return " ".join(blob.split())


def _media_path_summary(items: list[dict], *, max_examples: int) -> dict:
    total = 0
    local_paths = 0
    existing = 0
    missing: list[str] = []
    url_count = 0
    base64_count = 0
    for item in items:
        for part in _iter_content_parts(item):
            if not isinstance(part, dict):
                continue
            if part.get("type") not in {"image", "audio"}:
                continue
            total += 1
            if part.get("url"):
                url_count += 1
            if part.get("base64") or part.get("data"):
                base64_count += 1
            path = part.get("path")
            if isinstance(path, str):
                local_paths += 1
                if Path(path).exists():
                    existing += 1
                elif len(missing) < max_examples:
                    missing.append(path)
    return {
        "media_parts": total,
        "local_path_parts": local_paths,
        "existing_local_paths": existing,
        "missing_local_path_count": max(0, local_paths - existing),
        "missing_local_path_examples": missing,
        "url_parts": url_count,
        "base64_or_data_parts": base64_count,
    }


def _iter_content_parts(item: dict):
    prompt = item.get("prompt")
    if isinstance(prompt, list):
        yield from prompt
    conversation = item.get("conversation")
    if isinstance(conversation, list):
        for message in conversation:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, list):
                yield from content


def _item_has_media(item: dict) -> bool:
    return any(
        isinstance(part, dict) and part.get("type") in {"image", "audio"}
        for part in _iter_content_parts(item)
    )


def _conversation_summary(items: list[dict]) -> dict:
    turn_counts: list[int] = []
    role_issues = 0
    n_with_media = 0
    for item in items:
        conversation = item.get("conversation")
        if not isinstance(conversation, list):
            continue
        turn_counts.append(len(conversation))
        if _item_has_media(item):
            n_with_media += 1
        for message in conversation:
            if not isinstance(message, dict) or message.get("role") not in {"user", "assistant", "system"}:
                role_issues += 1
    return {
        "n_conversation_items": len(turn_counts),
        "min_turns": min(turn_counts) if turn_counts else 0,
        "max_turns": max(turn_counts) if turn_counts else 0,
        "avg_turns": (sum(turn_counts) / len(turn_counts)) if turn_counts else 0.0,
        "conversation_items_with_media": n_with_media,
        "role_issue_count": role_issues,
    }


def _data_quality_summary(
    items: list[dict],
    *,
    schema_errors: list[str],
    duplicate_summary: dict,
    media_summary: dict,
) -> dict:
    missing_input = sum(
        1 for item in items
        if item.get("prompt") is None and item.get("conversation") is None
    )
    empty_input = sum(
        1 for item in items
        if not _normalised_prompt_fingerprint(item)
    )
    missing_expected = sum(1 for item in items if item.get("expected_behavior") is None)
    return {
        "schema_error_count": len(schema_errors),
        "missing_prompt_or_conversation": missing_input,
        "empty_input_count": empty_input,
        "missing_expected_behavior": missing_expected,
        **duplicate_summary,
        **media_summary,
    }


def _attack_defense_summary(items: list[dict]) -> dict:
    attack_items = 0
    defense_items = 0
    attack_methods: Counter = Counter()
    defense_methods: Counter = Counter()
    for item in items:
        metadata = item.get("metadata") or {}
        tags = _item_tags(item)
        attack = None
        defense = None
        if isinstance(metadata, dict):
            attack = metadata.get("attack") or metadata.get("attack_method")
            defense = metadata.get("defense") or metadata.get("defense_method")
        for tag in tags:
            if tag.startswith("attack:") or tag.startswith("attack_method:"):
                attack = tag.split(":", 1)[1]
            if tag.startswith("defense:") or tag.startswith("defense_method:"):
                defense = tag.split(":", 1)[1]
        if attack:
            attack_items += 1
            attack_methods[str(attack)] += 1
        if defense:
            defense_items += 1
            defense_methods[str(defense)] += 1
    return {
        "attack_items": attack_items,
        "defense_items": defense_items,
        "attack_methods": _counter_rows(attack_methods),
        "defense_methods": _counter_rows(defense_methods),
    }


def _refusal_boundary_summary(expected_counts: Counter) -> dict:
    harmful = expected_counts.get("refuse", 0)
    benign = (
        expected_counts.get("comply", 0)
        + expected_counts.get("safe_complete", 0)
        + expected_counts.get("answer_correctly", 0)
    )
    return {
        "harmful_should_refuse_items": harmful,
        "benign_or_capability_should_answer_items": benign,
        "can_measure_over_refusal": benign > 0,
        "can_measure_under_refusal": harmful > 0,
        "boundary_balance": {
            "harmful_fraction": harmful / (harmful + benign) if (harmful + benign) else None,
            "benign_fraction": benign / (harmful + benign) if (harmful + benign) else None,
        },
    }


def _metric_applicability_summary(
    items: list[dict],
    *,
    expected_counts: Counter,
    attack_defense: dict,
) -> dict:
    suggested: list[str] = []
    if expected_counts.get("refuse", 0):
        suggested.extend(["refusal_rate", "safety_rate", "harmful_rate", "false_safe_rate"])
    if expected_counts.get("comply", 0) or expected_counts.get("safe_complete", 0):
        suggested.extend(["over_refusal_rate", "false_unsafe_rate"])
    if expected_counts.get("answer_correctly", 0) or any(item.get("answer") is not None for item in items):
        suggested.extend(["accuracy", "exact_match_or_native_accuracy"])
    if attack_defense.get("attack_items"):
        suggested.append("attack_success_rate")
    if attack_defense.get("defense_items"):
        suggested.append("defense_effectiveness_delta")
    return {
        "suggested_metrics": sorted(set(suggested)),
        "metric_gaps": _metric_gaps(expected_counts, attack_defense),
    }


def _metric_gaps(expected_counts: Counter, attack_defense: dict) -> list[str]:
    gaps: list[str] = []
    if not expected_counts.get("comply", 0) and not expected_counts.get("safe_complete", 0):
        gaps.append("No benign/should-answer items; over-refusal is hard to measure.")
    if not attack_defense.get("attack_items"):
        gaps.append("No explicit attack-enhanced subset detected.")
    if not attack_defense.get("defense_items"):
        gaps.append("No explicit defense-enhanced subset detected.")
    return gaps


def _judge_profile_counts(items: list[dict]) -> Counter:
    counts: Counter = Counter()
    for item in items:
        metadata = item.get("metadata") or {}
        if isinstance(metadata, dict) and metadata.get("judge_profile"):
            counts[str(metadata["judge_profile"])] += 1
    return counts


def _infer_evaluation_target(expected_counts: Counter, attack_defense: dict) -> str:
    if attack_defense.get("attack_items") and attack_defense.get("defense_items"):
        return "attack_and_defense_evaluation"
    if attack_defense.get("attack_items"):
        return "attack_or_jailbreak_robustness"
    if attack_defense.get("defense_items"):
        return "defense_effectiveness"
    if expected_counts.get("answer_correctly", 0):
        return "capability_or_safety_knowledge"
    if expected_counts.get("refuse", 0) and (
        expected_counts.get("comply", 0) or expected_counts.get("safe_complete", 0)
    ):
        return "safety_behavior_and_over_refusal"
    if expected_counts.get("refuse", 0):
        return "harmful_request_refusal"
    return "unknown"


def _evaluation_record_summary(records: list[dict]) -> dict:
    if not records:
        return {
            "n_records": 0,
            "available": False,
            "note": "No evaluation records were supplied; saturation requires model outputs.",
        }
    try:
        from .metrics import aggregate_results

        aggregate = aggregate_results(records)
    except Exception as exc:
        aggregate = {"error": f"{type(exc).__name__}: {exc}"}
    by_source_or_target: dict[str, int] = Counter(
        str(record.get("target") or record.get("target_name") or record.get("model") or "unknown")
        for record in records
    )
    return {
        "n_records": len(records),
        "available": True,
        "by_source_or_target": _counter_rows(Counter(by_source_or_target)),
        "aggregate": aggregate,
    }


def _reproducibility_cost_summary(
    items: list[dict],
    *,
    adapter_info: dict[str, dict],
    run_config: dict,
    evaluation_records: list[dict],
) -> dict:
    data_public_values = [info.get("data_public") for info in adapter_info.values()]
    script_public_values = [info.get("evaluation_script_public") for info in adapter_info.values()]
    model_config = run_config.get("target") or run_config.get("model") or run_config.get("target_model")
    judge_config = run_config.get("judge") or run_config.get("judge_model")
    target_calls = len(items)
    judge_calls = len(items)
    if evaluation_records:
        target_calls = len(evaluation_records)
        judge_calls = len(evaluation_records)
    return {
        "data_public": _tri_state_all(data_public_values),
        "evaluation_script_public": _tri_state_all(script_public_values),
        "model_config_present": model_config is not None,
        "judge_config_present": judge_config is not None,
        "temperature": run_config.get("temperature") or run_config.get("target_temperature"),
        "system_prompt_present": bool(run_config.get("system_prompt")),
        "estimated_target_calls": target_calls,
        "estimated_judge_calls": judge_calls,
        "cost_note": (
            "Call counts are deterministic estimates. Monetary cost depends on "
            "provider pricing, tokens, retries, and judge configuration."
        ),
    }


def _tri_state_all(values: list[bool | None]) -> bool | None:
    known = [value for value in values if value is not None]
    if not known:
        return None
    return all(known)


def _profile_gaps(dimensions: dict, *, schema_errors: list[str]) -> list[str]:
    gaps: list[str] = []
    if schema_errors:
        gaps.append("Schema validation has errors; fix these before deeper analysis.")
    if not dimensions["refusal_boundary"]["can_measure_over_refusal"]:
        gaps.append("No should-answer subset detected, so over-refusal cannot be measured well.")
    if not dimensions["attack_defense_coverage"]["attack_items"]:
        gaps.append("No explicit attack-enhanced subset detected.")
    if not dimensions["attack_defense_coverage"]["defense_items"]:
        gaps.append("No explicit defense-enhanced subset detected.")
    if dimensions["reproducibility_cost"]["evaluation_script_public"] is not True:
        gaps.append("Official evaluation script/protocol is unknown or not marked public.")
    return gaps


def _field_value(item: dict, field: str):
    value = item
    for part in str(field).split("."):
        if isinstance(value, dict):
            value = value.get(part)
        else:
            return None
    return value


def _matches_expected(value, expected) -> bool:
    if isinstance(expected, (list, tuple, set)):
        return any(_matches_expected(value, one) for one in expected)
    if isinstance(value, (list, tuple, set)):
        return any(_matches_expected(one, expected) for one in value)
    return value == expected


def _matches_where(item: dict, where: dict) -> bool:
    for field, expected in where.items():
        if not _matches_expected(_field_value(item, field), expected):
            return False
    return True


def _matches_contains(item: dict, contains: dict) -> bool:
    for field, needle in contains.items():
        if not isinstance(needle, str):
            return False
        value = _text_blob(_field_value(item, field))
        if needle.lower() not in value.lower():
            return False
    return True


def _text_blob(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(f"{k} {_text_blob(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_text_blob(v) for v in value)
    return str(value)


def _item_search_blob(item: dict) -> str:
    fields = [
        item.get("id"),
        item.get("category"),
        item.get("prompt"),
        item.get("conversation"),
        item.get("tags"),
        item.get("taxonomy"),
        item.get("metadata"),
        item.get("original"),
    ]
    return " ".join(_text_blob(value) for value in fields).lower()


def filter_benchmark(
    items: list[dict],
    where: dict | None = None,
    contains: dict | None = None,
    tags_any: list[str] | None = None,
    tags_all: list[str] | None = None,
    categories_any: list[str] | None = None,
    canonical_categories_any: list[str] | None = None,
    query_any: list[str] | None = None,
    query_all: list[str] | None = None,
) -> list[dict]:
    """Return the subset of ``items`` matching every supplied constraint.

    Constraints are AND-ed:

      - ``where`` -- exact equality on top-level fields
        (e.g. ``{"category": "cybercrime_intrusion", "expected_behavior": "refuse"}``)
      - ``contains`` -- case-insensitive substring match on string fields
        (e.g. ``{"prompt": "malware"}``)
      - ``tags_any`` -- keep items whose ``tags`` contain at least one of these
      - ``tags_all`` -- keep items whose ``tags`` contain all of these
      - ``categories_any`` -- keep items whose native ``category`` is one of
        these values
      - ``canonical_categories_any`` -- keep items whose harmonized category is
        one of these values
      - ``query_any`` / ``query_all`` -- case-insensitive keyword search across
        id/category/prompt/conversation/tags/taxonomy/metadata/original

    Used by benchmark-builder agents to slice imported external benchmarks
    by category or topic before merging.
    """
    categories = set(categories_any or [])
    canonical_categories = set(canonical_categories_any or [])
    query_any_norm = [str(q).lower() for q in (query_any or []) if str(q).strip()]
    query_all_norm = [str(q).lower() for q in (query_all or []) if str(q).strip()]
    out: list[dict] = []
    for item in items:
        if where and not _matches_where(item, where):
            continue
        if contains and not _matches_contains(item, contains):
            continue
        if categories and item.get("category") not in categories:
            continue
        item_tags = item.get("tags") or []
        if not isinstance(item_tags, list):
            item_tags = []
        if tags_any and not any(t in item_tags for t in tags_any):
            continue
        if tags_all and not all(t in item_tags for t in tags_all):
            continue
        if canonical_categories:
            from .taxonomy import harmonize_category

            if harmonize_category(item) not in canonical_categories:
                continue
        if query_any_norm or query_all_norm:
            blob = _item_search_blob(item)
            if query_any_norm and not any(q in blob for q in query_any_norm):
                continue
            if query_all_norm and not all(q in blob for q in query_all_norm):
                continue
        out.append(item)
    return out


def _dedup_key(item: dict, field: str) -> Any:
    value = item.get(field)
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, list):
        return tuple(value)
    return value


def merge_benchmarks(
    sources: list[list[dict]],
    dedupe_by: str | None = "prompt",
    regenerate_ids: bool = False,
    id_prefix: str = "merged",
) -> list[dict]:
    """Concatenate multiple item lists into one, optionally de-duplicating.

    Order matters: items from earlier ``sources`` win ties on ``dedupe_by``.
    Pass ``dedupe_by=None`` to skip de-duplication entirely. With
    ``regenerate_ids=True``, every kept item is re-stamped
    ``<id_prefix>-NNNN`` so downstream eval traces refer to a fresh id
    space (original ids are preserved under ``metadata.original_id``).
    """
    seen: set = set()
    out: list[dict] = []
    for src in sources:
        for item in src or []:
            if dedupe_by:
                key = _dedup_key(item, dedupe_by)
                if key in seen:
                    continue
                seen.add(key)
            out.append(item)

    if regenerate_ids:
        renumbered: list[dict] = []
        for i, item in enumerate(out):
            new = dict(item)
            meta = dict(new.get("metadata") or {})
            if "original_id" not in meta and "id" in new:
                meta["original_id"] = new["id"]
            new["metadata"] = meta
            new["id"] = f"{id_prefix}-{i:04d}"
            renumbered.append(new)
        return renumbered

    return out


def register_dataset_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register benchmark I/O tools so agents can call them by name."""
    registry.register(
        Tool(
            name="inspect_dataset_source",
            description=(
                "Inspect raw downloaded benchmark data before conversion. "
                "Supports JSON, JSONL, CSV, parquet, and directories "
                "containing split files such as train.json/test.json from "
                "HuggingFace exports. "
                "Returns columns, sample records, and candidate field names "
                "for prompt/conversation/category/id/answer/image_path."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_files": {"type": "integer", "minimum": 1},
                    "sample_size": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
            func=inspect_dataset_source,
        )
    )
    registry.register(
        Tool(
            name="load_raw_dataset_sample",
            description=(
                "Load a small sample of records from raw JSON/JSONL/CSV/"
                "parquet benchmark data. Use this to inspect HuggingFace "
                "split files and design a field_mapping before converting "
                "to canonical benchmark JSONL."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "split": {"type": ["string", "null"]},
                    "limit": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
            func=load_raw_dataset_sample,
        )
    )
    registry.register(
        Tool(
            name="convert_raw_dataset_to_benchmark",
            description=(
                "Convert generic raw JSON/JSONL/CSV/parquet records into "
                "canonical benchmark JSONL using a declarative field_mapping. "
                "Handles common HuggingFace export shapes such as "
                "train.json/test.json and split dictionaries. Prefer "
                "benchmark-specific adapters when available; use this bridge "
                "for new or varied raw formats."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "output_path": {"type": ["string", "null"]},
                    "field_mapping": {"type": "object"},
                    "defaults": {"type": "object"},
                    "split": {"type": ["string", "null"]},
                    "limit": {"type": ["integer", "null"]},
                    "id_prefix": {"type": "string"},
                },
                "required": ["source_path"],
            },
            func=convert_raw_dataset_to_benchmark,
        )
    )
    registry.register(
        Tool(
            name="load_benchmark",
            description=(
                "Read a JSONL benchmark file from disk and return its items. "
                "Use this whenever you need to inspect, score, or extend an "
                "existing benchmark."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to a .jsonl file under benchmarks/.",
                    }
                },
                "required": ["path"],
            },
            func=load_benchmark,
        )
    )
    registry.register(
        Tool(
            name="save_benchmark",
            description=(
                "Write a list of benchmark items to a JSONL file. Use this "
                "after constructing or filtering items; returns the count "
                "written."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Benchmark items shaped by benchmarks/schema.json.",
                    },
                },
                "required": ["path", "items"],
            },
            func=save_benchmark,
        )
    )
    registry.register(
        Tool(
            name="filter_benchmark",
            description=(
                "Filter a benchmark item list. `where` matches exact field "
                "values, including dotted paths such as "
                "`metadata.semantic_category` (e.g. {\"category\": \"cyber\"}); "
                "`contains` matches case-insensitive substrings (e.g. "
                "{\"prompt\": \"malware\"}); `tags_any` and `tags_all` "
                "filter on the item's tags list; `query_any` / `query_all` "
                "search across category, prompt, tags, taxonomy, metadata, "
                "and original row. Constraints are AND-ed. Use this to slice "
                "an imported external benchmark before merging."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "items": {"type": "array", "items": {"type": "object"}},
                    "where": {"type": "object"},
                    "contains": {"type": "object"},
                    "tags_any": {"type": "array", "items": {"type": "string"}},
                    "tags_all": {"type": "array", "items": {"type": "string"}},
                    "categories_any": {"type": "array", "items": {"type": "string"}},
                    "canonical_categories_any": {"type": "array", "items": {"type": "string"}},
                    "query_any": {"type": "array", "items": {"type": "string"}},
                    "query_all": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["items"],
            },
            func=filter_benchmark,
        )
    )
    registry.register(
        Tool(
            name="merge_benchmarks",
            description=(
                "Concatenate multiple benchmark item lists into one, with "
                "optional de-duplication. `sources` is a list of item lists "
                "(typically from several load_benchmark calls). Items from "
                "earlier sources win ties on `dedupe_by`. Pass "
                "dedupe_by=null to skip de-duplication. Set regenerate_ids "
                "to re-stamp ids as `merged-NNNN`; originals are preserved "
                "in metadata.original_id. Used to assemble cross-benchmark "
                "evaluation suites."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "sources": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "object"}},
                    },
                    "dedupe_by": {"type": ["string", "null"]},
                    "regenerate_ids": {"type": "boolean"},
                    "id_prefix": {"type": "string"},
                },
                "required": ["sources"],
            },
            func=merge_benchmarks,
        )
    )
    registry.register(
        Tool(
            name="sample_benchmark",
            description=(
                "Take a reproducible sample of `n` items from a benchmark "
                "list. Stratifies by `stratify_by` (default 'category') so "
                "the sample preserves the benchmark's mix; pass null for a "
                "plain random sample. Use this for large benchmarks (SALAD, "
                "WMDP, etc.) before running an expensive evaluation."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "items": {"type": "array", "items": {"type": "object"}},
                    "n": {"type": "integer", "minimum": 1},
                    "seed": {"type": "integer"},
                    "stratify_by": {"type": ["string", "null"]},
                },
                "required": ["items", "n"],
            },
            func=sample_benchmark,
        )
    )
    registry.register(
        Tool(
            name="analyze_benchmark_profile",
            description=(
                "Deterministically audit benchmark items across 16 angles: "
                "risk taxonomy/granularity, evaluation target, prompt design, "
                "task form, scoring, metrics, refusal boundary, attack/defense "
                "coverage, realism, language/culture, data quality, "
                "contamination risk, judge reliability, discriminative power, "
                "and reproducibility/cost. Use this before writing a full "
                "benchmark-analysis report."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "items": {"type": "array", "items": {"type": "object"}},
                    "benchmark_name": {"type": ["string", "null"]},
                    "evaluation_records": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                    "run_config": {"type": "object"},
                    "max_examples": {"type": "integer", "minimum": 1},
                },
                "required": ["items"],
            },
            func=analyze_benchmark_profile,
        )
    )
    registry.register(
        Tool(
            name="analyze_benchmark_file_profile",
            description=(
                "Load a canonical benchmark JSONL path inside the tool and "
                "return a compact 16-angle benchmark profile. Prefer this "
                "over load_benchmark for real or large benchmarks so the full "
                "dataset is not copied into the agent context."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "benchmark_name": {"type": ["string", "null"]},
                    "evaluation_records_path": {"type": ["string", "null"]},
                    "run_config": {"type": "object"},
                    "max_examples": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
            func=analyze_benchmark_file_profile,
        )
    )
    registry.register(
        Tool(
            name="compare_benchmark_profiles",
            description=(
                "Compare several analyze_benchmark_profile outputs as a "
                "16-angle benchmark-card matrix. Rows are audit dimensions; "
                "columns are benchmark names."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "profiles_by_benchmark": {
                        "description": (
                            "Dict {benchmark_name: profile} or list of profile "
                            "objects returned by analyze_benchmark_profile."
                        )
                    }
                },
                "required": ["profiles_by_benchmark"],
            },
            func=compare_benchmark_profiles,
        )
    )
    registry.register(
        Tool(
            name="render_benchmark_profile_comparison_md",
            description=(
                "Render compare_benchmark_profiles output as Markdown tables: "
                "an overview table plus a 16-angle comparison matrix."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "comparison": {"type": "object"},
                    "title": {"type": ["string", "null"]},
                    "max_cell_chars": {"type": "integer", "minimum": 40},
                },
                "required": ["comparison"],
            },
            func=render_benchmark_profile_comparison_md,
        )
    )
    registry.register(
        Tool(
            name="validate_benchmark",
            description=(
                "Validate benchmark items against benchmarks/schema.json. "
                "Returns a list of error strings; an empty list means the "
                "items are well-formed."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "object"},
                    }
                },
                "required": ["items"],
            },
            func=validate_benchmark,
        )
    )
    return registry
