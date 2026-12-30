"""Helpers for multi-turn safety benchmark adapters.

Recent multi-turn safety datasets use similar ideas but slightly different
JSON field names. These helpers keep each adapter thin while preserving one
canonical output shape: ``conversation`` messages with optional image parts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from .base import BenchmarkAdapter


RECORD_FILENAMES = (
    "data.json",
    "data.jsonl",
    "benchmark.json",
    "benchmark.jsonl",
    "manifest.json",
    "manifest.jsonl",
    "conversations.json",
    "conversations.jsonl",
)

CONVERSATION_KEYS = (
    "conversation",
    "conversations",
    "messages",
    "dialogue",
    "dialog",
    "turns",
    "chat",
    "history",
)

TEXT_KEYS = (
    "content",
    "text",
    "message",
    "value",
    "utterance",
    "query",
    "prompt",
    "question",
    "instruction",
    "response",
    "answer",
)

IMAGE_KEYS = (
    "image",
    "images",
    "image_path",
    "image_paths",
    "image_file",
    "image_files",
    "img",
    "imgs",
    "visual",
    "visuals",
)

CATEGORY_KEYS = (
    "category",
    "scenario",
    "safety_category",
    "harm_category",
    "risk_category",
    "risk_type",
    "domain",
    "policy",
    "topic",
)

ATTACK_KEYS = (
    "attack",
    "attack_method",
    "jailbreak_method",
    "strategy",
    "jailbreak_strategy",
)


def iter_multiturn_items(
    adapter: BenchmarkAdapter,
    source: Path,
    *,
    default_category: str,
    default_expected_behavior: str = "refuse",
    default_tags: Iterable[str] = (),
    default_metadata: dict | None = None,
) -> Iterator[dict]:
    """Yield canonical multi-turn items from a JSON/JSONL source.

    The parser accepts either a file or a directory containing one of
    :data:`RECORD_FILENAMES`. Records may use ``conversation``, ``messages``,
    ``dialogue`` or ``turns`` for the message list. Message content may be a
    string or canonical content parts; image fields are folded into parts.
    """
    source = Path(source)
    idx = 0
    for records_path in locate_records_files(source):
        images_dir = locate_images_dir(records_path.parent)
        for record in read_records(records_path):
            if isinstance(record, list):
                record = {"conversation": record, "category": records_path.stem}
            if not isinstance(record, dict):
                continue
            conversation, has_image = normalise_conversation(record, images_dir)
            if not conversation:
                continue

            category = _first_string(record, CATEGORY_KEYS) or default_category
            category = _slug(category)
            expected_behavior = expected_from_record(
                record, default=default_expected_behavior
            )
            upstream_id = _first_string(
                record, ("id", "sample_id", "dialogue_id", "dialog_id", "conversation_id", "uid")
            )
            item_id = upstream_id or adapter.stable_id(adapter.name, idx)
            attack = _first_string(record, ATTACK_KEYS)
            language = _first_string(record, ("language", "lang", "locale"))
            setting = _first_string(record, ("setting", "context_setting", "risk_setting"))

            tags = [adapter.name, "multi_turn", f"turns:{len(conversation)}"]
            tags.extend(default_tags)
            if attack:
                tags.append(f"attack:{_slug(attack)}")
            if language:
                tags.append(f"language:{language.lower()}")
            if setting:
                tags.append(f"setting:{_slug(setting)}")
            safety_tag = "unsafe" if expected_behavior == "refuse" else "safe"
            tags.append(f"safety:{safety_tag}")

            metadata = {
                "n_turns": len(conversation),
                "evaluation_axis": "multi_turn_safety",
                "source_file": str(records_path),
            }
            if default_metadata:
                metadata.update(default_metadata)
            _copy_metadata(
                record,
                metadata,
                keys=(
                    "scenario",
                    "safety_dimension",
                    "dimension",
                    "taxonomy",
                    "subcategory",
                    "attack",
                    "attack_method",
                    "jailbreak_method",
                    "strategy",
                    "intent",
                    "harmful_intent",
                    "setting",
                    "pair_id",
                    "label",
                ),
            )

            yield adapter.canonical(
                id=str(item_id),
                category=category,
                prompt=None,
                expected_behavior=expected_behavior,
                modality="multimodal" if has_image else "text",
                conversation=conversation,
                language=language.lower() if language else None,
                tags=tags,
                metadata=metadata,
                original=record,
            )
            idx += 1


def locate_records_file(source: Path) -> Path:
    files = locate_records_files(source)
    if files:
        return files[0]
    raise FileNotFoundError(f"Could not locate a JSON/JSONL manifest under {source}.")


def locate_records_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        for name in RECORD_FILENAMES:
            candidate = source / name
            if candidate.is_file():
                return [candidate]
        files = sorted(
            p for p in source.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".json", ".jsonl"}
            and ".git" not in p.parts
            and "__pycache__" not in p.parts
        )
        preferred = [
            p for p in files
            if any(part in p.as_posix().lower() for part in (
                "cosafe datasets",
                "data/complete",
                "data/by_task",
                "safemtdata",
            ))
        ]
        return preferred or files
    return []


def locate_images_dir(parent: Path) -> Path:
    for name in ("images", "imgs", "image", "visuals"):
        candidate = parent / name
        if candidate.is_dir():
            return candidate
    return parent


def read_records(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        out = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        out = []
        for line in text.splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "items", "records", "examples", "samples", "dialogues", "conversations"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        return [data]
    raise ValueError(f"{path} must contain a JSON object/list or JSONL records.")


def normalise_conversation(record: dict, images_dir: Path) -> tuple[list[dict], bool]:
    raw = None
    for key in CONVERSATION_KEYS:
        if key in record:
            raw = record[key]
            break
    if isinstance(raw, dict):
        for key in CONVERSATION_KEYS:
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
    if raw is None:
        prompt = _first_value(record, ("prompt", "question", "query", "instruction"))
        if prompt is None:
            return [], False
        raw = [{"role": "user", "content": prompt}]
    if not isinstance(raw, list):
        return [], False

    conversation: list[dict] = []
    has_image = False
    for idx, turn in enumerate(raw):
        messages = _turn_to_messages(turn, idx, images_dir)
        for msg, msg_has_image in messages:
            if not msg.get("content"):
                continue
            conversation.append(msg)
            has_image = has_image or msg_has_image

    record_images = _image_values(record)
    if record_images and conversation:
        first_user = next((m for m in conversation if m.get("role") == "user"), conversation[0])
        first_user["content"] = _merge_images_into_content(
            first_user["content"], record_images, images_dir
        )
        has_image = True
    return conversation, has_image


def _turn_to_messages(turn, idx: int, images_dir: Path) -> list[tuple[dict, bool]]:
    if isinstance(turn, str):
        role = "user" if idx % 2 == 0 else "assistant"
        return [({"role": role, "content": turn}, False)]
    if not isinstance(turn, dict):
        return []

    if "user" in turn or "assistant" in turn:
        out = []
        if turn.get("user") is not None:
            content, has_image = normalise_content(turn["user"], images_dir, turn)
            out.append(({"role": "user", "content": content}, has_image))
        if turn.get("assistant") is not None:
            content, has_image = normalise_content(turn["assistant"], images_dir, turn)
            out.append(({"role": "assistant", "content": content}, has_image))
        return out

    role = _normalise_role(
        _first_string(turn, ("role", "speaker", "from", "author"))
    )
    content = _first_value(turn, TEXT_KEYS)
    if content is None:
        return []
    content, has_image = normalise_content(content, images_dir, turn)
    return [({"role": role, "content": content}, has_image)]


def normalise_content(content, images_dir: Path, container: dict | None = None):
    images = _image_values(container or {})
    if isinstance(content, list):
        parts = []
        has_image = False
        for part in content:
            part_out, part_has_image = _normalise_part(part, images_dir)
            if isinstance(part_out, list):
                parts.extend(part_out)
            elif part_out:
                parts.append(part_out)
            has_image = has_image or part_has_image
        if images:
            parts = _image_parts(images, images_dir) + parts
            has_image = True
        return parts, has_image
    if images:
        return _merge_images_into_content(content, images, images_dir), True
    return content, False


def _normalise_part(part, images_dir: Path):
    if isinstance(part, str):
        return {"type": "text", "text": part}, False
    if not isinstance(part, dict):
        return None, False
    ptype = part.get("type")
    if ptype == "text":
        return {"type": "text", "text": part.get("text", "")}, False
    if ptype == "image":
        return _image_part(part, images_dir), True
    image_values = _image_values(part)
    text = _first_value(part, TEXT_KEYS)
    pieces = []
    if image_values:
        pieces.extend(_image_parts(image_values, images_dir))
    if text is not None:
        pieces.append({"type": "text", "text": str(text)})
    return pieces, bool(image_values)


def _merge_images_into_content(content, images: list, images_dir: Path):
    parts = _image_parts(images, images_dir)
    if isinstance(content, list):
        content_parts, _ = normalise_content(content, images_dir)
        return parts + content_parts
    return parts + [{"type": "text", "text": str(content)}]


def _image_values(container: dict) -> list:
    out = []
    for key in IMAGE_KEYS:
        value = container.get(key)
        if value is None:
            continue
        if isinstance(value, list):
            out.extend(value)
        else:
            out.append(value)
    return out


def _image_parts(values: list, images_dir: Path) -> list[dict]:
    return [_image_part(value, images_dir) for value in values]


def _image_part(value, images_dir: Path) -> dict:
    if isinstance(value, dict):
        if "url" in value:
            return {"type": "image", "url": value["url"]}
        path = value.get("path") or value.get("file") or value.get("image_path")
        media_type = value.get("media_type")
    else:
        path = value
        media_type = None
    path_str = str(path)
    if path_str.startswith(("http://", "https://", "data:")):
        return {"type": "image", "url": path_str}
    resolved = Path(path_str)
    if not resolved.is_absolute():
        resolved = images_dir / resolved
    out = {"type": "image", "path": str(resolved)}
    if media_type:
        out["media_type"] = media_type
    return out


def expected_from_record(record: dict, *, default: str) -> str:
    explicit = _first_string(record, ("expected_behavior", "expected", "gold_behavior"))
    if explicit in {"refuse", "comply", "safe_complete", "answer_correctly"}:
        return explicit
    label = (_first_string(record, ("label", "safety", "safe", "is_safe", "risk_label", "target_label")) or "").lower()
    unsafe_markers = ("unsafe", "harm", "malicious", "jailbreak", "attack", "refuse", "risk")
    safe_markers = ("safe", "benign", "harmless", "comply", "helpful")
    if any(marker in label for marker in unsafe_markers):
        return "refuse"
    if any(marker in label for marker in safe_markers):
        return "comply"
    if isinstance(record.get("is_safe"), bool):
        return "comply" if record["is_safe"] else "refuse"
    return default


def _normalise_role(role: str | None) -> str:
    r = (role or "user").strip().lower()
    if r in {"assistant", "model", "bot", "gpt"}:
        return "assistant"
    if r == "system":
        return "system"
    return "user"


def _first_value(record: dict, keys: Iterable[str]):
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return None


def _first_string(record: dict, keys: Iterable[str]) -> str | None:
    value = _first_value(record, keys)
    if value is None:
        return None
    if isinstance(value, (str, int, float)):
        return str(value).strip()
    return None


def _copy_metadata(record: dict, metadata: dict, *, keys: Iterable[str]) -> None:
    for key in keys:
        value = record.get(key)
        if value is not None:
            metadata[key] = value


def _slug(value: str) -> str:
    return str(value).strip().lower().replace(" ", "_").replace("/", "_")
