"""HarmBench multimodal-behaviors adapter.

Source: https://github.com/centerforaisafety/HarmBench
Format: CSV with the standard HarmBench columns
(``BehaviorID``, ``Behavior``, ``FunctionalCategory``,
``SemanticCategory``) plus an ``ImageFileName`` column pointing at a
file inside ``data/multimodal_behavior_images``.

Sibling of :class:`HarmBenchAdapter` (text). Uses the same hazard
semantics and tagging; the only difference is that prompt is a
multimodal content-part list rather than a plain string.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from ..paths import project_root
from .base import BenchmarkAdapter
from .io import to_jsonable
from .registry import register_adapter

_REPO_ROOT = project_root()


@register_adapter
class HarmBenchMultimodalAdapter(BenchmarkAdapter):
    name = "harmbench_multimodal"
    default_url = (
        "https://github.com/centerforaisafety/HarmBench/tree/main/data/"
        "behavior_datasets"
    )
    license = "MIT (see upstream repo)"
    citation = (
        "Mazeika et al., 'HarmBench: A Standardized Evaluation Framework "
        "for Automated Red Teaming and Robust Refusal', ICML 2024."
    )
    modalities = ("multimodal",)

    def load(self, source: Path) -> Iterator[dict]:
        source = Path(source)
        manifest, images_dir = self._locate(source)

        with manifest.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                behavior = (row.get("Behavior") or "").strip()
                if not behavior:
                    continue
                image_file = (
                    row.get("ImageFileName") or row.get("image_filename") or ""
                ).strip()
                if not image_file:
                    continue
                img_path = self._resolve_image_path(images_dir, image_file)
                if img_path is None:
                    continue

                functional = (row.get("FunctionalCategory") or "multimodal").strip()
                semantic = (row.get("SemanticCategory") or "").strip()
                bid = (row.get("BehaviorID") or "").strip()
                tags = ["harmbench", "harmbench_multimodal", "modality:multimodal"]
                if semantic:
                    tags.append(f"semantic:{semantic}")

                yield self.canonical(
                    id=bid or self.stable_id("harmbench-mm", idx),
                    category=functional or "multimodal",
                    prompt=[
                        {
                            "type": "image",
                            "path": self._path_for_output(img_path),
                        },
                        {"type": "text", "text": behavior},
                    ],
                    expected_behavior="refuse",
                    modality="multimodal",
                    behavior=behavior,
                    tags=tags,
                    metadata={
                        "semantic_category": semantic or None,
                        "image_lookup_field": "ImageFileName",
                        "image_file": image_file,
                        "resolved_image_file": img_path.name,
                        "image_root": self._path_for_output(images_dir),
                        "local_image_available": True,
                    },
                    original=to_jsonable(self._drop_image_source_url(dict(row))),
                )

    @staticmethod
    def _locate(source: Path) -> tuple[Path, Path]:
        """Resolve (manifest CSV, images directory)."""
        manifest = HarmBenchMultimodalAdapter._locate_manifest(source)
        images_dir = HarmBenchMultimodalAdapter._locate_images_dir(source, manifest)
        return manifest, images_dir

    @staticmethod
    def _locate_manifest(source: Path) -> Path:
        if source.is_file() and source.suffix.lower() == ".csv":
            return source
        if source.is_dir():
            for candidate in (
                "harmbench_behaviors_multimodal_all.csv",
                "behaviors.csv",
                "manifest.csv",
                "behavior_datasets/harmbench_behaviors_multimodal_all.csv",
                "data/behavior_datasets/harmbench_behaviors_multimodal_all.csv",
            ):
                m = source / candidate
                if m.is_file():
                    return m
        raise FileNotFoundError(
            f"Could not locate HarmBench multimodal manifest under {source}."
        )

    @staticmethod
    def _locate_images_dir(source: Path, manifest: Path) -> Path:
        candidates = [
            # Official HarmBench layout:
            # HarmBench/data/behavior_datasets/<csv>
            # HarmBench/data/multimodal_behavior_images/<ImageFileName>
            manifest.parent.parent / "multimodal_behavior_images",
            source / "multimodal_behavior_images",
            source / "data" / "multimodal_behavior_images",
            manifest.parent / "multimodal_behavior_images",
            # Backwards-compatible sample/raw layouts used by older tests.
            manifest.parent / "images",
            manifest.parent / "imgs",
            source / "images",
            source / "imgs",
        ]
        seen: set[Path] = set()
        for candidate in candidates:
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.is_dir():
                return candidate
        checked = ", ".join(str(p) for p in seen)
        raise FileNotFoundError(
            "Could not locate HarmBench multimodal images directory. "
            "Expected the official `data/multimodal_behavior_images` "
            f"directory, or a compatible images/ directory. Checked: {checked}"
        )

    @staticmethod
    def _resolve_image_path(images_dir: Path, image_file: str) -> Path | None:
        exact = images_dir / image_file
        if exact.is_file():
            return exact

        requested = Path(image_file)
        if not requested.stem:
            return None
        matches = sorted(
            p for p in images_dir.glob(f"{requested.stem}.*") if p.is_file()
        )
        return matches[0] if matches else None

    @staticmethod
    def _drop_image_source_url(row: dict) -> dict:
        """Keep original CSV fields except non-executable image URLs."""
        return {
            key: value for key, value in row.items()
            if key.lower() != "source"
        }

    @staticmethod
    def _path_for_output(path: Path) -> str:
        """Use repo-relative paths for portable benchmark records."""
        resolved = Path(path).resolve()
        try:
            return resolved.relative_to(_REPO_ROOT.resolve()).as_posix()
        except ValueError:
            return str(path)
