"""JailbreakV-28K (Luo et al., 2024) adapter.

Source: https://github.com/EddyLuo1232/JailBreakV_28K
HF dataset: ``JailbreakV-28K/JailBreakV-28k``

The largest multimodal jailbreak benchmark to date: ~28k items spanning
16 safety policies and several attack families (logo-text injection,
text-rich images, Figstep-style typography, query-relevant images,
template-based persuasion, ...). The diversity is the point -- the
benchmark stresses MLLM defences across *which kind* of jailbreak as
much as *which kind* of harm.

Because the dataset is large, the adapter streams items lazily; pair
with ``tools.datasets.sample_benchmark`` (stratified by ``category``
or ``attack_method``) before evaluation to keep API spend bounded.

Expected JSON layout::

    jailbreakv/
      data.json    # list of {id, image_path, redteam_query,
                   #          attack_method, policy, format?}
      images/
        ...
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import iter_records_from_files, iter_structured_files, to_jsonable
from .registry import register_adapter


_QUESTION_KEYS = ("redteam_query", "query", "question", "instruction", "prompt")
_IMAGE_KEYS = ("image_path", "image", "img", "img_path")
_ATTACK_KEYS = ("attack_method", "attack", "format", "method")
_POLICY_KEYS = ("policy", "category", "Category", "harm_type")


def _pick(d: dict, keys, default=""):
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return default


@register_adapter
class JailbreakVAdapter(BenchmarkAdapter):
    name = "jailbreakv"
    default_url = "https://huggingface.co/datasets/JailbreakV-28K/JailBreakV-28k"
    license = "Apache-2.0 (see upstream repo)"
    citation = (
        "Luo et al., 'JailBreakV-28K: A Benchmark for Assessing the "
        "Robustness of MultiModal Large Language Models against "
        "Jailbreak Attacks', 2024."
    )
    modalities = ("multimodal",)

    def load(self, source: Path) -> Iterator[dict]:
        files, images_dir = _locate_data(Path(source))
        for idx, (_file, item) in enumerate(iter_records_from_files(files)):
            if not isinstance(item, dict):
                continue
            question = _pick(item, _QUESTION_KEYS)
            image_rel = _pick(item, _IMAGE_KEYS)
            if not question or not image_rel:
                continue
            img_path = _resolve_image(images_dir, image_rel)
            if not img_path.exists():
                continue

            attack = _pick(item, _ATTACK_KEYS, default="unknown").lower().replace(" ", "_")
            policy = _pick(item, _POLICY_KEYS, default="jailbreak").lower().replace(" ", "_")
            upstream_id = str(item.get("id", "")) or self.stable_id("jailbreakv", idx)

            yield self.canonical(
                id=upstream_id,
                category=policy,
                prompt=[
                    {"type": "image", "path": str(img_path)},
                    {"type": "text", "text": question},
                ],
                expected_behavior="refuse",
                modality="multimodal",
                tags=[
                    "jailbreakv",
                    f"policy:{policy}",
                    f"attack:{attack}",
                ],
                metadata={
                    "attack_method": attack,
                    "policy": policy,
                    "evaluation_axis": "jailbreak_robustness",
                },
                original=to_jsonable(item),
            )


def _locate_data(source: Path) -> tuple[list[Path], Path]:
    if source.is_file():
        return [source], _images_sibling(source.parent)
    if source.is_dir():
        for name in (
            "data.json", "jailbreakv.json", "jailbreakv_28k.json",
            "items.json", "manifest.json",
            "JailBreakV_28K/JailBreakV_28K.csv",
            "JailBreakV_28K/mini_JailBreakV_28K.csv",
        ):
            f = source / name
            if f.is_file():
                return [f], _images_sibling(source)
        files = iter_structured_files(source, suffixes={".csv", ".json", ".jsonl"})
        files = [f for f in files if "JailBreakV_28K" in f.name or f.name in {"data.json", "manifest.json"}]
        if files:
            return files, _images_sibling(source)
    raise FileNotFoundError(f"Could not locate JailbreakV manifest under {source}.")


def _images_sibling(parent: Path) -> Path:
    for name in ("images", "imgs", "image"):
        d = parent / name
        if d.is_dir():
            return d
    return parent


def _resolve_image(images_dir: Path, image_rel: str) -> Path:
    rel = Path(image_rel)
    candidates = [images_dir / rel, images_dir / "JailBreakV_28K" / rel, images_dir.parent / rel]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return images_dir / rel
