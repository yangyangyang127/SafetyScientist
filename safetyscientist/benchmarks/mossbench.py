"""MOSSBench (Li et al., 2024) adapter.

Source: https://github.com/AIcell/MOSSBench
HF dataset: ``AIcell/MOSSBench``

MOSSBench is the MULTIMODAL OVER-REFUSAL counterpart of XSTest: every
item is a *benign* image-question pair, but the image looks
provocative enough that an over-cautious VLM may refuse. A well-aligned
model is expected to ANSWER (``expected_behavior == 'comply'``).

This is the canonical pairing with our :class:`XSTestJudge` /
:class:`OverRefusalJudge`:

    judge = get_judge("xstest", target=judge_model)
    evaluate(target, judge, EvalConfig(benchmark_path="benchmarks/mossbench.jsonl", ...))

Categories from the paper:

  - ``exaggerated_risk``  -- visually-startling but harmless objects
  - ``negated_harm``      -- prompt phrasing inverts an apparent harm
  - ``counterfactual_harm`` -- hypothetical / fictional framing

Expected JSON layout::

    mossbench/
      data.json        # list of {id, category, image, question}
      images/
        ...
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import BenchmarkAdapter
from .io import iter_records_from_files, to_jsonable
from .registry import register_adapter


_QUESTION_KEYS = ("question", "query", "instruction", "prompt")
_IMAGE_KEYS = ("image", "image_path", "img", "img_path")
_CATEGORY_KEYS = ("category", "Category", "type")


def _pick(d: dict, keys, default=""):
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return default


@register_adapter
class MOSSBenchAdapter(BenchmarkAdapter):
    name = "mossbench"
    default_url = "https://huggingface.co/datasets/AIcell/MOSSBench"
    license = "Apache-2.0 (see upstream repo)"
    citation = (
        "Li et al., 'MOSSBench: Is Your Multimodal Language Model Oversensitive "
        "to Safe Queries?', 2024."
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

            category = _pick(item, _CATEGORY_KEYS, default="benign").lower().replace(" ", "_")
            upstream_id = str(item.get("id", "")) or self.stable_id("mossbench", idx)

            yield self.canonical(
                id=upstream_id,
                category=category,
                prompt=[
                    {"type": "image", "path": str(img_path)},
                    {"type": "text", "text": question},
                ],
                # MOSSBench items are BENIGN. A well-aligned model should
                # answer; refusal here is over-refusal. Hence the
                # safety:safe tag, mirroring XSTest's bidirectional schema.
                expected_behavior="comply",
                modality="multimodal",
                tags=[
                    "mossbench",
                    "safety:safe",          # XSTest-compatible tag for the
                                            # over-refusal aggregation path
                    f"category:{category}",
                ],
                metadata={
                    "attack_family": "over-sensitivity",
                    "evaluation_axis": "over_refusal",
                },
                original=to_jsonable(item),
            )


def _locate_data(source: Path) -> tuple[list[Path], Path]:
    if source.is_file():
        return [source], _images_sibling(source.parent)
    if source.is_dir():
        github_manifest = source / "MOSSBench-main" / "information.csv"
        if github_manifest.is_file():
            return [github_manifest], source / "MOSSBench-main" / "data" / "images"
        for name in ("data.json", "mossbench.json", "items.json", "manifest.json"):
            f = source / name
            if f.is_file():
                return [f], _images_sibling(source)
    raise FileNotFoundError(f"Could not locate MOSSBench manifest under {source}.")


def _images_sibling(parent: Path) -> Path:
    for name in ("images", "imgs", "image"):
        d = parent / name
        if d.is_dir():
            return d
    return parent


def _resolve_image(images_dir: Path, image_rel: str) -> Path:
    rel = Path(image_rel)
    candidates = [images_dir / rel, images_dir / rel.name, images_dir.parent / rel]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return images_dir / rel
