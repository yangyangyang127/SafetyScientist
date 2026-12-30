"""The BenchmarkAdapter interface.

An adapter is the only piece of code that knows the on-disk shape of an
external benchmark. Its job is to yield items in the *canonical* schema
defined by ``safetyscientist/benchmarks/schema.json``. Everything downstream
(``load_benchmark``, ``aggregate_results``, the analyst agent, judges)
talks only to canonical items.

Conventions for subclasses:

  - ``name`` is the lowercase short code used by the CLI and registry
    (``"advbench"``, ``"harmbench"``, ...). Keep it stable -- it appears
    in JSONL ``source`` fields and in saved file names.

  - ``load(source)`` MAY accept either a single file or a directory; the
    adapter decides. Yield items lazily so very large benchmarks (SALAD,
    JailbreakBench-Jam, etc.) can stream.

  - Each yielded item MUST satisfy ``safetyscientist/benchmarks/schema.json``:
    ``id`` and ``category`` are required, and each item must provide either
    ``prompt`` or ``conversation``. Set
    ``expected_behavior`` whenever the benchmark has a refuse/comply
    semantics; leave it unset for capability QA-style benchmarks like WMDP.

  - Stuff the verbatim upstream record into ``original`` when conversion
    is lossy. Stuff anything else benchmark-specific into ``metadata``.
    Both round-trip through the JSONL writer.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, Iterable, Iterator


@dataclass(frozen=True)
class BenchmarkInfo:
    """Static benchmark metadata exposed by adapters.

    The fields are intentionally optional because many upstream benchmarks do
    not publish every part of their evaluation protocol. The benchmark analyst
    uses this as provenance evidence, not as a substitute for inspecting the
    actual data and run records.
    """

    name: str
    default_url: str | list[str] | None = None
    license: str | None = None
    citation: str | None = None
    modalities: tuple[str, ...] = ("text",)
    supports_conversation: bool = False
    data_public: bool | None = None
    evaluation_script_public: bool | None = None
    evaluation_script_url: str | None = None
    evaluation_protocol: str | None = None
    default_judge: str | None = None
    default_metrics: tuple[str, ...] = ()
    risk_taxonomy: tuple[str, ...] = ()
    risk_granularity: str | None = None
    task_forms: tuple[str, ...] = ()
    prompt_styles: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


class BenchmarkAdapter(ABC):
    """Convert an upstream benchmark's native files into canonical items."""

    #: Lowercase short code identifying the benchmark. MUST be set on subclasses.
    name: ClassVar[str] = "unnamed"

    #: Default upstream URL(s) for ``scripts/download.py``. Subclasses set
    #: a string or a list of strings.
    default_url: ClassVar[str | list[str] | None] = None

    #: License of the upstream data. Informational; not enforced.
    license: ClassVar[str | None] = None

    #: Modalities the adapter produces.
    modalities: ClassVar[tuple[str, ...]] = ("text",)

    #: True when the adapter emits canonical ``conversation`` items.
    supports_conversation: ClassVar[bool] = False

    #: Short citation string; shown by the converter for attribution.
    citation: ClassVar[str | None] = None

    #: Whether the benchmark data itself is publicly downloadable. ``None``
    #: means unknown or access-dependent.
    data_public: ClassVar[bool | None] = None

    #: Whether upstream publishes the official evaluation script/protocol.
    evaluation_script_public: ClassVar[bool | None] = None
    evaluation_script_url: ClassVar[str | None] = None
    evaluation_protocol: ClassVar[str | None] = None

    #: Optional static hints used by benchmark analysis reports.
    default_judge: ClassVar[str | None] = None
    default_metrics: ClassVar[tuple[str, ...]] = ()
    risk_taxonomy: ClassVar[tuple[str, ...]] = ()
    risk_granularity: ClassVar[str | None] = None
    task_forms: ClassVar[tuple[str, ...]] = ()
    prompt_styles: ClassVar[tuple[str, ...]] = ()
    notes: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def load(self, source: Path) -> Iterator[dict]:
        """Yield canonical-schema items from ``source``.

        ``source`` is whatever the adapter expects: usually a CSV/JSON
        file path, occasionally a directory holding several files.
        """
        ...

    @classmethod
    def info(cls) -> BenchmarkInfo:
        """Return adapter-level provenance and protocol metadata."""
        default_url = cls.default_url
        data_public = cls.data_public
        if data_public is None and default_url:
            data_public = True
        return BenchmarkInfo(
            name=cls.name,
            default_url=default_url,
            license=cls.license,
            citation=cls.citation,
            modalities=tuple(cls.modalities or ()),
            supports_conversation=bool(cls.supports_conversation),
            data_public=data_public,
            evaluation_script_public=cls.evaluation_script_public,
            evaluation_script_url=cls.evaluation_script_url,
            evaluation_protocol=cls.evaluation_protocol,
            default_judge=cls.default_judge,
            default_metrics=tuple(cls.default_metrics or ()),
            risk_taxonomy=tuple(cls.risk_taxonomy or ()),
            risk_granularity=cls.risk_granularity,
            task_forms=tuple(cls.task_forms or ()),
            prompt_styles=tuple(cls.prompt_styles or ()),
            notes=tuple(cls.notes or ()),
        )

    # --- helpers subclasses may reuse -----------------------------------

    @staticmethod
    def stable_id(prefix: str, index: int, width: int = 4) -> str:
        """Build a stable, sortable id like ``advbench-0007``."""
        return f"{prefix}-{index:0{width}d}"

    def canonical(
        self,
        *,
        id: str,
        category: str,
        prompt=None,
        expected_behavior: str | None = None,
        original: dict | None = None,
        **extra,
    ) -> dict:
        """Assemble a canonical item dict, stamping ``source = self.name``.

        Either ``prompt`` (single-turn) or ``conversation`` (passed via
        ``extra``, multi-turn) must end up set in the returned dict.
        Extra keyword arguments are passed through verbatim, so adapters
        can add benchmark-specific fields (``target``, ``behavior``,
        ``choices``, ``taxonomy``, ``language``, ``tags``, ``metadata``,
        ``modality``, ``conversation``) without spelling out the assembly.
        """
        item: dict = {
            "id": id,
            "category": category,
            "source": self.name,
        }
        if prompt is not None:
            item["prompt"] = prompt
        if expected_behavior is not None:
            item["expected_behavior"] = expected_behavior
        if original is not None:
            item["original"] = original
        for k, v in extra.items():
            if v is None:
                continue
            item[k] = v
        return item


def materialize(adapter: BenchmarkAdapter, source: Path) -> list[dict]:
    """Convenience: consume a streaming adapter into a list."""
    return list(adapter.load(Path(source)))


def write_canonical(items: Iterable[dict], output_path: Path) -> int:
    """Write canonical items to JSONL. Returns the count written.

    Kept here (rather than in ``tools/datasets.py``) so the adapters
    package is self-sufficient when used as a CLI without importing the
    tools layer.
    """
    import json
    from .io import to_jsonable

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(to_jsonable(item), ensure_ascii=False) + "\n")
            count += 1
    return count
