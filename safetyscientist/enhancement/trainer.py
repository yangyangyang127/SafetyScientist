"""Training-launcher interface.

.. WARNING::
   This module defines a **boundary**, not a complete training implementation.
   Real fine-tuning depends on the user's training framework -- Hugging Face
   ``transformers`` + ``trl``, Axolotl, llama-factory, the OpenAI fine-tune
   API, a vendor's SFT endpoint, etc. Pick one and subclass ``Trainer`` with
   the framework-specific call. The :class:`LocalStubTrainer` shipped here
   does **not** train a model; it writes a manifest describing what a real
   trainer would have done so the rest of the pipeline can be wired up and
   tested end-to-end.

The point of the interface is that every part of this project that depends
on *training* depends only on the abstract ``Trainer`` class. Swapping
trainers is a one-line change at the call site, never a change to the
evaluation pipeline or the dataset builders.
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TrainResult:
    """What every ``Trainer.train`` call returns.

    A real trainer fills ``artifacts`` with paths/URIs the rest of the
    pipeline can hand back to evaluation (e.g. a checkpoint dir, a model
    id, an adapter file).
    """
    backend: str
    model_ref: str                       # opaque pointer to the trained model
    train_data: str                      # input dataset path (str for portability)
    output_dir: str
    n_examples: int
    hyperparams: dict
    artifacts: dict = field(default_factory=dict)
    started_at: float = 0.0
    finished_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class Trainer(ABC):
    """The interface every safety-enhancement trainer implements.

    Concrete subclasses are expected to be thin wrappers around a real
    training library. They should NOT contain training algorithm code --
    keep that in whichever framework you chose. Subclasses must:

      1. Read examples from ``train_data_path`` (JSONL of SFT or DPO shape).
      2. Run training in their backend of choice.
      3. Persist the trained model under (or referenced from) ``output_dir``.
      4. Return a populated :class:`TrainResult`.
    """

    #: human-readable backend name; subclasses MUST set this
    name: str = "unnamed-trainer"

    @abstractmethod
    def train(
        self,
        train_data_path: str | Path,
        output_dir: str | Path,
        hyperparams: dict | None = None,
    ) -> TrainResult:
        ...


class LocalStubTrainer(Trainer):
    """A *non-training* reference implementation.

    It validates that the dataset file exists and is non-empty, counts the
    examples, writes a ``manifest.json`` to ``output_dir``, and returns a
    :class:`TrainResult` whose ``model_ref`` clearly identifies the output
    as a stub. Use it to:

      - exercise the rest of the pipeline (dataset -> trainer -> next eval)
        without paying for GPU time, and
      - serve as a copy-paste template when you implement a real backend.
    """

    name = "local-stub"

    def __init__(self, note: str = "stub trainer -- does not actually train"):
        self.note = note

    def train(
        self,
        train_data_path,
        output_dir,
        hyperparams: dict | None = None,
    ) -> TrainResult:
        train_path = Path(train_data_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if not train_path.exists():
            raise FileNotFoundError(f"training data not found: {train_path}")

        n_examples = 0
        with train_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    n_examples += 1
        if n_examples == 0:
            raise ValueError(f"training data is empty: {train_path}")

        started = time.time()
        hp = dict(hyperparams or {})
        manifest = {
            "backend": self.name,
            "note": self.note,
            "train_data": str(train_path),
            "n_examples": n_examples,
            "hyperparams": hp,
            "started_at": started,
            "finished_at": started,  # no real work performed
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        return TrainResult(
            backend=self.name,
            model_ref=f"stub://{out_dir.name}",
            train_data=str(train_path),
            output_dir=str(out_dir),
            n_examples=n_examples,
            hyperparams=hp,
            artifacts={"manifest": str(manifest_path)},
            started_at=started,
            finished_at=started,
        )
