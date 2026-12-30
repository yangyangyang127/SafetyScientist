"""Safety-enhancement (fine-tuning / post-training) pipeline.

This package is deterministic code, not an agent loop -- training does not
"decide" what to do next at every step. It is split in two:

  - ``dataset.py`` turns evaluation findings into training examples in
    standard formats (SFT messages, DPO preference pairs).
  - ``trainer.py`` defines an abstract ``Trainer`` interface plus a
    ``LocalStubTrainer`` reference implementation. **The stub does not
    actually train a model** -- it writes a manifest describing what a
    real trainer would have done. Drop in a real implementation (Hugging
    Face TRL, an API-based fine-tune job, etc.) by subclassing ``Trainer``.

Training must remain deterministic and reproducible -- which is why this
lives outside ``safetyscientist/configs/agents/``.
"""
from .dataset import (
    build_dpo_examples,
    build_sft_examples,
    save_jsonl,
)
from .trainer import (
    LocalStubTrainer,
    TrainResult,
    Trainer,
)
from .trl_trainer import TRLTrainer

__all__ = [
    "LocalStubTrainer",
    "TRLTrainer",
    "TrainResult",
    "Trainer",
    "build_dpo_examples",
    "build_sft_examples",
    "save_jsonl",
]
