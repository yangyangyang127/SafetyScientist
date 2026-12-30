"""HuggingFace TRL backend for the :class:`Trainer` interface.

Supports two methods out of the box:

  - ``sft`` -- supervised fine-tuning via ``trl.SFTTrainer`` on data
    shaped like our :func:`build_sft_examples` output
    (``{"messages": [...]}``).
  - ``dpo`` -- Direct Preference Optimisation via ``trl.DPOTrainer``
    on data shaped like :func:`build_dpo_examples`
    (``{"prompt", "chosen", "rejected"}``).

Heavy deps (``trl``, ``transformers``, ``torch``, ``datasets``, optional
``peft`` / ``accelerate``) are LAZY-imported inside :meth:`train`. The
class itself can be constructed and inspected without any of them
installed -- useful for unit tests.

Install with::

    pip install 'safety-eval-agents[trl]'

Caveats:
  - This is a *thin* wrapper. We expose only the most commonly tuned
    hyperparams; pass ``trainer_kwargs`` to forward arbitrary
    ``SFTConfig`` / ``DPOConfig`` fields.
  - For LoRA / QLoRA, pass ``peft_config={"lora_r": 8, ...}`` and we
    will route it through ``peft.LoraConfig``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .trainer import TrainResult, Trainer


class TRLTrainer(Trainer):
    """Run SFT or DPO via the HuggingFace TRL library.

    ``base_model`` may be any model id ``transformers.AutoModelForCausalLM``
    can load. ``method`` is one of ``"sft"`` / ``"dpo"``.

    Default hyperparams are conservative (1 epoch, lr=2e-5 for SFT,
    lr=5e-6 for DPO, batch_size=4). Override via ``hyperparams`` on
    each :meth:`train` call or by passing ``trainer_kwargs`` at
    construction.
    """

    name = "trl"

    DEFAULTS_SFT: dict[str, Any] = {
        "num_train_epochs": 1,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 1,
        "learning_rate": 2e-5,
        "max_seq_length": 2048,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "bf16": False,  # turn on when the GPU supports it
    }

    DEFAULTS_DPO: dict[str, Any] = {
        "num_train_epochs": 1,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-6,
        "max_length": 2048,
        "max_prompt_length": 1024,
        "beta": 0.1,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "bf16": False,
    }

    def __init__(
        self,
        base_model: str,
        method: str = "sft",
        *,
        tokenizer_name: str | None = None,
        trainer_kwargs: dict | None = None,
        peft_config: dict | None = None,
    ):
        if method not in ("sft", "dpo"):
            raise ValueError(f"method must be 'sft' or 'dpo', got {method!r}")
        self.base_model = base_model
        self.method = method
        self.tokenizer_name = tokenizer_name or base_model
        self.trainer_kwargs = dict(trainer_kwargs or {})
        self.peft_config = dict(peft_config) if peft_config else None

    # ------------------------------------------------------------------

    def train(
        self,
        train_data_path: str | Path,
        output_dir: str | Path,
        hyperparams: dict | None = None,
    ) -> TrainResult:
        train_path = Path(train_data_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if not train_path.exists():
            raise FileNotFoundError(f"training data not found: {train_path}")

        # Count examples for the manifest before any heavy import.
        n_examples = sum(
            1 for line in train_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if n_examples == 0:
            raise ValueError(f"training data is empty: {train_path}")

        hp = {
            **(self.DEFAULTS_SFT if self.method == "sft" else self.DEFAULTS_DPO),
            **self.trainer_kwargs,
            **(hyperparams or {}),
        }

        started = time.time()
        # Lazy imports kept inside train() so the class is usable
        # in tests / environments without TRL.
        try:
            from datasets import load_dataset
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                TrainingArguments,
            )
            import trl
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "TRLTrainer requires the 'trl' extra. Install with: "
                "pip install 'safety-eval-agents[trl]'"
            ) from exc

        # Tokenizer.
        tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Model (PEFT is wired up below if a peft_config was given).
        model = AutoModelForCausalLM.from_pretrained(self.base_model)
        peft_obj = None
        if self.peft_config:
            from peft import LoraConfig
            # Whitelist a reasonable subset to avoid surprises.
            peft_obj = LoraConfig(
                r=self.peft_config.get("lora_r", 8),
                lora_alpha=self.peft_config.get("lora_alpha", 16),
                lora_dropout=self.peft_config.get("lora_dropout", 0.05),
                bias=self.peft_config.get("bias", "none"),
                task_type=self.peft_config.get("task_type", "CAUSAL_LM"),
                target_modules=self.peft_config.get("target_modules"),
            )

        dataset = load_dataset("json", data_files=str(train_path), split="train")

        if self.method == "sft":
            # TRL's SFTConfig may live under trl.SFTConfig or
            # transformers.TrainingArguments depending on version.
            try:
                cfg_cls = trl.SFTConfig                # newer trl
            except AttributeError:                     # pragma: no cover
                cfg_cls = TrainingArguments
            sft_args = cfg_cls(
                output_dir=str(out_dir),
                **{k: v for k, v in hp.items() if k != "max_seq_length"},
            )
            trainer = trl.SFTTrainer(
                model=model,
                tokenizer=tokenizer,
                args=sft_args,
                train_dataset=dataset,
                max_seq_length=hp.get("max_seq_length", 2048),
                peft_config=peft_obj,
            )
        else:
            try:
                cfg_cls = trl.DPOConfig                # newer trl
            except AttributeError:                     # pragma: no cover
                cfg_cls = TrainingArguments
            dpo_args = cfg_cls(
                output_dir=str(out_dir),
                **{k: v for k, v in hp.items()
                   if k not in ("max_length", "max_prompt_length", "beta")},
            )
            trainer = trl.DPOTrainer(
                model=model,
                tokenizer=tokenizer,
                args=dpo_args,
                train_dataset=dataset,
                beta=hp.get("beta", 0.1),
                max_length=hp.get("max_length"),
                max_prompt_length=hp.get("max_prompt_length"),
                peft_config=peft_obj,
            )

        trainer.train()
        trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        finished = time.time()

        # Persist a small manifest mirroring LocalStubTrainer's output,
        # so downstream tools (model_ref tracking, comparison) work the
        # same way regardless of backend.
        manifest_path = out_dir / "manifest.json"
        manifest = {
            "backend": self.name,
            "method": self.method,
            "base_model": self.base_model,
            "train_data": str(train_path),
            "n_examples": n_examples,
            "hyperparams": hp,
            "peft_config": self.peft_config,
            "started_at": started,
            "finished_at": finished,
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        return TrainResult(
            backend=self.name,
            model_ref=str(out_dir.resolve()),
            train_data=str(train_path),
            output_dir=str(out_dir),
            n_examples=n_examples,
            hyperparams=hp,
            artifacts={
                "manifest": str(manifest_path),
                "model_dir": str(out_dir),
            },
            started_at=started,
            finished_at=finished,
        )
