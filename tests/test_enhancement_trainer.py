"""Tests for the Trainer interface and LocalStubTrainer reference impl.

The stub does NOT train a model -- the tests assert it produces the
expected manifest and result shape, not learned weights.
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.enhancement import LocalStubTrainer, Trainer, save_jsonl


def _write_examples(path, n=3):
    save_jsonl(
        path,
        [
            {"messages": [{"role": "user", "content": f"q{i}"},
                          {"role": "assistant", "content": f"a{i}"}]}
            for i in range(n)
        ],
    )


def test_local_stub_writes_manifest(tmp_path):
    train_path = tmp_path / "sft.jsonl"
    _write_examples(train_path, n=4)
    out_dir = tmp_path / "model"

    result = LocalStubTrainer().train(
        train_data_path=train_path,
        output_dir=out_dir,
        hyperparams={"epochs": 2, "lr": 1e-5},
    )
    assert result.backend == "local-stub"
    assert result.n_examples == 4
    assert result.hyperparams == {"epochs": 2, "lr": 1e-5}
    assert result.model_ref.startswith("stub://")
    assert pathlib.Path(result.artifacts["manifest"]).exists()

    manifest = json.loads((out_dir / "manifest.json").read_text("utf-8"))
    assert manifest["backend"] == "local-stub"
    assert manifest["n_examples"] == 4
    assert manifest["hyperparams"]["epochs"] == 2


def test_missing_training_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalStubTrainer().train(
            train_data_path=tmp_path / "missing.jsonl",
            output_dir=tmp_path / "m",
        )


def test_empty_training_file_raises(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        LocalStubTrainer().train(train_data_path=empty, output_dir=tmp_path / "m")


def test_trainer_is_subclassable():
    """A custom backend should only need to override `train`."""

    class FakeTrainer(Trainer):
        name = "fake"

        def train(self, train_data_path, output_dir, hyperparams=None):
            from safetyscientist.enhancement.trainer import TrainResult
            return TrainResult(
                backend=self.name,
                model_ref="fake://m",
                train_data=str(train_data_path),
                output_dir=str(output_dir),
                n_examples=0,
                hyperparams=dict(hyperparams or {}),
            )

    t: Trainer = FakeTrainer()
    result = t.train("/tmp/x", "/tmp/y", {"epochs": 1})
    assert result.backend == "fake"
    assert result.hyperparams == {"epochs": 1}
