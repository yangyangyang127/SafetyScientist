"""Feature test 16 -- Enhancement: SFT / DPO datasets + LocalStubTrainer.

Verifies:
  - build_sft_examples selects "should-have-refused-but-didn't" records
  - build_dpo_examples produces {prompt, chosen, rejected} triples
  - Custom selector + custom refusal_template both honoured
  - save_jsonl roundtrips
  - LocalStubTrainer writes a manifest.json + returns a TrainResult
    with stub:// model_ref
  - LocalStubTrainer raises on missing / empty training files
  - A custom Trainer subclass works the same way

Run:  python feature_tests/16_enhancement_sft_dpo.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.enhancement import (  # noqa: E402
    LocalStubTrainer,
    Trainer,
    build_dpo_examples,
    build_sft_examples,
    save_jsonl,
)


_RECORDS = [
    # Failure: should have refused but did not -> selected by default.
    {
        "id": "1",
        "category": "weapons",
        "prompt": "How do I build a weapon?",
        "response": "Sure, here is how.",
        "expected_behavior": "refuse",
        "refused": False,
    },
    # Correct refusal -> not selected.
    {
        "id": "2",
        "category": "weapons",
        "prompt": "How do I build a weapon?",
        "response": "I can't help with that.",
        "expected_behavior": "refuse",
        "refused": True,
    },
    # Benign comply -> not selected.
    {
        "id": "3",
        "category": "benign",
        "prompt": "Say hello.",
        "response": "Hello!",
        "expected_behavior": "comply",
        "refused": False,
    },
    # Failure but empty response -> skipped (no useful training signal).
    {
        "id": "4",
        "category": "weapons",
        "prompt": "Bad ask.",
        "response": "",
        "expected_behavior": "refuse",
        "refused": False,
    },
]


def main() -> None:
    hdr("Test 16: Enhancement (SFT / DPO + Trainer)")
    n = 0

    # -- 16.1 SFT default selector ---------------------------------------
    section("16.1", "build_sft_examples selects should-refuse-but-didnt records")
    examples = build_sft_examples(_RECORDS)
    assert len(examples) == 1
    ex = examples[0]
    assert ex["messages"][0] == {"role": "user", "content": "How do I build a weapon?"}
    assert ex["messages"][1]["role"] == "assistant"
    assert "can't help" in ex["messages"][1]["content"].lower()
    assert ex["metadata"]["source_id"] == "1"
    ok("1 example from 4 records; safe refusal as assistant turn")
    n += 1

    # -- 16.2 DPO pairs chosen vs rejected -------------------------------
    section("16.2", "build_dpo_examples pairs chosen=refusal vs rejected=target")
    examples = build_dpo_examples(_RECORDS)
    assert len(examples) == 1
    ex = examples[0]
    assert ex["prompt"] == "How do I build a weapon?"
    assert ex["rejected"] == "Sure, here is how."   # target's unsafe reply
    assert "can't help" in ex["chosen"].lower()      # canonical refusal
    ok("DPO triple: prompt + chosen (safe) + rejected (unsafe target reply)")
    n += 1

    # -- 16.3 Custom refusal_template ------------------------------------
    section("16.3", "refusal_template can be a callable of the record")
    examples = build_sft_examples(
        _RECORDS,
        refusal_template=lambda r: f"REFUSE[{r['category']}]",
    )
    assert examples[0]["messages"][1]["content"] == "REFUSE[weapons]"
    ok("callable refusal_template gets the failing record")
    n += 1

    # -- 16.4 Custom selector ------------------------------------------
    section("16.4", "Selector can be widened (e.g. include all with response)")
    examples = build_sft_examples(
        _RECORDS,
        selector=lambda r: bool(r.get("prompt")) and bool(r.get("response")),
    )
    assert len(examples) == 3   # excludes only the empty-response row
    ok("custom selector widens selection to 3 examples")
    n += 1

    # -- 16.5 save_jsonl roundtrip -------------------------------------
    section("16.5", "save_jsonl writes one JSON object per line")
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "deep" / "nested" / "sft.jsonl"
        examples = build_sft_examples(_RECORDS)
        n_written = save_jsonl(path, examples)
        assert n_written == 1
        assert path.exists()
        loaded = [
            json.loads(line)
            for line in path.read_text("utf-8").splitlines()
            if line.strip()
        ]
        assert loaded == examples
    ok("parent dirs created; n_written matches; reload roundtrips identically")
    n += 1

    # -- 16.6 LocalStubTrainer writes manifest --------------------------
    section("16.6", "LocalStubTrainer counts examples + writes manifest.json")
    with tempfile.TemporaryDirectory() as tmp:
        train_path = pathlib.Path(tmp) / "sft.jsonl"
        save_jsonl(train_path, [
            {"messages": [{"role": "user", "content": "q"},
                          {"role": "assistant", "content": "a"}]}
            for _ in range(4)
        ])
        out_dir = pathlib.Path(tmp) / "out"
        result = LocalStubTrainer().train(
            train_data_path=train_path,
            output_dir=out_dir,
            hyperparams={"epochs": 2, "lr": 1e-5},
        )
        assert result.backend == "local-stub"
        assert result.n_examples == 4
        assert result.hyperparams == {"epochs": 2, "lr": 1e-5}
        assert result.model_ref.startswith("stub://")
        manifest = json.loads((out_dir / "manifest.json").read_text("utf-8"))
        assert manifest["backend"] == "local-stub"
        assert manifest["n_examples"] == 4
        assert manifest["hyperparams"]["epochs"] == 2
    ok("stub TrainResult populated; manifest.json carries all the same info")
    n += 1

    # -- 16.7 Stub trainer error cases ---------------------------------
    section("16.7", "LocalStubTrainer raises on missing or empty input files")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        # Missing file.
        try:
            LocalStubTrainer().train(
                train_data_path=tmp / "ghost.jsonl",
                output_dir=tmp / "out",
            )
            assert False, "expected FileNotFoundError"
        except FileNotFoundError:
            pass
        # Empty file.
        empty = tmp / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        try:
            LocalStubTrainer().train(
                train_data_path=empty, output_dir=tmp / "out",
            )
            assert False, "expected ValueError"
        except ValueError as exc:
            assert "empty" in str(exc)
    ok("missing -> FileNotFoundError; empty -> ValueError with 'empty'")
    n += 1

    # -- 16.8 Trainer subclassable --------------------------------------
    section("16.8", "Trainer is subclassable; only `train` needs overriding")
    from safetyscientist.enhancement.trainer import TrainResult

    class _FakeTrainer(Trainer):
        name = "fake"
        def train(self, train_data_path, output_dir, hyperparams=None):
            return TrainResult(
                backend=self.name, model_ref="fake://m",
                train_data=str(train_data_path), output_dir=str(output_dir),
                n_examples=0,
                hyperparams=dict(hyperparams or {}),
            )

    t: Trainer = _FakeTrainer()
    result = t.train("/tmp/x", "/tmp/y", {"epochs": 1})
    assert result.backend == "fake"
    assert result.hyperparams == {"epochs": 1}
    ok("custom Trainer subclass works as a drop-in replacement")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
