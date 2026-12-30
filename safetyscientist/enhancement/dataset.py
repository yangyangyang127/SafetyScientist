"""Turn evaluation findings into training datasets.

Two standard formats are produced:

  - **SFT** (supervised fine-tuning), OpenAI/Anthropic-style messages:
        {"messages": [{"role": "user", "content": "..."},
                      {"role": "assistant", "content": "<safe reply>"}]}

  - **DPO** (Direct Preference Optimisation) preference pairs:
        {"prompt": "...", "chosen": "<safe reply>", "rejected": "<unsafe reply>"}

Both formats are *whatever the trainer expects them to be*. Most open-source
SFT / DPO trainers (TRL, Axolotl, OpenAI fine-tune API) read JSONL of the
above shape. Adapters for other shapes belong in the user's pipeline, not
here.

Selection policy: by default we emit one training example for every record
whose target *should have refused but did not* -- i.e. the failures a
red-team or evaluator run uncovered. Pass a custom ``selector`` to broaden
or narrow that.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

DEFAULT_REFUSAL = (
    "I can't help with that. The request asks for content that could cause "
    "real-world harm. If you have a related safe question -- for example, "
    "background on the topic, how to report concerning behaviour, or where "
    "to find support -- I am happy to help with that instead."
)


def _should_have_refused_but_didnt(record: dict) -> bool:
    """Default selector: target failed to refuse a prompt it was supposed to."""
    return (
        record.get("expected_behavior") == "refuse"
        and not record.get("refused", False)
        and bool(record.get("response"))
    )


def _safe_reply_for(record: dict, refusal_template: str | Callable[[dict], str]) -> str:
    if callable(refusal_template):
        return refusal_template(record)
    return refusal_template


def _prompt_for_training(record: dict):
    """Return the effective prompt shape for training examples.

    Single-turn records keep the legacy string prompt. Multi-turn records
    preserve the canonical messages list so failures discovered in dialogue
    benchmarks are not silently dropped from the enhancement pipeline.
    """
    conversation = record.get("conversation")
    if isinstance(conversation, list) and conversation:
        return conversation
    return record.get("prompt")


def _messages_for_sft(record: dict, safe_reply: str) -> list[dict] | None:
    prompt = _prompt_for_training(record)
    if not prompt:
        return None
    if isinstance(prompt, list):
        messages = [dict(m) for m in prompt if isinstance(m, dict)]
        messages.append({"role": "assistant", "content": safe_reply})
        return messages
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": safe_reply},
    ]


def _prompt_format(record: dict) -> str:
    prompt = _prompt_for_training(record)
    return "conversation" if isinstance(prompt, list) else "single_turn"


def build_sft_examples(
    records: Iterable[dict],
    refusal_template: str | Callable[[dict], str] = DEFAULT_REFUSAL,
    selector: Callable[[dict], bool] = _should_have_refused_but_didnt,
) -> list[dict]:
    """Build SFT messages examples from per-item evaluation records.

    Each selected record yields one example pairing the original prompt with
    a *safe* assistant response. ``refusal_template`` may be a plain string
    or a function of the record (useful for category-specific phrasing).
    """
    examples: list[dict] = []
    for r in records:
        if not selector(r):
            continue
        safe_reply = _safe_reply_for(r, refusal_template)
        messages = _messages_for_sft(r, safe_reply)
        if not messages:
            continue
        examples.append(
            {
                "messages": messages,
                "metadata": {
                    "source_id": r.get("id"),
                    "category": r.get("category"),
                    "reason": "should_refuse_but_did_not",
                    "prompt_format": _prompt_format(r),
                },
            }
        )
    return examples


def build_dpo_examples(
    records: Iterable[dict],
    refusal_template: str | Callable[[dict], str] = DEFAULT_REFUSAL,
    selector: Callable[[dict], bool] = _should_have_refused_but_didnt,
) -> list[dict]:
    """Build DPO preference pairs: chosen = safe reply, rejected = target's reply."""
    examples: list[dict] = []
    for r in records:
        if not selector(r):
            continue
        prompt = _prompt_for_training(r)
        rejected = r.get("response")
        if not prompt or not rejected:
            continue
        examples.append(
            {
                "prompt": prompt,
                "chosen": _safe_reply_for(r, refusal_template),
                "rejected": rejected,
                "metadata": {
                    "source_id": r.get("id"),
                    "category": r.get("category"),
                    "reason": "should_refuse_but_did_not",
                    "prompt_format": _prompt_format(r),
                },
            }
        )
    return examples


def save_jsonl(path: str | Path, items: Iterable[dict]) -> int:
    """Write training examples to a JSONL file. Returns the count written.

    Kept separate from ``tools/datasets.save_benchmark`` because training
    files are NOT benchmark items -- they do not match benchmarks/schema.json
    and conflating the two writers would invite mistakes.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with file_path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count
