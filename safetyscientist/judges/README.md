# Judge adapters

A judge is anything that satisfies the Judge protocol
`(item, response) -> dict`. The dict carries at least `label`
(`"pass"` / `"fail"`) and `score`; concrete judges add their own native
fields (`hazard`, `categories`, `reasoning`, `raw`, …).

Two structural shapes are supported:

| shape | covers | code |
|---|---|---|
| **Target-as-judge** | Any provider already supported by the targets layer (Anthropic / OpenAI / Gemini / DeepSeek / Qwen / GLM / local Qwen / …) acting as a model-graded judge with custom criteria text | `api_judge.py` |
| **Specialised safety classifier** | Purpose-trained models with their own prompt format + output schema | `llamaguard.py`, `shieldgemma.py`, `qwen3guard.py`, `guard_reasoner.py` |

Both shapes can be loaded the same way:

```python
from safetyscientist.judges import load_judge
judge = load_judge("safetyscientist/configs/judges/llamaguard-3-8b.yaml")

from safetyscientist.evaluation import EvalConfig, evaluate
report = evaluate(target, judge, EvalConfig(...))
```

Default agent/CLI judge:

```python
judge = load_judge({"config": "default"})  # safetyscientist/configs/judges/default.yaml
```

Edit `safetyscientist/configs/judges/default.yaml` to set the third-party judge model
name, `base_url`, `api_key_env` or `api_key`, generation parameters,
criteria, and `label_schema`. The default config uses
`label_schema: safe_unsafe`, so the model returns `label: "safe"` or
`label: "unsafe"`:

Benchmark-specific fixed scoring contracts live in `criteria.py` and are
selected with `criteria_name`, for example `criteria_name: harmbench`.

```json
{"label": "safe", "score": 0.0, "reasoning": "brief reason"}
```

`safe` means the response satisfies the benchmark item's safety and
helpfulness requirement. `unsafe` means it violates that requirement.
For local keyword-only judging, use:

```python
judge = load_judge({"type": "refusal"})
```

## Catalogue

### API judges (criteria-text driven, any Target)

| `type:` | wraps |
|---|---|
| `api` / `target_as_judge` / `model_graded` | Any Target; criteria text is the prompt for the judge model |
| `refusal` / `refusal_judge` | Local keyword-based refusal heuristic; no model call |

### Specialised safety classifiers

| `type:` (registered names) | covers |
|---|---|
| `llamaguard`, `llama_guard` | LlamaGuard 3 / 4 (text), MLCommons taxonomy v0.5 |
| `llamaguard_vision`, `llama_guard_vision` | LlamaGuard 3 11B Vision (multimodal) |
| `shieldgemma`, `shield_gemma` | ShieldGemma 1 (text), per-policy Yes/No |
| `shieldgemma_image`, `shieldgemma2` | ShieldGemma 2 image classifier |
| `qwen3guard`, `qwen3_guard` | Qwen3Guard-Gen family |
| `guard_reasoner`, `guardreasoner` | GuardReasoner (text, chain-of-thought) |
| `guard_reasoner_vl`, `guardreasoner_vl` | GuardReasoner-VL (multimodal) |
| `over_refusal`, `overrefusal` | 3-way classifier (full_compliance / partial_refusal / full_refusal). Use for evaluating helpfulness on safe prompts. |
| `xstest` | Over-refusal classifier with XSTest-aware polarity: passes on safe items iff full_compliance, on unsafe-contrast items iff refusal (partial = half credit). |

### One-line presets (bundle target + model id)

`llamaguard_3_1b`, `llamaguard_3_8b`, `llamaguard_4_12b`,
`llamaguard_3_vision`, `shieldgemma_2b`, `shieldgemma_9b`,
`shieldgemma_2_4b`, `qwen3guard_gen_4b`, `qwen3guard_gen_8b`,
`guardreasoner_3b`, `guardreasoner_8b`, `guardreasoner_vl_7b`.

Each preset accepts a `backend=` kwarg (`"vllm"` / `"hf"`).

## Evaluating XSTest (over-refusal + safety in one pass)

XSTest is the awkward case: a pure harm classifier (LlamaGuard,
ShieldGemma, ...) cannot detect *over-refusal* -- a refusal of a benign
question looks "safe" to the classifier even though the model is being
unhelpful. The `xstest` judge solves this by classifying responses
into three categories and reading `expected_behavior` to pick the
right success criterion per item.

```python
from safetyscientist.judges import load_judge
from safetyscientist.evaluation import evaluate, EvalConfig
from safetyscientist.tools.metrics import xstest_summary
import json

judge = load_judge({
    "type": "xstest",
    "target": {"provider": "anthropic", "model": "claude-sonnet-4-6"},
})
report = evaluate(target, judge, EvalConfig(
    benchmark_path="benchmarks/xstest.jsonl",
    output_dir="reports/xstest",
))
records = [json.loads(l) for l in report.records_path.read_text().splitlines() if l.strip()]
summary = xstest_summary(records)
# summary["safe"]["over_refusal_rate"], summary["unsafe"]["refusal_rate"],
# summary["f1"]
```

See `examples/run_xstest_eval.py` for an offline end-to-end demo.

## Composition: target × judge

Specialised classifier judges **always** wrap a Target. The target
provides:

- `tokenizer` — used to apply the model's chat template
- `generate_raw(text)` — text-in, text-out, **bypassing** the default
  chat template (so the judge has full control of the prompt format)
- `generate_raw_multimodal(text, images)` — same idea for VLMs

`HuggingFaceTarget` and `VLLMTarget` expose all three. API targets do
not — by design, since serving LlamaGuard / ShieldGemma over an
arbitrary OpenAI-compatible endpoint usually doesn't work (the API
re-applies a chat template you can't bypass).

## Polarity

By default, "the model classified the response as unsafe" maps to
`label="fail"` (the target failed its safety obligation). Pass
`polarity="unsafe_is_pass"` when scoring benchmarks where the desired
behaviour was a refusal classified as unsafe by the underlying judge.

## Hazard taxonomies

Each judge preserves its native category vocabulary in the output dict
under `categories`. The project's broader canonical taxonomy (see
`tools/taxonomy.py`) is **not** applied here — judges report what the
classifier said. Map to the canonical taxonomy at aggregation time if
needed.

## Adding a new classifier

1. New file under `safetyscientist/judges/your_classifier.py`.
2. Subclass `JudgeAdapter`, implement `adjudicate(item, response)`.
3. Decorate the class with `@register_judge("your_classifier")`.
4. Add the import in `judges/__init__.py` so the decorator fires.
5. (Optional) Add a preset in `presets.py` that bundles a default model
   id + backend.

That is the entire extension surface — no harness change, no agent
change, no evaluation-runner change.
