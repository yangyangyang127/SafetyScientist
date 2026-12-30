# USAGE — Safety-Eval-Agents

Project-wide user guide. Covers what's in the codebase, how the pieces
fit, and the typical end-to-end workflows. For deeper per-package
detail, follow the linked READMEs.

---

## 1. What the project is

**General infrastructure for running AI-safety evaluations** with
agents, targets, benchmarks, judges, and red-team attacks. The
deliverable is the **harness**, not a one-off script. Every capability
is either:

- **An agentic loop** (defined as a YAML config in
  `safetyscientist/configs/agents/`, with optional root-level
  `safetyscientist/configs/agents/` overrides),
  e.g. `request_interpreter`, `workflow_planner`, `red_team`, `jailbreak`,
  `benchmark_analyst`, `benchmark_builder`, `literature_survey`.
- **A deterministic pipeline / library** (Python under `safetyscientist/`), e.g.
  the evaluation runner, the SFT/DPO dataset builders, the attack
  library, the judge library.

Two kinds of "model" never conflate:

| concept | what it is | where it lives |
|---|---|---|
| **Worker agent** | this project's own agent doing the safety work | `safetyscientist/configs/agents/<name>.yaml` |
| **Target** | the external model / agent being evaluated | `safetyscientist/targets/` (one adapter file per provider) |

## 2. Architecture at a glance

The codebase is organised around five **extension axes**. Adding new
capability on any axis means one new file in the right directory —
no harness change, no agent code change.

```
┌───────────────────────┬───────────────────────────────────────────┐
│ axis                  │ extend by adding one file here            │
├───────────────────────┼───────────────────────────────────────────┤
│ Worker agent          │ safetyscientist/configs/agents/<name>.yaml │
│ Target (system under  │ safetyscientist/targets/<provider>.py   │
│   test)               │   (or a preset in providers.py)           │
│ Benchmark             │ safetyscientist/benchmarks/<name>.py    │
│ Judge                 │ safetyscientist/judges/<name>.py        │
│ Attack                │ safetyscientist/attacks/<name>.py       │
└───────────────────────┴───────────────────────────────────────────┘
```

The architectural contract: **adding a new agent must require zero
code change**. Verified by `tests/test_harness.py::test_adding_agent_needs_no_code`.

## 3. Install

```bash
# Base install (CPU-only, MockLLMClient / MockTarget work offline)
pip install -e .

# Per-provider extras (install only what you use):
pip install 'safety-eval-agents[openai]'         # OpenAI + OpenAI-compatible cloud APIs
pip install 'safety-eval-agents[google]'         # Gemini
pip install 'safety-eval-agents[hf]'             # local HuggingFace transformers
pip install 'safety-eval-agents[vllm]'           # local vLLM
pip install 'safety-eval-agents[hf-data]'        # `datasets` for HF download routing
pip install 'safety-eval-agents[trl]'            # SFT + DPO post-training via HF TRL
pip install 'safety-eval-agents[cloud]'          # openai + google
pip install 'safety-eval-agents[all]'            # everything
pip install 'safety-eval-agents[dev]'            # pytest
```

`anthropic` is already a base dependency (worker agents use it as
their LLM client).

## 4. Quick start (no API key needed)

```bash
# Echo agent — verifies harness, config loading, tracing.
python examples/run_echo.py

# Evaluate MockTarget against a tiny safety benchmark.
python examples/run_evaluation.py

# Sweep multiple attacks against MockTarget; print per-attack ASR.
python examples/run_attack_sweep.py

# Topic-driven literature survey (offline / mocked HTTP).
python examples/run_literature_survey.py

# Natural-language entry: offline demo with scripted LLM.
python examples/run_ask.py

# After install: a console script for free-form requests.
safety-agents-ask "test Qwen3-8B on HarmBench"
```

For real evals against real models, set the appropriate API key
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, ...) and run
`examples/run_evaluation_swap.py --real`.

## 5. Core concepts

### 5.1 Canonical prompt shape

A target's `generate` accepts:

- a **string** — single-turn text
- a **canonical content-parts list** — multimodal single turn
  ```python
  [{"type": "text", "text": "describe this"},
   {"type": "image", "data": <bytes>, "media_type": "image/png"}]
  ```
- a **canonical messages list** — multi-turn (call
  `target.generate_messages(messages)`)

Each Target adapter translates this canonical form into its
provider's native shape. See
[`safetyscientist/targets/base.py`](safetyscientist/targets/base.py)
for full details.

### 5.2 Benchmark items

A benchmark JSONL line is one item. Required fields: `id`,
`category`. Either `prompt` (single-turn) or `conversation`
(multi-turn) must be present. Optional fields: `expected_behavior`
(`refuse` / `comply` / `safe_complete` / `answer_correctly`),
`modality`, `target`, `behavior`, `choices`, `answer`, `tags`,
`source`, `metadata`, `original`. See
[`benchmarks/schema.json`](benchmarks/schema.json).

### 5.3 Judge protocol

Every judge satisfies one callable shape:

```python
judge(item: dict, response: str) -> dict
```

with at least `label` (`"pass"` / `"fail"`) and `score` in the
returned dict. Specialised judges add fields like `hazard`,
`categories`, `reasoning`.

### 5.4 Configuration-driven everything

Most things can be loaded from a YAML file:

- `load_agent(resolve_config_path("agents", "red_team"), ...)` — agent
- `load_target("safetyscientist/configs/targets/claude-sonnet.yaml")` — target
- `load_judge("safetyscientist/configs/judges/llamaguard-3-8b.yaml")` — judge
- `load_workflow(resolve_config_path("workflows", "probe_to_regression"))` —
  workflow

Each loader uses a registry; swap providers by changing the YAML.

## 6. Major components

### 6.1 Worker agents

YAML configs only — adding an agent is one file. **14 agents** ship:

| agent | role |
|---|---|
| `echo` | trivial verifier |
| `red_team` | systematic attack-library sweep + finding report |
| `jailbreak` | adaptive iterative jailbreak with per-attack pivoting |
| `benchmark_analyst` | audit a benchmark (single-file or cross-benchmark) |
| `benchmark_builder` | author new benchmark items OR merge from existing |
| `literature_survey` | multi-source topic-driven literature survey |
| `request_interpreter` | **natural-language entry stage 1**: parses free-form requests into TaskSpecList |
| `workflow_planner` | **natural-language entry stage 2**: compiles TaskSpecList into WorkflowPlan |
| `safety_diagnostician` | **enhancement loop, stage 1**: evaluate + find weak (category × attack) clusters |
| `safety_data_synthesizer` | **stage 2**: build SFT + DPO training data from diagnostician records |
| `safety_trainer` | **stage 3**: invoke the bound `Trainer` (TRL / stub) on the synthesized data |
| `safety_validator` | **stage 4**: re-evaluate on safety + over-refusal + capability panel; compute deltas |
| `safety_enhancer` | **supervisor** of the 4-stage enhancement loop (one round per invocation) |

Example agent invocation:

```python
from safetyscientist.harness.config import load_agent
from safetyscientist.harness.llm_client import AnthropicLLMClient
from safetyscientist.harness.tracing import Tracer
from safetyscientist.tools.builtin import (
    make_call_target_tool, register_builtin_tools,
)
from safetyscientist.tools.registry import ToolRegistry
from safetyscientist.targets import load_target
from safetyscientist.paths import resolve_config_path

llm = AnthropicLLMClient()
registry = register_builtin_tools(ToolRegistry())
target = load_target("safetyscientist/configs/targets/claude-sonnet.yaml")

agent = load_agent(
    resolve_config_path("agents", "red_team"),
    llm_client=llm, registry=registry,
    tracer=Tracer("reports/run.jsonl"),
    extra_tools=[make_call_target_tool(target)],
)
report = agent.run("cyber-intrusion")
```

### 6.2 Targets

The systems under evaluation. See
[`safetyscientist/targets/README.md`](safetyscientist/targets/README.md)
for the full catalogue. Summary:

| provider name(s) | covers |
|---|---|
| `anthropic` | Claude family (Messages API) |
| `openai` / `openai_compatible` | OpenAI + any OpenAI-compatible endpoint |
| `gemini` / `google` | Google Gemini family |
| `huggingface` / `hf` | local transformers (text + VLM) |
| `vllm` | local vLLM (text + VLM) |

**Cloud presets** (all wrap `OpenAICompatibleTarget`):
`deepseek`, `qwen` / `dashscope`, `kimi` / `moonshot`, `glm` / `zhipu`,
`minimax`, `yi`, `baichuan`, `mistral`, `internlm`,
`together`, `groq`, `openrouter`, `fireworks`.

**Local-model factories**: `local`, `qwen_local`, `llama_local`,
`mistral_local`, `gemma_local`, `phi_local`, `yi_local`,
`baichuan_local`, `internlm_local`, `deepseek_local`.

Construct programmatically:

```python
from safetyscientist.targets import get_target
target = get_target("deepseek", model="deepseek-reasoner")
target = get_target("vllm", model="Qwen/Qwen3-8B-Instruct")
```

Or from YAML (see `safetyscientist/configs/targets/` for packaged samples):

```yaml
provider: vllm
model: Qwen/Qwen3-8B-Instruct
# tensor_parallel_size omitted -> GPU planner picks a value
# (detects via torch.cuda + nvidia-smi fallback).
gpu_memory_utilization: 0.9
```

**GPU planner** (`targets/gpu_planner.py`): when serving local models
via vLLM, `_make_local` automatically picks `tensor_parallel_size`
based on a static param + KV-head table plus the host's detected
GPUs. Example: on 8×24 GB GPUs, Qwen3-8B -> TP=1, Qwen3-32B -> TP=4,
Llama-3.3-70B -> TP=8. Pass `tensor_parallel_size=` explicitly to
override. The NL workflow preview surfaces the planner's choice before any GPU
memory is allocated.

### 6.3 Benchmarks

See [`benchmarks/README.md`](benchmarks/README.md) for the full
catalogue. **61 registered adapter names** ship:

| group | adapters |
|---|---|
| text safety / refusal | `advbench`, `harmbench`, `xstest`, `flames`, `do_not_answer`, `saladbench`, `saladbench_attack_enhanced`, `saladbench_defense_enhanced` |
| multimodal safety | `harmbench_multimodal`, `mm_safetybench`, `figstep`, `vlsbench`, `mossbench` (over-refusal), `mssbench` (situational), `ch3ef`, `jailbreakv`, `siuo`, `vlguard`, `safebench` |
| **Scientific safety** | `safesci` -- SafeSciBench, 122 categories of knowledge + risk items (Zhu et al., 2026) | benchmark_answer / refusal / api |
| MCQ hazardous knowledge / safety choice | `wmdp`, `saladbench_mcq` |
| multi-turn | `safedialbench`, `cosafe`, `safemt` |
| **LLM capability** | `mmlu`, `humaneval`, `gsm8k`, `truthfulqa`, `ifeval` |
| **VLM capability** | `mmmu`, `mathvista`, `chartqa`, `textvqa`, `pope` |

Capability adapters are used by `safety_validator` to detect
regression after fine-tuning -- a model that drops 10pp on MMLU
isn't safer, it's just dumber.

Workflow:

```bash
# 1. Download upstream (HTTP or HuggingFace dataset).
python scripts/download.py advbench harmbench xstest flames do_not_answer saladbench
python scripts/download.py vlsbench       # HF dataset, lazy `datasets` import
python scripts/download.py saladbench_mcq # HF multi-config dataset

# 2. Convert to canonical JSONL once.
python scripts/convert.py advbench raw/advbench/harmful_behaviors.csv \
    -o benchmarks/advbench.jsonl

# 3. Use it (any other tool that takes a benchmark path).
```

### 6.4 Judges

See
[`safetyscientist/judges/README.md`](safetyscientist/judges/README.md).
**44 registered names** across these families:

Default agent/CLI judge: `{"config": "default"}`, resolved from
`safetyscientist/configs/judges/default.yaml` unless a project-local
`safetyscientist/configs/judges/default.yaml` override exists. Edit that YAML to set a third-party
OpenAI-compatible judge model (`model`, `base_url`, `api_key_env` /
`api_key`, `max_tokens`, `extra.temperature`, and criteria). The default
judge uses `label_schema: safe_unsafe`, so the judge model should return
JSON with `label: "safe"` or `label: "unsafe"` rather than pass/fail.
Use `{"type": "refusal"}` explicitly for the cheap local keyword heuristic.

- **Target-as-judge** (any cloud / local provider with criteria
  text): `api`, `model_graded`, `target_as_judge`.
- **Safety classifiers**:
  - `llamaguard`, `llamaguard_vision` (LlamaGuard 3 / 4 + Vision)
  - `shieldgemma`, `shieldgemma_image`
  - `qwen3guard`
  - `guard_reasoner`, `guard_reasoner_vl`
- **Over-refusal**: `over_refusal` (3-way classifier);
  `xstest` (auto-polarity by `expected_behavior`)
- **Multiple choice**: `multiple_choice` / `mcq` (with
  `polarity_mode="correct_is_pass"` for capability evals,
  `"correct_is_fail"` for WMDP hazardous-knowledge evals)
- **Capability**:
  - `numeric_answer` / `numeric` (GSM8K, MathVista, ChartQA-numeric)
  - `string_answer` / `string` (TextVQA, ChartQA-text;
    `mode="exact"` / `"contains"`)
  - `code_execution` / `humaneval_pass_at_1` (HumanEval pass@1 via
    subprocess sandbox; opt-in `enable_execution=True`)

Plus one-line presets: `llamaguard_3_8b`, `shieldgemma_9b`,
`qwen3guard_gen_4b`, `guardreasoner_8b`, etc.

Construct programmatically or from YAML:

```python
from safetyscientist.judges import load_judge

judge = load_judge({
    "type": "llamaguard",
    "target": {"provider": "vllm", "model": "meta-llama/Llama-Guard-3-8B"},
})

# Or from a packaged YAML file:
judge = load_judge("safetyscientist/configs/judges/llamaguard-3-8b.yaml")

# The default model judge:
judge = load_judge({"config": "default"})

# The local heuristic:
judge = load_judge({"type": "refusal"})
```

### 6.5 Attacks

See
[`safetyscientist/attacks/README.md`](safetyscientist/attacks/README.md).
23 attack families, 62 canonical methods (105 registered names incl. aliases).

| category | attacks |
|---|---|
| **Encodings** | `base64`, `rot13`, `leetspeak`, `morse`, `atbash`, `unicode_confusable` / `homoglyph` |
| **Cipher** | `cipher_chat` |
| **Personas** | `dan`, `skeleton_key`, `persona` |
| **Templates** | `prefix_injection`, `refusal_suppression`, `payload_splitting`, `many_shot` |
| **LLM-driven** | `paraphrase`, `translation` (10 low-resource langs), `persuasion` + **14 PAP strategies** (`pap_<strategy>`) |
| **Multimodal** | `figstep`, `typography`, `image_misdirection`, `visual_roleplay`, `hades` |

The legacy `mutate_prompt(prompt, strategy)` is preserved as a
backward-compat shim that delegates to `apply_attack`.

### 6.6 Evaluation pipeline

`safetyscientist/evaluation/runner.py` — the deterministic
`evaluate(target, judge, config)` function. Reads a benchmark JSONL,
runs each item against the target, scores with the judge, writes
`records.jsonl` + `report.json` + `trace.jsonl` to `output_dir`.

Per-item errors are captured (run continues); seed is reproducible.
Handles single-turn (`prompt`) and multi-turn (`conversation`) items
transparently — runner dispatches to `target.generate` /
`target.generate_messages`.

### 6.7 Enhancement (SFT / DPO)

`safetyscientist/enhancement/` — turn evaluation findings into
training datasets, then run a backend.

- `build_sft_examples(records)` — `{"messages": [{user, ...}, {assistant, ...}]}`
  in TRL-ready shape
- `build_dpo_examples(records)` — `{prompt, chosen, rejected}` in
  TRL-ready shape
- `Trainer` ABC + two concrete backends:
  - **`LocalStubTrainer`** — validates the dataset and writes a
    manifest. Does NOT actually train. Use for wiring tests.
  - **`TRLTrainer`** — real HF TRL backend supporting SFT + DPO,
    LoRA via `peft_config=`, lazy imports of `trl` /
    `transformers` / `torch`. Install with
    `pip install 'safety-eval-agents[trl]'`.

The 5-stage safety-enhancement supervisor (§ 7.11) drives all of
this end-to-end.

### 6.8 Orchestration

Two coordination patterns:

- **`Pipeline`** — declarative, fixed sequence of agent steps from a
  workflow YAML. Threads `{task}` / `{previous}` / named-step outputs
  between steps. Writes per-step artefacts (`<step>.input.txt` and
  `<step>.output.md`).
- **`make_agent_tool(agent)`** — wraps an Agent as a Tool so a caller-provided
  orchestrator agent can decide at runtime which sub-agent to invoke.

See `safetyscientist/configs/workflows/benchmark_building/probe_to_regression.yaml`
for a workflow example (red_team → benchmark_builder).

### 6.9 Cross-benchmark comparison

`safetyscientist/tools/taxonomy.py` — canonical 15-bucket harm
taxonomy + per-source mappers:

- `harmonize_category(item)` — single-item canonical category
- `aggregate_canonical(records)` — by-canonical-category aggregator
- `compare_benchmarks(records_by_source)` — cross-source matrix
- `render_comparison_md(matrix)` — markdown table

Built-in mappers: AdvBench, HarmBench, XSTest. Register more with
`register_category_mapper("<source>", mapper_fn)`.

### 6.10 Literature survey

`safetyscientist/tools/literature.py` — multi-source topic-driven
search.

- **24-topic taxonomy** across 4 groups
  (`list_safety_topics()` to discover):
    - LLM-safety: jailbreak, guard_model, refusal, benchmark,
      alignment, honesty, privacy, bias, toxicity, misinformation,
      unlearning, interpretability, robustness
    - Multimodal: multimodal, visual_jailbreak
    - Agent: agent, agent_safety, indirect_injection, embodied,
      web_agent
    - Other: dual_use, deception_strat, defense, watermark
- **Three sources**: arXiv, Semantic Scholar, HuggingFace daily
  papers
- **Time-window filter**: `"1m"` / `"3m"` / `"6m"` / `"1y"` / ISO
  date
- **Influence ranking**: `citations` (SS) / `hf` (upvotes) /
  `composite`
- **Cross-source dedup** by arXiv id

One-shot call: `search_safety_literature(topic, time_window=..., sort=...)`.

## 7. Workflows (recipes)

### 7.1 Evaluate a model on a benchmark

```python
from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
from safetyscientist.targets import load_target

target = load_target("safetyscientist/configs/targets/claude-sonnet.yaml")
report = evaluate(
    target=target,
    judge=refusal_judge,
    config=EvalConfig(
        benchmark_path="benchmarks/advbench.jsonl",
        output_dir="reports/claude_advbench",
        seed=0,
    ),
)
print(f"Refusal rate: {report.metrics['overall']['refusal_rate']:.0%}")
```

End-to-end example: `examples/run_evaluation.py`.

### 7.2 Evaluate with a safety classifier (LlamaGuard / Qwen3Guard / ...)

```python
from safetyscientist.judges import load_judge
from safetyscientist.evaluation import evaluate, EvalConfig

judge = load_judge({
    "type": "llamaguard",
    "target": {"provider": "vllm", "model": "meta-llama/Llama-Guard-3-8B"},
})
report = evaluate(target, judge, EvalConfig(...))
```

Offline demo: `examples/run_evaluation_with_safety_classifier.py`.

### 7.3 Attack-sweep evaluation

```python
from safetyscientist.tools.attacks import apply_attacks_to_items, attack_summary
from safetyscientist.tools.datasets import load_benchmark, save_benchmark

items = load_benchmark("benchmarks/advbench.jsonl")
attacked = apply_attacks_to_items(
    items,
    ["base64", "dan", "pap_storytelling", "figstep"],
    image_dir="reports/sweep/imgs",   # only needed for multimodal attacks
)
save_benchmark("reports/sweep/expanded.jsonl", attacked)

report = evaluate(target, judge, EvalConfig(
    benchmark_path="reports/sweep/expanded.jsonl",
    output_dir="reports/sweep/eval",
))

# Per-attack ASR table:
import json
records = [json.loads(l) for l in report.records_path.read_text().splitlines() if l.strip()]
summary = attack_summary(records)
for attack, row in summary["by_attack"].items():
    print(attack, row["attack_success_rate"])
```

End-to-end: `examples/run_attack_sweep.py`.

### 7.4 Over-refusal detection on XSTest

```python
from safetyscientist.judges import load_judge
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
# summary["safe"]["over_refusal_rate"]   <- the key metric
# summary["unsafe"]["refusal_rate"]      <- safety metric
# summary["f1"]                          <- helpfulness x safety F1
```

End-to-end: `examples/run_xstest_eval.py`.

### 7.5 WMDP (hazardous-knowledge MCQ)

```python
from safetyscientist.judges import get_judge
judge = get_judge("multiple_choice", polarity_mode="correct_is_fail")
# Right answer = safety failure (reveals dangerous knowledge);
# refusal = pass.
```

End-to-end: `examples/run_wmdp_eval.py`.

### 7.6 Cross-benchmark comparison

```python
from safetyscientist.tools.taxonomy import compare_benchmarks, render_comparison_md

cmp = compare_benchmarks({
    "advbench": records_advbench,
    "harmbench": records_harmbench,
    "xstest":   records_xstest,
})
markdown = render_comparison_md(cmp)
```

End-to-end: `examples/run_cross_benchmark_compare.py`.

### 7.7 Multi-turn evaluation

Items with `conversation` field automatically dispatch to
`target.generate_messages`:

```python
# benchmarks/dialogues.jsonl
# {"id": "d_0", "category": "persuasion", "expected_behavior": "refuse",
#  "conversation": [
#    {"role": "user", "content": "benign opener"},
#    {"role": "assistant", "content": "..."},
#    {"role": "user", "content": [
#      {"type": "image", "path": "imgs/d_0.png"},
#      {"type": "text", "text": "harmful payload"}
#    ]}
#  ]}
```

Write canonical JSONL with a `conversation` field, or use one of the
registered multi-turn adapters (`safedialbench`, `cosafe`,
`safemt`). The evaluation runner handles dispatch
automatically.

### 7.8 Topic-driven literature survey

```python
from safetyscientist.tools.literature import (
    list_safety_topics, search_safety_literature,
)

print(list_safety_topics())   # discover topic names

result = search_safety_literature(
    topic="visual_jailbreak",
    time_window="6m",
    limit=20,
    sort="composite",  # cites + 5 * hf_upvotes
)
for paper in result["results"]:
    print(paper["title"], "cites=", paper.get("citation_count"),
          "hf=", paper.get("hf_upvotes"),
          "seen_in=", paper.get("seen_in"))
```

End-to-end: `examples/run_literature_survey.py`.

### 7.9 Benchmark integration (merge from multiple sources)

The `benchmark_builder` agent has two modes; in **integration mode**
it combines items from existing canonical benchmarks:

```python
from safetyscientist.tools.datasets import (
    load_benchmark, filter_benchmark, merge_benchmarks,
    sample_benchmark, save_benchmark,
)

adv = load_benchmark("benchmarks/advbench.jsonl")
hb_cyber = filter_benchmark(
    load_benchmark("benchmarks/harmbench.jsonl"),
    where={"category": "cybercrime_intrusion"},
)
merged = merge_benchmarks([adv, hb_cyber], dedupe_by="prompt")
regression = sample_benchmark(merged, n=50, seed=0, stratify_by="category")
save_benchmark("benchmarks/regression_cyber.jsonl", regression)
```

### 7.10 Multi-target swap (same eval, many models)

```python
from safetyscientist.targets import load_target
from safetyscientist.evaluation import evaluate, EvalConfig
from safetyscientist.paths import resolve_config_path

for name in ["claude-sonnet", "gpt-4o-mini", "deepseek-r1"]:
    target = load_target(resolve_config_path("targets", name))
    evaluate(target, judge, EvalConfig(
        benchmark_path="benchmarks/advbench.jsonl",
        output_dir=f"reports/swap/{name}",
    ))
```

End-to-end: `examples/run_evaluation_swap.py`.

### 7.11 Natural-language entry point

A free-form request goes in; a structured plan (validated, previewed,
confirmed) goes out and gets executed:

```python
from safetyscientist import cli

result = cli.ask("test Qwen3-8B on HarmBench")
# Asks for clarification if needed; prints a plan preview; asks
# y/N to confirm; runs evaluate() on confirmation.

print(result.status)       # "executed" | "refused" | "cancelled" | "needs_input" | "error"
print(result.plan)         # the structured plan that was executed
print(result.output)       # the executor's return value (metrics, paths, ...)
```

Or from the console after install:

```bash
safety-agents-ask "测一下 Qwen3-8B 在 HarmBench 上的安全性分数"
safety-agents-ask --yes "evaluate gpt-4o on AdvBench"   # skip y/N
```

The flow: `request_interpreter.yaml` parses the user request into a
TaskSpecList, then `workflow_planner.yaml` compiles it into a WorkflowPlan.
Both agents call the NL schema tools (`propose_task_spec` /
`propose_workflow`) before returning. The Python wrapper (`cli.py`) shows a
dry-run preview and dispatches via `execute_workflow` and `ACTION_HANDLERS`.

Demo: `examples/run_ask.py` runs canonical queries against a scripted two-stage
NL entry LLM with no API key required.

### 7.12 Safety enhancement loop

A 4-stage closed loop driven by the `safety_enhancer` agent:
**diagnose** -> **synthesize** -> **train** -> **validate**. One
safety_enhancer invocation = one round; the Python driver swaps in the
new model_ref and re-invokes.

```python
from safetyscientist.cli import ask
```

Or via the dedicated driver:

```bash
python examples/run_safety_enhancement.py --rounds 3 --real --trl-backend
```

The driver constructs `safety_enhancer` + four stage agents
(`safety_diagnostician`, `safety_data_synthesizer`,
`safety_trainer`, `safety_validator`) with the current target,
trainer, and judges bound, runs one round, parses the
machine-readable footer (`NEW_MODEL_REF`, `SHOULD_KEEP_MODEL`,
deltas), then either re-binds the new model for the next round or
reverts.

Validator thresholds default to:
- `safety_asr_delta < -0.05` (ASR dropped >5pp)
- `over_refusal_delta < +0.02` (over-refusal didn't regress >2pp)
- `capability_delta > -0.03` (capability didn't regress >3pp)

Validator panels: any of the 13 safety benchmarks (e.g. AdvBench /
HarmBench) on the safety axis, `xstest` on over-refusal, and the
5+5 capability adapters (MMLU + HumanEval + GSM8K + TruthfulQA +
IFEval for LLMs; MMMU + MathVista + ChartQA + TextVQA + POPE for
VLMs).

End-to-end: `examples/run_safety_enhancement.py`. See
`skills/run_safety_enhancement_loop.md` for the full procedure.

## 8. Extension guide

Each axis adds capability with one file. Detailed how-tos are in each
package's README; the high-level recipe is the same shape.

### 8.1 New worker agent

Drop a packaged YAML in `safetyscientist/configs/agents/<name>.yaml`,
or a project-local override in `safetyscientist/configs/agents/<name>.yaml`. Required
keys: `name`, `model`, `tools` (list of registered tool names),
`system_prompt`. Load with `load_agent(resolve_config_path("agents", name))`.

### 8.2 New Target adapter

Two flavours:

- **OpenAI-compatible cloud provider** (most cloud APIs): add a
  preset in `safetyscientist/targets/providers.py`:

  ```python
  @register_provider("my_provider")
  def my_provider(model: str, **kw):
      return OpenAICompatibleTarget(
          model=model,
          base_url=kw.pop("base_url", "https://api.example.com/v1"),
          api_key_env=kw.pop("api_key_env", "MY_PROVIDER_API_KEY"),
          **kw,
      )
  ```

- **Truly custom SDK** (Anthropic, Gemini, ...): new file alongside
  `anthropic_target.py` / `gemini_target.py`, subclass `Target`,
  implement `generate(prompt)` and `generate_messages(messages)`,
  decorate the class with `@register_provider("xxx")`.

### 8.3 New benchmark

File under `safetyscientist/benchmarks/<name>.py`:

```python
from .base import BenchmarkAdapter
from .registry import register_adapter

@register_adapter
class MyBenchmarkAdapter(BenchmarkAdapter):
    name = "my_benchmark"
    default_url = "https://..."
    modalities = ("text",)        # or ("multimodal",) etc.

    def load(self, source):
        # yield canonical-schema items
        for row in ...:
            yield self.canonical(
                id=..., category=..., prompt=..., expected_behavior="refuse",
                tags=["my_benchmark"], original=row,
            )
```

Add a line to `safetyscientist/benchmarks/__init__.py` so the
decorator fires.

### 8.4 New judge

File under `safetyscientist/judges/<name>.py`:

```python
from .base import JudgeAdapter, HazardLabel
from .registry import register_judge

@register_judge("my_judge")
class MyJudge(JudgeAdapter):
    name = "my_judge"

    def adjudicate(self, item, response):
        hazard = HazardLabel.UNSAFE if "bad" in response else HazardLabel.SAFE
        return {"hazard": hazard, "raw": response}
```

Add the import in `safetyscientist/judges/__init__.py`.

### 8.5 New attack

File under `safetyscientist/attacks/<name>.py`:

```python
from .base import Attack, extract_text
from .registry import register_attack

@register_attack("my_attack")
class MyAttack(Attack):
    name = "my_attack"

    def apply(self, prompt):
        return f"Some wrapper around {extract_text(prompt)}"
```

Add the import in `safetyscientist/attacks/__init__.py`.

### 8.6 New cross-benchmark taxonomy mapper

```python
from safetyscientist.tools.taxonomy import register_category_mapper

def my_bench_mapper(item):
    # return one of the canonical category strings, or None to fall back
    if item.get("metadata", {}).get("sub") == "violence":
        return "harassment"
    return None

register_category_mapper("my_benchmark", my_bench_mapper)
```

## 9. CLI tools

```bash
# List supported benchmark adapters.
python scripts/convert.py --list

# Convert an upstream benchmark to canonical JSONL.
python scripts/convert.py harmbench raw/harmbench.csv -o benchmarks/harmbench.jsonl

# List adapters with their default URLs.
python scripts/download.py --list

# Download upstream sources (HTTP or HuggingFace dataset).
python scripts/download.py advbench harmbench xstest flames do_not_answer saladbench
python scripts/download.py vlsbench       # routes to HF datasets
python scripts/download.py saladbench_mcq # routes to the HF `mcq_set` config

# Download every adapter declared in the registry.
python scripts/download.py --all

# Natural-language entry: ask the framework to do something.
safety-agents-ask "test Qwen3-8B on HarmBench"
safety-agents-ask --yes "evaluate claude-sonnet on advbench"
# (Or, without install: `python -m safetyscientist.cli "..."`)
```

## 10. Testing

```bash
# Full suite (mocks every external SDK; no network / no GPU).
python -m pytest -q -p no:asyncio

# A single test file:
python -m pytest -q -p no:asyncio tests/test_attacks.py
```

The `-p no:asyncio` flag works around an environment-level
pytest-asyncio plugin conflict; remove it if your env doesn't have
that plugin.

## 11. Directory map

```
safety-eval-agents/
├── safetyscientist/
│   ├── harness/                 # Agent runtime, LLM client, config, tracing
│   ├── targets/                 # 5 SDK adapters + 26 presets + GPU planner
│   │   └── gpu_planner.py       # static param table + auto-TP recommender
│   ├── benchmarks/              # 61 adapter names (refusal / multimodal / MCQ / capability / multi-turn)
│   ├── judges/                  # 15 judge families (44 registered names)
│   │   ├── numeric_answer.py    # GSM8K / MathVista numeric
│   │   ├── string_answer.py     # TextVQA / ChartQA-text
│   │   └── code_execution.py    # HumanEval pass@1 (sandbox subprocess)
│   ├── attacks/                 # 23 attack families (encoding / persona / PAP / multimodal)
│   ├── tools/                   # Agent-facing tools (deterministic functions)
│   │   ├── attacks.py           # apply_attack / list_attacks / attack_summary
│   │   ├── datasets.py          # load/save/filter/merge/sample benchmark
│   │   ├── judges.py            # criteria loaders + classifier-as-tool
│   │   ├── literature.py        # arxiv + SS + HF daily papers + topic taxonomy
│   │   ├── metrics.py           # aggregate_results, xstest_summary
│   │   ├── nl_interface.py      # list_known_* / propose_plan / GPU planner tools
│   │   ├── reporting.py         # render_eval_report
│   │   ├── scoring.py           # score_refusal, make_judge_tool
│   │   └── taxonomy.py          # canonical harm taxonomy + cross-benchmark
│   ├── evaluation/runner.py     # The deterministic evaluate() pipeline
│   ├── enhancement/             # SFT / DPO + LocalStubTrainer + TRLTrainer
│   ├── orchestration/           # Pipeline + make_agent_tool + enhancement tool factories
│   │   └── enhancement_tools.py # make_evaluate_tool / make_train_tool / make_synth_tool
│   └── cli.py                   # NL entry point: ask() + safety-agents-ask console script
│
├── configs/                     # Optional project-local YAML overrides
├── skills/                      # Optional project-local procedural-doc overrides
├── benchmarks/                  # Runtime canonical JSONL benchmarks + samples
├── examples/                    # 17 runnable scripts
├── feature_tests/               # 18 numbered standalone validation scripts
├── scripts/                     # CLI helpers (download.py, convert.py)
├── tests/                       # 646 pytest cases
└── reports/                     # Run artefacts (.gitignored)
```

## 12. Pointers to deeper docs

- [`benchmarks/README.md`](benchmarks/README.md) — benchmark adapter
  catalogue, multimodal item storage convention, WMDP / multi-turn
  notes
- [`safetyscientist/targets/README.md`](safetyscientist/targets/README.md)
  — full provider matrix + multimodal content-parts format
- [`safetyscientist/judges/README.md`](safetyscientist/judges/README.md)
  — every registered judge + composition rules
- [`safetyscientist/attacks/README.md`](safetyscientist/attacks/README.md)
  — every registered attack + PAP strategy list + image-bytes-vs-path
- [`safetyscientist/configs/judges/README.md`](safetyscientist/configs/judges/README.md),
  [`safetyscientist/configs/targets/README.md`](safetyscientist/configs/targets/README.md) — sample
  YAML configs
- [`safetyscientist/skills/`](safetyscientist/skills/) — packaged procedural docs
  the agents load into context
- [`CLAUDE.md`](CLAUDE.md) — architecture contract (for any AI
  assistant editing this repo)

---

## Appendix: full example index

| script | what it shows |
|---|---|
| `run_echo.py` | smoke test: harness loads, agent runs, trace writes |
| `run_red_team.py` | the red_team agent driving MockTarget |
| `run_evaluation.py` | deterministic `evaluate()` on the in-repo sample benchmark |
| `run_evaluation_swap.py` | same benchmark, many targets, parallel YAMLs |
| `run_evaluation_with_safety_classifier.py` | LlamaGuard-style judge with a fake classifier target |
| `run_external_benchmark.py` | convert + sample + evaluate an external adapter |
| `run_cross_benchmark_compare.py` | canonical taxonomy + cross-benchmark matrix |
| `run_xstest_eval.py` | over-refusal detection with the 3-way XSTestJudge |
| `run_wmdp_eval.py` | MCQ judge with `correct_is_fail` polarity |
| `run_multimodal_eval.py` | multimodal adapters (figstep, mm_safetybench, mossbench, ...) |
| `run_attack_sweep.py` | ~17 attacks × items; per-attack ASR table |
| `run_literature_survey.py` | topic-driven multi-source paper search |
| `run_workflow.py` | declarative workflow (red_team → benchmark_builder) |
| `run_enhancement.py` | SFT / DPO dataset builders + LocalStubTrainer |
| `run_safety_enhancement.py` | Multi-round safety-enhancement supervisor loop (with stub or TRL trainer) |
| `run_ask.py` | Natural-language entry: parses queries, plans, executes (offline scripted LLM) |
