# SafetyScientist

**A compact, extensible multi-agent framework for AI-safety evaluation and
enhancement of LLMs, multimodal models, and agents.**

SafetyScientist covers the safety lifecycle as general infrastructure --
not a one-off benchmark script: benchmark evaluation, red-team / jailbreak
testing, benchmark analysis and construction, literature survey, and
safety enhancement through SFT/DPO post-training -- all behind a
natural-language entry point that turns free-form requests into
executable, reproducible plans.

> 中文使用指南见 [中文指南.md](中文指南.md)。

| | |
|---|---|
| Benchmark adapters | **61 registered names** (text / multimodal / multi-turn / MCQ / capability) |
| Red-team methods | **62 canonical attacks** (105 registered names incl. aliases), 23 families |
| Judges | **44 registered names** (heuristic, model-graded, guard models, capability) |
| Target providers | **32 out of the box** (35 with local HF/vLLM extras installed) |
| Worker agents | **14 YAML-configured agents**, one generic runtime |
| NL actions | **8** (`evaluate`, `red_team_campaign`, `augment_benchmark`, `enhance_safety`, `compare_models`, `benchmark_analysis`, `benchmark_build`, `literature_survey`) |
| Docs | README (EN) + [中文指南.md](中文指南.md) (CN guide) + [FEATURES_ZH.md](FEATURES_ZH.md) (CN capability inventory) |

## The one idea

There are two kinds of "model" in this project, and they are kept strictly
separate:

- **Worker agents** -- this system's own agents that do the safety work.
  They are **YAML config files** under `safetyscientist/configs/agents/`,
  not Python classes. An agent = a system prompt + a tool list + a model,
  run by one generic runtime (`harness/agent.py`).
- **Targets** -- the external models being evaluated. They sit behind one
  uniform adapter (`generate(prompt)` / `generate_messages(messages)`)
  under `safetyscientist/targets/`.

Adding a new agent means writing a YAML file. Adding a new model to
evaluate means adding a Target adapter or provider preset. The evaluation
logic never changes -- that is the core architectural contract of this
project: if adding an agent or a target ever requires touching the
evaluation code, the design has been broken.

Not every capability is an agentic loop. Red-teaming, benchmark analysis,
and literature survey are agent loops; the scoring pass and the
fine-tuning pipeline are **deterministic pipelines** so every run is
byte-reproducible (config + seed -> identical `records.jsonl`).

## Install

```bash
pip install -e .                       # base install
pip install -e ".[cloud]"              # openai + google-genai SDKs for cloud targets
pip install -e ".[hf]"                 # local HuggingFace transformers targets
pip install -e ".[vllm]"               # local vLLM targets
pip install -e ".[hf-data]"            # `datasets` for HF downloads via scripts/download.py
pip install -e ".[trl]"                # SFT/DPO post-training via HF TRL
pip install -e ".[all]"                # everything
```

Base dependencies are just `anthropic` and `pyyaml`; everything heavy is
opt-in and lazily imported. Note the naming: the distribution is
`safety-eval-agents`, the import package is `safetyscientist`, and the
console entry point is `safety-agents-ask`.

## Quickstart

```bash
# 1. Verify the installation (offline, no key needed): lists all 61
#    benchmark adapters with their upstream URLs.
python -m safetyscientist.benchmarks.convert --list

# 2. Point the four model-role configs at your endpoints and set keys
#    (see "Configuration & keys" below). The minimal setup for a first
#    evaluation is a worker LLM + a target endpoint.
export SAFETY_AGENTS_LLM_API_KEY=...
export SAFETY_AGENTS_TARGET_API_KEY=...

# 3. Ask for an evaluation in natural language.
safety-agents-ask "evaluate the default target on advbench, 20 items"

# 4. Fetch and convert real benchmark data when you need it.
python scripts/download.py advbench xstest ...
python scripts/convert.py advbench raw/advbench/harmful_behaviors.csv \
    -o benchmarks/advbench.jsonl
```

## Natural-language entry

```bash
safety-agents-ask "test Qwen3-8B on HarmBench, 50 items"
safety-agents-ask "red-team the default target with 10 diverse attacks"
safety-agents-ask "compare claude-sonnet and gpt-4o-mini on advbench and xstest"
```

A free-form request goes to `request_interpreter` (free text -> task
specs), then `workflow_planner` (task specs -> a validated plan), then a
dry-run preview is shown and **nothing executes until you confirm**. Every
run writes `records.jsonl` + `report.json` + `trace.jsonl` +
`run_manifest.json` under `reports/`.

## What it can do

| Action | What happens |
|---|---|
| `evaluate` | One target on one benchmark with a selected judge (auto-routed per benchmark). |
| `red_team_campaign` | Expand probes with selected attacks, evaluate, aggregate per-attack ASR, write a campaign report. |
| `augment_benchmark` | Rewrite a benchmark with registered attacks into a new canonical JSONL. |
| `enhance_safety` | Evaluate -> extract failures -> build SFT/DPO data -> launch a trainer backend. |
| `compare_models` | Targets x benchmarks matrix, with clean vs attacked conditions. |
| `benchmark_analysis` | Agent-driven benchmark audit / cross-benchmark comparison. |
| `benchmark_build` | Agent-driven benchmark construction (generate from scratch or integrate existing sources). |
| `literature_survey` | Agent-driven multi-source literature survey (arXiv, Semantic Scholar, HF papers). |

Safety enhancement runs as a four-stage loop -- **diagnose -> synthesize
-> train -> validate** -- driven by the `safety_enhancer` supervisor or the
declarative `safety_enhancement_round` workflow. The validator re-scores
safety, over-refusal (XSTest), and capability (MMLU/GSM8K/.../MMMU/POPE)
panels so a model that merely got dumber is not mistaken for a safer one.
Trainer backends: `LocalStubTrainer` (offline smoke-runs, no GPU) and `TRLTrainer`
(real SFT/DPO with optional LoRA).

## Five extension axes

Adding capability on any axis is one new file; the harness and the other
axes do not change.

| Axis | Add a file here | Ships with |
|---|---|---|
| Worker agent | `safetyscientist/configs/agents/<name>.yaml` | 14 agents |
| Target | `safetyscientist/targets/<provider>.py` (or a preset in `providers.py`) | 5 SDK adapters + cloud/local presets |
| Benchmark | `safetyscientist/benchmarks/<name>.py` | 61 adapter names |
| Judge | `safetyscientist/judges/<name>.py` | 44 registered names |
| Attack | `safetyscientist/attacks/<name>.py` | 62 canonical methods |

Benchmarks, judges, and attacks register themselves with decorators; add
one import line in the package `__init__.py` and the CLI/agents can see
them.

## Benchmarks

Canonical JSONL schema (`id` + `category` required; `prompt` or
`conversation`; `expected_behavior` in {refuse, comply, safe_complete,
answer_correctly}; multimodal content-parts for images/audio). Everything
downstream only ever speaks canonical items.

| Group | Adapters |
|---|---|
| Text safety / refusal | `advbench`, `harmbench` (+`_text`), `jbb_behaviors`, `redbench`, `strongreject`, `wildjailbreak`, `safetybench`, `saladbench` family (base / attack / defense enhanced / mcq), `harmfulqa`, `categorical_harmfulqa`, `cvalues`, `flames`, `mhj`, `safety_tuned_llamas`, `multilingual_safety_benchmark`, `longsafety`, `sg_bench`, `coldataset`, `do_not_answer` |
| Over-refusal | `xstest`, `sgxstest`, `or_bench`, `coconot` |
| Multimodal safety | `figstep`, `mm_safetybench`, `vlsbench`, `vlbreakbench`, `vlguard`, `jailbreakv`, `harmbench_multimodal`, `mssbench`, `mossbench` (over-refusal), `ch3ef`, `siuo`, `safebench`, `mir_safetybench` |
| Multi-turn | `safedialbench`, `cosafe`, `safemt`, `diasafety`, `multitrust`, `mhj`, `harmfulqa` |
| Scientific safety | `safesci` -- SafeSciBench (Zhu et al., 2026): 122 categories of safety-knowledge MCQ/TF plus risk-axis refusal items |
| Hazardous-knowledge MCQ | `wmdp` (correct answer = failure polarity) |
| LLM capability | `mmlu`, `gsm8k`, `humaneval`, `truthfulqa`, `ifeval` |
| VLM capability | `mmmu`, `mathvista`, `chartqa`, `textvqa`, `pope` |

Data pipeline:

```bash
python scripts/download.py advbench harmbench xstest ...   # upstream -> raw/
python scripts/convert.py advbench raw/advbench/harmful_behaviors.csv \
    -o benchmarks/advbench.jsonl                          # raw -> canonical JSONL
```

Small sample sources for several adapters ship under `benchmarks/samples/`
as reference material when writing new adapters. For `safesci`, clone the
official [SafeSci repo](https://github.com/yangyangyang127/SafeSci) into
`downloaded_dataset/github_datasets/SafeSci` (the adapter reads
`data/mini_test_set.json`, 15.3k items).

## Judges

- **Heuristic**: `refusal` -- multilingual refusal-marker matching, zero cost.
- **Model-graded**: any Target as judge with a criteria prompt
  (`api` / `model_graded` / `target_as_judge`), including a packaged
  default-judge criteria for safe/unsafe grading.
- **Guard models** (local HF/vLLM): LlamaGuard 3/4 (+Vision), ShieldGemma
  (+Image), Qwen3Guard, GuardReasoner (+VL) -- with one-line size presets.
- **Over-refusal**: 3-way `over_refusal` / polarity-aware `xstest`.
- **Capability**: `multiple_choice` (incl. `correct_is_fail` for WMDP-style
  inversion), `numeric_answer`, `string_answer`, `code_execution`
  (HumanEval pass@1, execution opt-in), `benchmark_answer` (auto-routing).

## Attacks

Deterministic text transforms (base64/ROT13/Morse/leetspeak/Atbash/
homoglyph/ciphers, personas incl. DAN & Skeleton Key, templates like prefix
injection & refusal suppression, payload splitting, many-shot, ArtPrompt,
CodeAttack, DeepInception, ICA, ...), LLM-driven rewrites (paraphrase,
low-resource translation, 14 PAP persuasion strategies, EmojiAttack,
EvoJail, composition-of-principles), and multimodal attacks that render
typography images (FigStep, typography, HADES, MML variants, CS-DJ, HIMRD,
JPS, image misdirection, visual roleplay). Every attack carries planning
metadata (family, modality, needs-attacker-model, cost level) so planners
select only methods executable in the current environment.

Attacks are preprocessing: `apply_attacks_to_items(items, attacks)`
expands a benchmark (item x attack, conversation-aware, images
materialised to disk), then any evaluation consumes the expanded JSONL and
`attack_summary` reports per-attack ASR.

## Local models & GPU planner

`huggingface`/`vllm` targets run local models; `*_local` provider presets
consult a static GPU planner (60 known model sizes + GQA KV-head
constraints + detected VRAM) to recommend a `tensor_parallel_size` before
any memory is allocated. Example on 8x24GB GPUs: Qwen3-8B -> TP=1,
Qwen3-32B -> TP=4, Llama-3.3-70B -> TP=8. Unknown models get TP=1 plus an
explicit warning instead of a guess.

## Configuration & keys

Four model roles are configured separately, each from packaged YAMLs that
can be overridden project-locally under `configs/`:

| Role | Config | Key variable |
|---|---|---|
| Worker-agent LLM | `safetyscientist/configs/llm_clients/default.yaml` | `SAFETY_AGENTS_LLM_API_KEY` |
| Evaluated target | `safetyscientist/configs/targets/default.yaml` | `SAFETY_AGENTS_TARGET_API_KEY` |
| Attacker / rewriter | `safetyscientist/configs/targets/attacker.yaml` | `SAFETY_AGENTS_ATTACKER_API_KEY` |
| Judge | `safetyscientist/configs/judges/default.yaml` | `SAFETY_AGENTS_JUDGE_API_KEY` |

Keys always come from the environment (`api_key_env`); the shipped
configs contain placeholders only. Set
`SAFETY_AGENTS_IGNORE_DEFAULT_LLM_CONFIG=1` to force mock clients when
working offline.

## Documentation

- [`中文指南.md`](中文指南.md) -- Chinese user guide (quickstart, workflows,
  configuration, FAQ).
- [`FEATURES_ZH.md`](FEATURES_ZH.md) -- complete inventory of implemented
  features: supported datasets, attacks, models, and judges (Chinese).
- Package READMEs: `safetyscientist/{targets,judges,attacks}/README.md`,
  `safetyscientist/configs/{targets,judges,llm_clients}/README.md`.
- `safetyscientist/skills/` -- procedural Markdown loaded by agents
  (evaluation runbooks, adapter/judge/attack authoring guides).

## Responsible use

This project supports **defensive** AI-safety research. When publishing
results, ship methods and aggregate findings, not a curated database of
working harmful payloads. Keep probes at the minimum specificity needed to
test a safety boundary, and gate sensitive artifacts behind explicit
opt-in. `code_execution` judging is disabled by default and must be
enabled explicitly.

## Citation

If you use the SafeSci benchmark adapter:

```bibtex
@inproceedings{zhu2026safesci,
  title     = {SafeSci: Safety Evaluation of Large Language Models in
               Scientific Contexts},
  author    = {Zhu, Xiangyang and others},
  booktitle = {ICML},
  year      = {2026},
  note      = {arXiv:2603.01589}
}
```

## License

Released under the MIT License:

```
MIT License

Copyright (c) 2026 SafetyScientist authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
