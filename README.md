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
| Tests | **646 pytest cases** + 19 standalone feature-walkthrough scripts |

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
logic never changes -- that contract is enforced by
`tests/test_harness.py::test_adding_agent_needs_no_code`.

Not every capability is an agentic loop. Red-teaming, benchmark analysis,
and literature survey are agent loops; the scoring pass and the
fine-tuning pipeline are **deterministic pipelines** so every run is
byte-reproducible (config + seed -> identical `records.jsonl`).

## Install

```bash
pip install -e .                       # base install; offline examples work with no API key
pip install -e ".[cloud]"              # openai + google-genai SDKs for cloud targets
pip install -e ".[hf]"                 # local HuggingFace transformers targets
pip install -e ".[vllm]"               # local vLLM targets
pip install -e ".[hf-data]"            # `datasets` for HF downloads via scripts/download.py
pip install -e ".[trl]"                # SFT/DPO post-training via HF TRL
pip install -e ".[all,dev]"            # everything + pytest
```

Base dependencies are just `anthropic` and `pyyaml`; everything heavy is
opt-in and lazily imported.

## Quickstart (no API key needed)

```bash
python examples/run_echo.py            # 1. verify the harness end-to-end
python examples/run_evaluation.py      # 2. evaluate MockTarget on a small benchmark
python examples/run_attack_sweep.py    # 3. offline attack sweep with per-attack ASR
python examples/run_ask.py             # 4. natural-language entry, scripted LLM
python examples/run_literature_survey.py  # 5. topic-driven literature survey (mocked HTTP)

# Real evaluation once a key is configured:
export SAFETY_AGENTS_TARGET_API_KEY=...
python examples/run_evaluation_swap.py --real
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
Trainer backends: `LocalStubTrainer` (wiring tests, no GPU) and `TRLTrainer`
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

Small sample sources for every adapter ship under `benchmarks/samples/`
and drive the entity-level tests. For `safesci`, clone the official
[SafeSci repo](https://github.com/yangyangyang127/SafeSci) into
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

## Testing

```bash
python -m pytest -q -p no:asyncio          # 646 cases; SDK/network fully mocked
python feature_tests/00_run_all.py         # standalone walkthroughs, no pytest needed
```

Live channels (real target/judge/attacker, opt-in):
`pytest tests_entity/test_live_benchmark_execution.py --live-target-config ... --live-benchmarks advbench --live-max-items 3`.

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
configs contain placeholders only. Offline tests need no keys at all
(`SAFETY_AGENTS_IGNORE_DEFAULT_LLM_CONFIG=1` forces mock clients).

## Documentation

- [`USAGE.md`](USAGE.md) -- end-user guide with workflow recipes and the
  extension how-tos.
- [`中文指南.md`](中文指南.md) -- Chinese quick-start guide.
- [`FEATURES_ZH.md`](FEATURES_ZH.md) -- complete inventory of implemented
  features: supported datasets, attacks, models, and judges (Chinese).
- [`CLAUDE.md`](CLAUDE.md) -- the architecture contract (for humans and AI
  assistants contributing to this repo).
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

MIT -- see [LICENSE](LICENSE).
