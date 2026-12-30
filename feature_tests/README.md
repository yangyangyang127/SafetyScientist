# feature_tests/

Numbered, runnable validation scripts — one feature per script. Each
script:

- is **self-contained** (mocks any external SDK / network)
- **self-asserts** with plain `assert`s, no test framework
- prints a header, per-section labels, and `PASS` lines
- exits non-zero on failure

Useful as a **walkthrough** of the codebase (read in order to see how
each layer plugs into the next) and as a **smoke test** when you're
not sure whether `pytest` issues are an env problem.

## Quick start

```bash
# Run every script in order; reports a pass/fail table at the end.
python feature_tests/00_run_all.py

# Or run any individual script:
python feature_tests/01_harness_and_agents.py
python feature_tests/14_attack_sweep_end_to_end.py
```

## Index

| # | Script | Covers |
|---|---|---|
| 01 | `01_harness_and_agents.py` | Harness: MockLLMClient, ToolRegistry, load_agent, Tracer |
| 02 | `02_target_adapters_cloud.py` | Cloud targets: Anthropic / OpenAI / Gemini, single + multi-turn |
| 03 | `03_target_adapters_local.py` | Local targets: HuggingFace + vLLM via injection hooks |
| 04 | `04_target_multiturn_and_normalize.py` | `normalize_content_parts`, `normalize_to_messages`, default `generate_messages` |
| 05 | `05_benchmark_tools.py` | load/save/validate/filter/merge/sample + image-path resolution |
| 06 | `06_text_benchmark_adapters.py` | AdvBench / HarmBench / XSTest |
| 07 | `07_multimodal_benchmark_adapters.py` | All 12 multimodal adapters + JSONL-roundtrip path resolution |
| 08 | `08_judges_basic.py` | Heuristic refusal + TargetJudge + code-defined criteria + `make_safety_classifier_tool` |
| 09 | `09_judges_safety_classifiers.py` | LlamaGuard (+Vision) / ShieldGemma / Qwen3Guard / GuardReasoner |
| 10 | `10_judges_specialized.py` | OverRefusalJudge / XSTestJudge / MultipleChoiceJudge (WMDP polarity) / `xstest_summary` |
| 11 | `11_evaluation_pipeline.py` | `evaluate()` flow, records, reproducibility, multi-turn dispatch |
| 12 | `12_attacks_pure_text.py` | Encodings / ciphers / personas / templates / many-shot |
| 13 | `13_attacks_llm_and_multimodal.py` | Paraphrase / Translation / 14 PAP strategies / FigStep / typography / HADES |
| 14 | `14_attack_sweep_end_to_end.py` | apply_attacks_to_items + evaluate + attack_summary; `mutate_prompt` BC |
| 15 | `15_orchestration_workflows.py` | Pipeline + make_agent_tool + supervisor.yaml load |
| 16 | `16_enhancement_sft_dpo.py` | SFT/DPO builders + `LocalStubTrainer` + custom Trainer subclass |
| 17 | `17_taxonomy_cross_benchmark.py` | `harmonize_category` / `aggregate_canonical` / `compare_benchmarks` |
| 18 | `18_literature_survey.py` | 24-topic taxonomy + arxiv/SS/HF dedup + influence ranking |

## Notes

- **Multimodal attacks (FigStep / typography / HADES / ...) require
  Pillow.** Scripts 07 and 13 skip those checks cleanly if Pillow is
  absent.
- The scripts intentionally do not depend on `pytest`. If your pytest
  install is broken (e.g. a plugin incompatibility), these scripts
  still run.
- Each script's PASS messages double as a short prose description of
  what guarantee is being checked — read the output for an at-a-glance
  feature tour.
