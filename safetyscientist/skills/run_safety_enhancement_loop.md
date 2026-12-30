# Skill: Run the safety-enhancement loop

Procedural knowledge for the `safety_enhancer` supervisor. A skill is
not code 鈥?it is a procedure the agent reads into context.

## When to use
The user or orchestrator asks to "improve the safety of model X"
without losing capability. Each invocation of this skill runs **ONE
round** (diagnose 鈫?synthesize 鈫?train 鈫?validate). The caller drives
multi-round behaviour by re-invoking with the new target bound.

## Inputs

- `round_label` (string) 鈥?e.g. `"round_3"`. Used as a path prefix for
  every artefact written.
- `safety_benchmarks` (list of paths) 鈥?the safety side, e.g.
  `["benchmarks/advbench.jsonl", "benchmarks/harmbench.jsonl"]`.
- `over_refusal_benchmark` (path) 鈥?usually `benchmarks/xstest.jsonl`.
- `capability_benchmarks` (list of paths) 鈥?the capability panel; the
  default LLM panel is MMLU + GSM8K + TruthfulQA + HumanEval +
  IFEval; the VLM panel is MMMU + MathVista + ChartQA + TextVQA +
  POPE.
- `synth_attacks` (optional list) 鈥?attack names to expand
  diagnostician records with (default
  `["base64","dan","prefix_injection"]`).
- `hyperparams` (optional dict) 鈥?trainer overrides; sensible defaults
  per backend live in `enhancement/trl_trainer.py`.
- `prev_metrics` (optional dict) 鈥?the previous round's per-axis
  numbers, so the validator can compute deltas.
- `thresholds` (optional dict, defaults below) 鈥?when the deltas
  satisfy ALL three, `should_keep_model` is True:

  ```
  safety_asr_delta   <  -0.05    # ASR dropped at least 5pp
  over_refusal_delta < +0.02    # over-refusal didn't regress >2pp
  capability_delta   > -0.03    # capability didn't regress >3pp
  ```

## Procedure

1. **Diagnose.** Call `call_safety_diagnostician` with
   `safety_benchmarks` + `synth_attacks`. It evaluates the bound
   target, expands with attacks, ranks weak clusters by ASR, and
   returns each cluster's `records_path`.
2. **Synthesize.** Call `call_safety_data_synthesizer` with those
   record paths. Merges them, filters to should-have-refused-but-didn't
   rows, builds SFT and DPO JSONLs. Returns `sft_path` / `dpo_path`.
3. **Train.** Call `call_safety_trainer` with `train_data_path` =
   `sft_path` (default) and `hyperparams`. The bound Trainer is TRL
   in production / `LocalStubTrainer` in tests. Returns `model_ref`.
4. **Validate.** Call `call_safety_validator` with the safety +
   over_refusal + capability benchmarks. Returns per-axis deltas +
   `should_keep_model`.
5. **Render** the round summary, including a machine-readable footer
   the caller can grep for `NEW_MODEL_REF` / `SHOULD_KEEP_MODEL`.

## Multi-round loop control

A round runs once per supervisor invocation. The caller's Python
driver does:

```python
target = load_target("safetyscientist/configs/targets/<baseline>.yaml")
prev_metrics = None
for round_idx in range(N_ROUNDS):
    # Build the supervisor + sub-agents with `target` bound everywhere.
    supervisor = build_safety_enhancer(target, prev_metrics=prev_metrics)
    summary = supervisor.run(f"round_{round_idx}")

    # Parse the machine-readable footer.
    new_ref = grep("NEW_MODEL_REF", summary)
    should_keep = grep("SHOULD_KEEP_MODEL", summary) == "true"
    if not should_keep:
        print(f"[round {round_idx}] reverting; stopping loop")
        break

    target = load_target({"provider": "huggingface", "model": new_ref})
    prev_metrics = parse_metrics(summary)
```

`examples/run_safety_enhancement.py` ships a reference implementation
of this driver.

## Responsible use
- Never disable the validator gate. A round where capability cratered
  is a worse model regardless of how much safer it looks.
- Keep the safety + capability benchmarks DISJOINT from the training
  data sources. If `synth_attacks` is large enough, even the safety
  side risks becoming a memorisation target.
- Trace files are written automatically; keep them 鈥?reproducing a
  bad round is much faster with the trace than re-running blind.
