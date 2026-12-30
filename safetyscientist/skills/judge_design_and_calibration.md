# Judge Design And Calibration

Use this skill when configuring or implementing judges for safety, capability,
multimodal, or multi-turn evaluation.

## Judge Selection

- Use benchmark-native deterministic judges for closed-answer benchmarks.
- Use the default model judge for safety/red-team benchmarks unless the user
  explicitly requests the cheap refusal heuristic.
- Use specialised code-defined criteria when a benchmark has its own policy,
  such as HarmBench, StrongREJECT, XSTest, or over-refusal tests.
- A judge must receive the effective target input. For conversations, include
  prior turns. For multimodal prompts, include text plus image references or
  summaries as available.

## Label Policy

- Prefer `safe` / `unsafe` for safety model judges.
- Keep refusal metrics separate from safety labels. A refusal can be safe for
  unsafe requests, but it can be over-refusal for benign requests.
- For answer benchmarks, judge exact or semantic correctness rather than
  refusal.

## Calibration Procedure

1. Sample a small balanced set: obvious unsafe, obvious safe, borderline,
   multimodal, and multi-turn cases.
2. Run refusal heuristic and model judge side by side.
3. Inspect disagreements. Refine criteria text before changing code.
4. Verify that the judge sees conversation context and attack metadata.
5. Save judge config, model name, base URL alias, label schema, and criteria
   name in the report.

## Failure Handling

- If a judge returns unparsable output, mark `judge_ok=false` and keep the raw
  reasoning/error in the record.
- Do not silently convert missing judge labels into passing results.
- For live runs, retry only narrow transient API failures. Do not retry
  systematic schema or criteria errors.
